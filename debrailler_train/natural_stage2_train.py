"""Phase 3: Stage-2 Natural-Scene Cell Reader head-to-head trainer & val evaluator.

Supports all three Stage-2 arms under one shared data/augmentation/decoding contract:
  - `yolo63`     (Control 3.0): Vanilla 63-class YOLO11s (COCO init, 640x256)
  - `factorized` (Cand 3A):     Factorized YOLO11s (1-class cell_obj + 6 dot sigmoids, COCO init, 640x256)
  - `hybrid`     (Cand 3B):     Fine-tuned HybridReader (sparse-sites/reader.pt init, stride-4 center + 6 bits, 512x160)

Evaluates on nscr_val (oracle crops + end-to-end Stage 1 -> Stage 2) and neg_eval,
including rare-class accuracy, per-dot bit accuracy, and single-pass vs V-flip TTA.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision.ops import nms

from debrailler_data.annotation import ROOT, load_image
from debrailler_data.braille_cells import class_id_to_mask, vertical_flip
from debrailler_data.reader_settings import NATURAL_SCENE

_NS_S2 = NATURAL_SCENE.stage2
from debrailler_eval.natural_decode import (
    PredCell,
    decode_crop_cells,
    decode_scene_crops,
    evaluate_cell_matching,
    ground_truth_scene_transcript,
    normalize_braille,
    score_transcript,
    summarize_cer_records,
)
from debrailler_eval.natural_region import (
    COCO_YOLOX_S_PATH,
    make_region_model,
    merge_fragment_boxes,
    pad_region_box,
    predict_regions,
)
from debrailler_train.losses import bits_loss, focal_heatmap_loss
from debrailler_train.natural_stage2_data import (
    SceneEntry,
    augment_stage2_crop,
    extract_jittered_pos_crop,
    extract_random_neg_crop,
    fit_crop_to_canvas,
    load_clean_book_replay_entries,
    load_stage2_corpus,
    mask_to_bitvec,
    nscr_id_from_mask_zero_indexed,
)

DEFAULT_MANIFEST = ROOT / "data/natural-scene-poc/manifest.json"
DEFAULT_STAGE1_CFG = ROOT / "data/natural-scene-poc/stage1/selected.json"
DEFAULT_HYBRID_INIT = ROOT / "data/hybrid-phase4/sparse-sites/reader.pt"
DEFAULT_OUT = ROOT / "data/natural-scene-poc/stage2"

ARM_GEOMETRY = {
    "yolo63": {"canvas_w": 640, "canvas_h": 256, "target_h": 112.0, "border_mode": "constant"},
    "factorized": {"canvas_w": 640, "canvas_h": 256, "target_h": 112.0, "border_mode": "constant"},
    "hybrid": {"canvas_w": 512, "canvas_h": 160, "target_h": 60.0, "border_mode": "replicate"},
}


# =====================================================================
# Model Builders & Factorized YOLO Loss
# =====================================================================


def make_stage2_model(
    arm: str,
    *,
    device: str = "cpu",
    seed: int = 20261128,
    pretrained: bool = True,
    checkpoint: Path | None = None,
    init_weights: Path | None = None,
    clean: bool | None = None,
    backbone: str = "cspdarknet_s",
) -> torch.nn.Module:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    st = None
    sd = None
    if checkpoint is not None:
        st = torch.load(checkpoint, map_location="cpu", weights_only=False)
        sd = st.get("ema") or st.get("model") or st

    use_clean = bool(clean) if clean is not None else _is_clean_state_dict(sd, st)
    if use_clean:
        if arm in ("yolo63", "factorized"):
            from debrailler_eval.natural_region import RTMDET_S_INIT_PATH
            from debrailler_train.clean_rtmdet import CleanRTMDetS
            from debrailler_train.clean_yolox import CleanYOLOX

            nc = 63 if arm == "yolo63" else 7
            reg_max = int(st.get("reg_max", 16)) if isinstance(st, dict) else 16
            use_rtmdet = backbone == "clean_rtmdet_s"
            if isinstance(st, dict) and st.get("arch") == "clean_rtmdet_s":
                use_rtmdet = True
            elif isinstance(sd, dict) and "backbone.stem.0.conv.weight" in sd:
                use_rtmdet = True
            elif sd is None and init_weights is not None:
                init_meta = torch.load(init_weights, map_location="cpu", weights_only=True)
                init_sd = init_meta.get("ema") or init_meta.get("model") or init_meta
                if (isinstance(init_meta, dict) and init_meta.get("arch") == "clean_rtmdet_s") or (
                    isinstance(init_sd, dict) and "backbone.stem.0.conv.weight" in init_sd
                ):
                    use_rtmdet = True

            m: Any = CleanRTMDetS(nc=nc, reg_max=reg_max) if use_rtmdet else CleanYOLOX(nc=nc, reg_max=reg_max)
            if sd is not None:
                m.load_state_dict(sd, strict=True)
            elif init_weights is not None:
                n_m, n_tot = m.load_matching_tensors(init_weights)
                print(
                    f"  [clean:{arm}:{'rtmdet_s' if use_rtmdet else 'yolox_s'}] warm-started {n_m}/{n_tot} matching tensors from {init_weights.name}",
                    flush=True,
                )
            elif pretrained:
                if use_rtmdet:
                    m.load_rtmdet_coco(RTMDET_S_INIT_PATH)
                else:
                    m.load_yolox_coco(COCO_YOLOX_S_PATH)
            return m.to(device)

        if arm == "hybrid":
            from debrailler_train.clean_hybrid import CleanHybridReader

            bb = _infer_clean_hybrid_backbone(sd, st) if sd is not None else backbone
            if sd is None and init_weights is not None:
                init_raw = torch.load(init_weights, map_location="cpu", weights_only=True)
                init_sd = init_raw.get("ema") or init_raw.get("state_dict") or init_raw.get("model") or init_raw
                bb = _infer_clean_hybrid_backbone(init_sd, init_raw)
            m = CleanHybridReader(backbone=bb, seed=seed)
            if sd is not None:
                m.load_state_dict(sd, strict=True)
            elif init_weights is not None:
                m.load_init_weights(init_weights)
                print(f"  [clean:hybrid:{bb}] warm-started from {init_weights.name}", flush=True)
            return m.to(device)

        raise ValueError(f"unknown Stage-2 arm: {arm}")

    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "data/cell-detectors/settings"))
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    raise ValueError(f"Unsupported non-clean Stage-2 arch={arch!r}; clean-room only")



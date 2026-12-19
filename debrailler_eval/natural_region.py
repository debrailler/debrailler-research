"""Stage 1: Natural-scene Braille region detector inference, crop extraction, and metrics.

detects 1-class `braille_region` boxes in full-resolution
natural scenes, merges same-line fragments, and pads crops safely for Stage 2.
"""

from __future__ import annotations

import hashlib
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import torch
from torchvision.ops import nms

from debrailler_data.annotation import ROOT
from debrailler_data.reader_settings import NATURAL_SCENE

_S1_DEFAULTS = NATURAL_SCENE.stage1

COCO_YOLOX_S_PATH = ROOT / "data/clean-init/yolox_s.pth"
MNV4_INIT_PATH = ROOT / "data/clean-init/mobilenetv4_conv_medium.e500_r224_in1k.safetensors"
RTMDET_S_INIT_PATH = ROOT / "data/clean-init/rtmdet_s_8xb32-300e_coco.pth"


@dataclass(frozen=True)
class RegionBox:
    x0: float
    y0: float
    x1: float
    y1: float
    score: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_dict(self) -> dict:
        return asdict(self)


def make_region_model(
    device: str = "cpu",
    seed: int = 20261128,
    pretrained_coco: Path | None = None,
    checkpoint: Path | None = None,
    arch: str = "auto",
) -> torch.nn.Module:
    """Instantiate Stage-1 region detector (`nc=1`): CleanRTMDetS / CleanYOLOX-s / CleanMNV4 (Apache-2.0, zero Ultralytics)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    state = None
    sd = None
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        sd = state.get("ema") or state.get("model") or state

    use_rtmdet = (
        arch == "clean_rtmdet_s"
        or (
            arch == "auto"
            and (
                (isinstance(state, dict) and state.get("arch") == "clean_rtmdet_s")
                or (isinstance(sd, dict) and "backbone.stem.0.conv.weight" in sd)
                or (pretrained_coco is not None and "rtmdet_s" in Path(pretrained_coco).name)
                or (checkpoint is None and pretrained_coco is None)
            )
        )
    )
    if use_rtmdet:
        from debrailler_train.clean_rtmdet import CleanRTMDetS

        reg_max = int(state.get("reg_max", 16)) if isinstance(state, dict) else 16
        model = CleanRTMDetS(nc=1, reg_max=reg_max)
        if sd is not None:
            model.load_state_dict(sd, strict=True)
        elif pretrained_coco is not None:
            model.load_rtmdet_coco(pretrained_coco)
        return model.to(device)

    use_mnv4 = (
        arch == "clean_mnv4"
        or (
            arch == "auto"
            and (
                (isinstance(state, dict) and state.get("arch") == "clean_mnv4")
                or (isinstance(sd, dict) and "backbone.encoder.conv_stem.weight" in sd)
            )
        )
    )
    if use_mnv4:
        from debrailler_train.clean_yolox import CleanMNV4Detector

        reg_max = int(state.get("reg_max", 16)) if isinstance(state, dict) else 16
        model = CleanMNV4Detector(nc=1, reg_max=reg_max)
        if sd is not None:
            model.load_state_dict(sd, strict=True)
        elif pretrained_coco is not None:
            model.load_mnv4_imagenet(pretrained_coco)
        return model.to(device)

    use_clean = (
        arch == "clean_yolox_s"
        or (
            arch == "auto"
            and (
                (isinstance(state, dict) and state.get("arch") == "clean_yolox_s")
                or (isinstance(sd, dict) and "backbone.backbone.stem.conv.conv.weight" in sd)
                or (pretrained_coco is not None and Path(pretrained_coco).name == "yolox_s.pth")
            )
        )
    )
    if use_clean:
        from debrailler_train.clean_yolox import CleanYOLOX

        reg_max = int(state.get("reg_max", 16)) if isinstance(state, dict) else 16
        model = CleanYOLOX(nc=1, reg_max=reg_max)
        if sd is not None:
            if len(sd) == len(model.state_dict()) and all(
                k in sd and tuple(sd[k].shape) == tuple(v.shape) for k, v in model.state_dict().items()
            ):
                model.load_state_dict(sd, strict=True)
            else:
                n_m, n_tot = model.load_matching_tensors(checkpoint)
                print(f"  [stage1:clean_yolox_s] transferred {n_m}/{n_tot} matching tensors from {Path(checkpoint).name}", flush=True)
        elif pretrained_coco is not None:
            model.load_yolox_coco(pretrained_coco)
        return model.to(device)

    raise ValueError(f"Unsupported Stage-1 arch={arch!r}; expected clean_rtmdet_s, clean_yolox_s, or clean_mnv4")


def letterbox_rgb(
    rgb: np.ndarray,
    imgsz: int,
    pad_value: int = 114,
) -> tuple[np.ndarray, float, int, int]:
    """Aspect-preserving resize + center padding to (imgsz, imgsz)."""
    h, w = rgb.shape[:2]
    scale = min(imgsz / max(1, w), imgsz / max(1, h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
    pad_x = (imgsz - nw) // 2
    pad_y = (imgsz - nh) // 2
    canvas = np.full((imgsz, imgsz, 3), pad_value, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


def decode_region_output(
    raw_pred: torch.Tensor,
    *,
    scale: float,
    pad_x: int,
    pad_y: int,
    orig_w: int,
    orig_h: int,
    conf_thr: float = 0.25,
    iou_thr: float = 0.45,
    max_det: int = 100,
) -> list[RegionBox]:
    """Decode [5, anchors] Stage-1 nc=1 eval output (cx, cy, w, h, score) to native RegionBoxes."""
    if raw_pred.ndim != 2 or raw_pred.shape[0] != 5:
        raise ValueError(f"expected [5, anchors] eval tensor, got {tuple(raw_pred.shape)}")
    scores = raw_pred[4]
    keep = scores >= conf_thr
    if not keep.any():
        return []
    cx, cy, bw, bh = raw_pred[0, keep], raw_pred[1, keep], raw_pred[2, keep], raw_pred[3, keep]
    sc = scores[keep]
    x0 = cx - 0.5 * bw
    y0 = cy - 0.5 * bh
    x1 = cx + 0.5 * bw
    y1 = cy + 0.5 * bh
    boxes = torch.stack((x0, y0, x1, y1), dim=1)
    idx = nms(boxes, sc, iou_thr)[:max_det]
    boxes = boxes[idx].cpu().numpy()
    sc = sc[idx].cpu().numpy()

    out: list[RegionBox] = []
    for (bx0, by0, bx1, by1), s in zip(boxes, sc):
        nx0 = float(np.clip((bx0 - pad_x) / scale, 0.0, orig_w))
        ny0 = float(np.clip((by0 - pad_y) / scale, 0.0, orig_h))
        nx1 = float(np.clip((bx1 - pad_x) / scale, 0.0, orig_w))
        ny1 = float(np.clip((by1 - pad_y) / scale, 0.0, orig_h))
        if nx1 > nx0 + 1.0 and ny1 > ny0 + 1.0:
            out.append(RegionBox(nx0, ny0, nx1, ny1, float(s)))
    return out


@torch.inference_mode()
def predict_regions(
    model: torch.nn.Module,
    rgb: np.ndarray,
    *,
    imgsz: int = 960,
    conf_thr: float = 0.25,
    iou_thr: float = 0.45,
) -> list[RegionBox]:
    """Run Stage-1 detector on a full-resolution RGB uint8 image."""
    orig_h, orig_w = rgb.shape[:2]
    canvas, scale, pad_x, pad_y = letterbox_rgb(rgb, imgsz)
    device = next(model.parameters()).device
    inp = torch.from_numpy(canvas).permute(2, 0, 1)[None].to(device).float() / 255.0
    out = model(inp)
    raw = out[0] if isinstance(out, (tuple, list)) else out
    return decode_region_output(
        raw[0],
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        orig_w=orig_w,
        orig_h=orig_h,
        conf_thr=conf_thr,
        iou_thr=iou_thr,
    )


def _generate_2x2_tiles(img_w: int, img_h: int, overlap: float = 0.15) -> list[tuple[int, int, int, int]]:
    """Lever 1D: Generate 4 overlapping 2x2 tiles covering the full image."""
    tw = int(round(img_w * (0.5 + 0.5 * overlap)))
    th = int(round(img_h * (0.5 + 0.5 * overlap)))
    xs = (0, max(0, img_w - tw))
    ys = (0, max(0, img_h - th))
    return [(x0, y0, min(img_w, x0 + tw), min(img_h, y0 + th)) for y0 in ys for x0 in xs]


def fuse_region_boxes(boxes: list[RegionBox], *, iou_thr: float = 0.45, max_det: int = 100) -> list[RegionBox]:
    """Deduplicate Stage-1 boxes across multiple scales / tiles via score-sorted NMS."""
    if len(boxes) <= 1:
        return list(boxes)
    ordered = sorted(boxes, key=lambda b: b.score, reverse=True)
    kept: list[RegionBox] = []
    for cand in ordered:
        c_tup = (cand.x0, cand.y0, cand.x1, cand.y1)
        if any(box_iou(c_tup, (k.x0, k.y0, k.x1, k.y1)) >= iou_thr for k in kept):
            continue
        kept.append(cand)
        if len(kept) >= max_det:
            break
    return kept


@torch.inference_mode()
def predict_regions_multiscale(
    model: torch.nn.Module,
    rgb: np.ndarray,
    *,
    imgsz: int = _S1_DEFAULTS.imgsz_px,
    conf_thr: float = _S1_DEFAULTS.conf_thr,
    iou_thr: float = _S1_DEFAULTS.iou_thr,
    fallback_mode: str = "ms1280",
    fallback_imgsz: int = _S1_DEFAULTS.fallback_imgsz_px,
    fallback_conf_thr: float = _S1_DEFAULTS.fallback_conf_thr,
    small_h_frac: float = _S1_DEFAULTS.fallback_small_height_frac,
    fallback_min_boxes: int = _S1_DEFAULTS.fallback_min_boxes,
    fallback_cover_thr: float = _S1_DEFAULTS.fallback_cover_thr,
) -> list[RegionBox]:
    """Lever 1D: Conditional multi-scale / 2x2 tiled Stage-1 fallback for dense panels & faint signs.

    Runs the primary `imgsz` pass first; triggers a secondary pass ONLY when:
      - primary detects 0 regions (faint / dark-anodized single button), OR
      - primary detects small/clustered regions (`min_h < small_h_frac * img_h` or `>= fallback_min_boxes`,
        characteristic of multi-button elevator banks and large tactile maps).
    """
    orig_h, orig_w = rgb.shape[:2]
    primary = predict_regions(model, rgb, imgsz=imgsz, conf_thr=conf_thr, iou_thr=iou_thr)
    if fallback_mode == "none":
        return primary

    has_small = any(b.height < small_h_frac * orig_h for b in primary)
    should_fallback = (len(primary) == 0) or has_small or (len(primary) >= fallback_min_boxes)
    if not should_fallback:
        return primary

    extra: list[RegionBox] = []
    if fallback_mode in ("ms1280", "ms1280_and_tile2x2"):
        extra.extend(
            predict_regions(model, rgb, imgsz=fallback_imgsz, conf_thr=fallback_conf_thr, iou_thr=iou_thr)
        )
    if fallback_mode in ("tile2x2", "ms1280_and_tile2x2") and min(orig_h, orig_w) >= 320:
        for tx0, ty0, tx1, ty1 in _generate_2x2_tiles(orig_w, orig_h, overlap=0.15):
            tile = rgb[ty0:ty1, tx0:tx1]
            tboxes = predict_regions(model, tile, imgsz=imgsz, conf_thr=fallback_conf_thr, iou_thr=iou_thr)
            for tb in tboxes:
                extra.append(RegionBox(tb.x0 + tx0, tb.y0 + ty0, tb.x1 + tx0, tb.y1 + ty0, tb.score))

    if not extra:
        return primary
    # Protect primary 960px boxes: only append genuinely missed non-overlapping fallback detections
    kept = list(primary)
    for cand in sorted(extra, key=lambda b: b.score, reverse=True):
        c_tup = (cand.x0, cand.y0, cand.x1, cand.y1)
        if any(
            box_iou(c_tup, (k.x0, k.y0, k.x1, k.y1)) >= iou_thr
            or cell_coverage_fraction(c_tup, (k.x0, k.y0, k.x1, k.y1)) >= fallback_cover_thr
            for k in kept
        ):
            continue
        kept.append(cand)
    return kept


def merge_fragment_boxes(
    boxes: list[RegionBox],
    *,
    v_overlap_thr: float = _S1_DEFAULTS.merge_v_overlap_thr,
    gap_factor: float = _S1_DEFAULTS.merge_gap_heights,
    max_height_ratio: float = _S1_DEFAULTS.max_height_ratio,
) -> list[RegionBox]:
    """Merge horizontally adjacent/overlapping boxes belonging to the same Braille line."""
    if len(boxes) <= 1:
        return list(boxes)
    cur = list(boxes)
    changed = True
    while changed:
        changed = False
        used = [False] * len(cur)
        nxt: list[RegionBox] = []
        for i in range(len(cur)):
            if used[i]:
                continue
            a = cur[i]
            used[i] = True
            for j in range(i + 1, len(cur)):
                if used[j]:
                    continue
                b = cur[j]
                inter_y = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
                min_h = max(1e-3, min(a.height, b.height))
                max_h = max(a.height, b.height)
                # Require similar heights and strong vertical overlap
                if (inter_y / min_h) >= v_overlap_thr and (max_h / min_h) <= max_height_ratio:
                    h_gap = max(a.x0, b.x0) - min(a.x1, b.x1)
                    if h_gap <= gap_factor * min_h:
                        a = RegionBox(
                            x0=min(a.x0, b.x0),
                            y0=min(a.y0, b.y0),
                            x1=max(a.x1, b.x1),
                            y1=max(a.y1, b.y1),
                            score=max(a.score, b.score),
                        )
                        used[j] = True
                        changed = True
            nxt.append(a)
        cur = nxt
    cur.sort(key=lambda b: (b.y0, b.x0))
    return cur


def complete_dense_paragraph_boxes(
    boxes: list[RegionBox],
    *,
    min_rows: int = _S1_DEFAULTS.paragraph_min_rows,
    min_aspect: float = _S1_DEFAULTS.paragraph_min_aspect,
    max_height_ratio: float = _S1_DEFAULTS.max_height_ratio,
    row_sep_frac: float = _S1_DEFAULTS.paragraph_row_sep_heights,
    max_row_step_frac: float = _S1_DEFAULTS.paragraph_max_row_step_heights,
    col_x_quantile: float = _S1_DEFAULTS.paragraph_col_quantile,
    min_col_width_h: float = _S1_DEFAULTS.paragraph_min_col_width_heights,
    min_wide_overlap: float = _S1_DEFAULTS.paragraph_min_wide_overlap,
    min_wide_frac: float = _S1_DEFAULTS.paragraph_min_wide_frac,
    merge_v_overlap_thr: float = _S1_DEFAULTS.merge_v_overlap_thr,
    merge_gap_factor: float = _S1_DEFAULTS.merge_gap_heights,
) -> list[RegionBox]:
    """Fix 3: Extend horizontally clipped boxes when >= `min_rows` wide lines form a dense paragraph column.

    Detects stacked multi-line paragraphs / museum plaques / book-page blocks without triggering
    on scattered elevator buttons, single signs, or non-Braille negatives, then re-merges any
    same-row fragments whose extended spans now overlap.
    """
    if len(boxes) < min_rows:
        return list(boxes)
    line_idx = [i for i, b in enumerate(boxes) if b.height > 0 and (b.width / b.height) >= min_aspect]
    if len(line_idx) < min_rows:
        return list(boxes)
    h_med = float(np.median([boxes[i].height for i in line_idx]))
    min_h_ratio = 1.0 / max_height_ratio
    para_idx = [i for i in line_idx if min_h_ratio * h_med <= boxes[i].height <= max_height_ratio * h_med]
    if len(para_idx) < min_rows:
        return list(boxes)

    para_sorted = sorted(para_idx, key=lambda i: 0.5 * (boxes[i].y0 + boxes[i].y1))
    row_cys = [0.5 * (boxes[para_sorted[0]].y0 + boxes[para_sorted[0]].y1)]
    for idx in para_sorted[1:]:
        cy = 0.5 * (boxes[idx].y0 + boxes[idx].y1)
        if cy - row_cys[-1] >= row_sep_frac * h_med:
            row_cys.append(cy)
    if len(row_cys) < min_rows:
        return list(boxes)

    med_step = float(np.median([row_cys[i + 1] - row_cys[i] for i in range(len(row_cys) - 1)]))
    if med_step > max_row_step_frac * h_med:
        return list(boxes)

    col_x0 = float(np.quantile([boxes[i].x0 for i in para_idx], col_x_quantile))
    col_x1 = float(np.quantile([boxes[i].x1 for i in para_idx], 1.0 - col_x_quantile))
    col_w = col_x1 - col_x0
    if col_w < min_col_width_h * h_med:
        return list(boxes)

    frac_wide = (
        sum(
            1
            for i in para_idx
            if (min(boxes[i].x1, col_x1) - max(boxes[i].x0, col_x0)) >= min_wide_overlap * col_w
        )
        / len(para_idx)
    )
    if frac_wide < min_wide_frac:
        return list(boxes)

    para_set = set(para_idx)
    extended = [
        RegionBox(min(b.x0, col_x0), b.y0, max(b.x1, col_x1), b.y1, b.score) if i in para_set else b
        for i, b in enumerate(boxes)
    ]
    return merge_fragment_boxes(
        extended,
        v_overlap_thr=merge_v_overlap_thr,
        gap_factor=merge_gap_factor,
        max_height_ratio=max_height_ratio,
    )


def pad_region_box(
    box: RegionBox | tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    *,
    pad_y_frac: float = _S1_DEFAULTS.pad_y_frac,
    pad_x_frac: float = _S1_DEFAULTS.pad_x_frac,
    pad_x_min_h_frac: float = _S1_DEFAULTS.pad_x_min_heights,
) -> tuple[int, int, int, int]:
    """Expand a region box safely for Stage-2 full-resolution cropping."""
    if isinstance(box, RegionBox):
        x0, y0, x1, y1 = box.x0, box.y0, box.x1, box.y1
    else:
        x0, y0, x1, y1 = box
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    py = pad_y_frac * bh
    px = max(pad_x_frac * bw, pad_x_min_h_frac * bh)
    cx0 = max(0, int(np.floor(x0 - px)))
    cy0 = max(0, int(np.floor(y0 - py)))
    cx1 = min(img_w, int(np.ceil(x1 + px)))
    cy1 = min(img_h, int(np.ceil(y1 + py)))
    return cx0, cy0, cx1, cy1


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def cell_coverage_fraction(
    cell_box: tuple[float, float, float, float],
    crop_box: tuple[float, float, float, float],
) -> float:
    ix0 = max(cell_box[0], crop_box[0])
    iy0 = max(cell_box[1], crop_box[1])
    ix1 = min(cell_box[2], crop_box[2])
    iy1 = min(cell_box[3], crop_box[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area = max(1e-6, (cell_box[2] - cell_box[0]) * (cell_box[3] - cell_box[1]))
    return inter / area


def evaluate_stage1(
    manifest: dict,
    split_name: str,
    preds_by_scene: dict[str, list[RegionBox]],
    *,
    merge: bool = True,
    cell_cover_thr: float = 0.85,
    region_iou_thr: float = 0.50,
    neg_sign_preds: dict[str, list[RegionBox]] | None = None,
    neg_doc_preds: dict[str, list[RegionBox]] | None = None,
) -> dict:
    """Evaluate Stage-1 region recall, cell-coverage recall, precision, and negative FPs."""
    scene_ids = manifest["splits"][split_name]
    total_gt_cells = 0
    covered_gt_cells = 0
    total_gt_segs = 0
    matched_gt_segs = 0
    total_pred_boxes = 0
    matched_pred_boxes = 0
    scenes_full_cover = 0
    scenes_ge90_cover = 0
    scenes_zero_det = 0
    per_scene: list[dict] = []

    for sid in scene_ids:
        sc = manifest["scenes"][sid]
        im_w, im_h = sc["width"], sc["height"]
        raw_boxes = preds_by_scene.get(sid, [])
        pred_boxes = merge_fragment_boxes(raw_boxes) if merge else list(raw_boxes)
        padded_crops = [pad_region_box(b, im_w, im_h) for b in pred_boxes]
        if not pred_boxes:
            scenes_zero_det += 1

        # 1. Cell-coverage recall (the primary Stage 1 -> Stage 2 metric!)
        gt_cells = [
            (c["x0"], c["y0"], c["x1"], c["y1"])
            for seg in sc["segments"]
            for c in seg["cells_native"]
        ]
        sc_cov = 0
        for cb in gt_cells:
            if any(cell_coverage_fraction(cb, crop) >= cell_cover_thr for crop in padded_crops):
                sc_cov += 1
        total_gt_cells += len(gt_cells)
        covered_gt_cells += sc_cov
        if gt_cells:
            cov_rate = sc_cov / len(gt_cells)
            if sc_cov == len(gt_cells):
                scenes_full_cover += 1
            if cov_rate >= 0.90:
                scenes_ge90_cover += 1
        else:
            cov_rate = 1.0

        # 2. Region recall & precision (allow a merged pred box to cover multiple GT segments)
        gt_segs = [tuple(seg["box_native"]) for seg in sc["segments"]]
        total_gt_segs += len(gt_segs)
        total_pred_boxes += len(pred_boxes)
        pred_tuples = [(b.x0, b.y0, b.x1, b.y1) for b in pred_boxes]
        sc_seg_hits = 0
        for gb in gt_segs:
            # Hit if IoU >= threshold OR GT segment is >= 85% contained inside a merged pred box
            hit = any(
                box_iou(gb, pb) >= region_iou_thr or cell_coverage_fraction(gb, pb) >= 0.85
                for pb in pred_tuples
            )
            if hit:
                sc_seg_hits += 1
        matched_gt_segs += sc_seg_hits

        for pb in pred_tuples:
            hit = any(
                box_iou(gb, pb) >= region_iou_thr or cell_coverage_fraction(gb, pb) >= 0.85
                for gb in gt_segs
            )
            if hit:
                matched_pred_boxes += 1

        per_scene.append(
            {
                "scene_id": sid,
                "gt_cells": len(gt_cells),
                "covered_cells": sc_cov,
                "cell_coverage": round(cov_rate, 4),
                "gt_segments": len(gt_segs),
                "pred_boxes": len(pred_boxes),
                "seg_hits": sc_seg_hits,
            }
        )

    cell_recall = covered_gt_cells / max(1, total_gt_cells)
    seg_recall = matched_gt_segs / max(1, total_gt_segs)
    pred_prec = matched_pred_boxes / max(1, total_pred_boxes)
    f1 = 2 * seg_recall * pred_prec / max(1e-9, seg_recall + pred_prec)

    res: dict[str, Any] = {
        "split": split_name,
        "scenes": len(scene_ids),
        "cell_coverage_recall_pct": round(100.0 * cell_recall, 2),
        "covered_cells": covered_gt_cells,
        "total_gt_cells": total_gt_cells,
        "region_recall_pct": round(100.0 * seg_recall, 2),
        "region_precision_pct": round(100.0 * pred_prec, 2),
        "region_f1_pct": round(100.0 * f1, 2),
        "matched_gt_segments": matched_gt_segs,
        "total_gt_segments": total_gt_segs,
        "total_pred_boxes": total_pred_boxes,
        "scenes_100pct_covered": scenes_full_cover,
        "scenes_ge90pct_covered": scenes_ge90_cover,
        "scenes_zero_det": scenes_zero_det,
        "per_scene": per_scene,
    }
    if neg_sign_preds is not None:
        res["neg_sign_crops"] = {
            "n": len(neg_sign_preds),
            "nonempty": sum(1 for v in neg_sign_preds.values() if v),
            "total_fp_boxes": sum(len(v) for v in neg_sign_preds.values()),
        }
    if neg_doc_preds is not None:
        res["neg_public_docs"] = {
            "n": len(neg_doc_preds),
            "nonempty": sum(1 for v in neg_doc_preds.values() if v),
            "total_fp_boxes": sum(len(v) for v in neg_doc_preds.values()),
        }
    return res

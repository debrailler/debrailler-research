"""Stage-1 Natural-Scene Braille Region Detector (CleanRTMDetS, 1 class, Apache-2.0) trainer.

Trains strictly offline from verified Apache-2.0 COCO weights (OpenMMLab RTMDet-s) on natural-scene manifests plus real non-Braille hard
negatives (sign headers & public negative docs), with optional Real-on-Real
Copy-Paste augmentation using 100% real embossed Braille strips.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from debrailler_data.annotation import ROOT, load_image
from debrailler_eval.natural_region import (
    COCO_YOLOX_S_PATH,
    MNV4_INIT_PATH,
    RTMDET_S_INIT_PATH,
    RegionBox,
    evaluate_stage1,
    make_region_model,
    merge_fragment_boxes,
    pad_region_box,
    predict_regions,
)

DEFAULT_MANIFEST = ROOT / "data/natural-scene-clean/manifest_v2.json"
DEFAULT_OUT = ROOT / "data/clean-retrain/stage1"


@dataclass(frozen=True)
class RealBrailleStrip:
    """A real cropped Braille strip with its tight Braille bounding box inside the crop."""

    rgb: np.ndarray
    # Tight Braille box [x0, y0, x1, y1] inside `rgb` (the outer border is soft-feathered context)
    inner_box: tuple[float, float, float, float]
    source_kind: str  # "wild" or "closeup"


def extract_real_strip_pool(
    manifest: dict,
    *,
    wild_split: str,
    closeup_split: str | None = None,
    max_wild_strips_per_scene: int = 8,
    max_closeup_slices_per_scene: int = 3,
    seed: int = 20261129,
) -> list[RealBrailleStrip]:
    """Extract 100% real cropped Braille strips (with small context margins) for Copy-Paste.

    From `wild_split`, extracts up to `max_wild_strips_per_scene` GT segment strips per scene
    (keeping all strips on <=8-segment signs while preventing giant 30+ segment plaques from
    dominating the Copy-Paste pool).
    From `closeup_split`, extracts realistic sign-length (3..14 cell) contiguous slices
    from clean tactile strips/pages so pasted strips match wild sign word lengths.
    """
    rng = random.Random(seed)
    pool: list[RealBrailleStrip] = []

    def _crop_with_margin(
        rgb: np.ndarray,
        box: tuple[float, float, float, float],
        kind: str,
    ) -> RealBrailleStrip | None:
        im_h, im_w = rgb.shape[:2]
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0
        if bw < 10.0 or bh < 8.0:
            return None
        # Keep small real surface margin around the Braille for smooth alpha feathering
        mx = max(4.0, 0.18 * bh)
        my = max(4.0, 0.22 * bh)
        cx0 = max(0, int(math.floor(x0 - mx)))
        cy0 = max(0, int(math.floor(y0 - my)))
        cx1 = min(im_w, int(math.ceil(x1 + mx)))
        cy1 = min(im_h, int(math.ceil(y1 + my)))
        crop = rgb[cy0:cy1, cx0:cx1]
        if crop.shape[0] < 10 or crop.shape[1] < 12:
            return None
        inner = (x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0)
        if inner[2] - inner[0] < 6.0 or inner[3] - inner[1] < 6.0:
            return None
        return RealBrailleStrip(rgb=crop.copy(), inner_box=inner, source_kind=kind)

    # 1. Wild segment strips (capped per scene so giant multi-block maps don't drown out single-sign strips)
    for sid in manifest["splits"].get(wild_split, []):
        sc = manifest["scenes"][sid]
        rgb = np.asarray(load_image(ROOT / sc["image"], "RGB"))
        segs = list(sc["segments"])
        if len(segs) > max_wild_strips_per_scene:
            segs = rng.sample(segs, max_wild_strips_per_scene)
        for seg in segs:
            strip = _crop_with_margin(rgb, tuple(seg["box_native"]), "wild")
            if strip is not None:
                pool.append(strip)

    # 2. Clean closeup strips sliced to realistic 3..14 cell sign-like words/phrases
    if closeup_split and closeup_split in manifest["splits"]:
        for sid in manifest["splits"][closeup_split]:
            sc = manifest["scenes"][sid]
            rgb = np.asarray(load_image(ROOT / sc["image"], "RGB"))
            segs = [s for s in sc["segments"] if len(s.get("cells_native") or []) >= 3]
            if not segs:
                continue
            picked_segs = rng.sample(segs, min(max_closeup_slices_per_scene, len(segs)))
            for seg in picked_segs:
                cells = sorted(seg["cells_native"], key=lambda c: c["x0"])
                n = len(cells)
                if n <= 12:
                    sub = cells
                else:
                    k = rng.randint(4, min(14, n))
                    start = rng.randint(0, n - k)
                    sub = cells[start : start + k]
                bx0 = min(c["x0"] for c in sub)
                by0 = min(c["y0"] for c in sub)
                bx1 = max(c["x1"] for c in sub)
                by1 = max(c["y1"] for c in sub)
                strip = _crop_with_margin(rgb, (bx0, by0, bx1, by1), "closeup")
                if strip is not None:
                    pool.append(strip)

    return pool


def _feathered_alpha_mask(h: int, w: int, inner_box: tuple[float, float, float, float]) -> np.ndarray:
    """Create a smooth [h, w, 1] alpha mask: 1.0 over inner Braille box, cosine-feathered to 0 at edges."""
    x0, y0, x1, y1 = inner_box
    xs = np.arange(w, dtype=np.float32) + 0.5
    ys = np.arange(h, dtype=np.float32) + 0.5

    # Horizontal ramp: 0 at outer border, 1 inside [x0, x1]
    left_w = max(2.0, x0)
    right_w = max(2.0, w - x1)
    ax = np.ones(w, dtype=np.float32)
    m_l = xs < left_w
    ax[m_l] = 0.5 - 0.5 * np.cos(math.pi * np.clip(xs[m_l] / left_w, 0.0, 1.0))
    m_r = xs > (w - right_w)
    ax[m_r] = 0.5 - 0.5 * np.cos(math.pi * np.clip((w - xs[m_r]) / right_w, 0.0, 1.0))

    top_h = max(2.0, y0)
    bot_h = max(2.0, h - y1)
    ay = np.ones(h, dtype=np.float32)
    m_t = ys < top_h
    ay[m_t] = 0.5 - 0.5 * np.cos(math.pi * np.clip(ys[m_t] / top_h, 0.0, 1.0))
    m_b = ys > (h - bot_h)
    ay[m_b] = 0.5 - 0.5 * np.cos(math.pi * np.clip((h - ys[m_b]) / bot_h, 0.0, 1.0))

    mask = np.outer(ay, ax)
    return mask[:, :, None]


def compose_copy_paste_sample(
    strip_pool: list[RealBrailleStrip],
    neg_backgrounds: list[np.ndarray],
    imgsz: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose 1-3 real embossed Braille strips onto a real non-Braille natural background.

    Uses feathered border alpha masks and partial local illumination/color matching so
    Stage 1 learns tactile Braille dot texture rather than rectangular paste seams.
    """
    # 1. Prepare a realistic full-frame real non-Braille background canvas (prefer decent-res sources)
    good_bgs = [b for b in neg_backgrounds if min(b.shape[:2]) >= 120 and max(b.shape[:2]) >= 240]
    bg_pool = good_bgs if good_bgs else neg_backgrounds
    bg_src = bg_pool[int(rng.integers(len(bg_pool)))]
    bh_s, bw_s = bg_src.shape[:2]
    # Choose realistic scene canvas dimensions before final _augment_sample letterbox
    canvas_w = int(rng.integers(int(0.75 * imgsz), imgsz + 1))
    canvas_h = int(rng.integers(int(0.55 * imgsz), imgsz + 1))

    # Scale/crop real background to cover (canvas_h, canvas_w) without extreme upscaling artifacts
    scale_bg = max(canvas_w / max(1, bw_s), canvas_h / max(1, bh_s)) * float(rng.uniform(1.0, 1.35))
    if scale_bg > 3.0:
        # Cap upscale to 3.0x and mirror-tile if needed so background stays crisp
        s_cap = 3.0
        bg_res = cv2.resize(bg_src, (max(1, int(round(bw_s * s_cap))), max(1, int(round(bh_s * s_cap)))), interpolation=cv2.INTER_LINEAR)
        pad_r = max(0, canvas_w - bg_res.shape[1])
        pad_b = max(0, canvas_h - bg_res.shape[0])
        if pad_r > 0 or pad_b > 0:
            bg_res = cv2.copyMakeBorder(bg_res, 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101)
        ox_b = int(rng.integers(0, max(1, bg_res.shape[1] - canvas_w + 1)))
        oy_b = int(rng.integers(0, max(1, bg_res.shape[0] - canvas_h + 1)))
        canvas = bg_res[oy_b : oy_b + canvas_h, ox_b : ox_b + canvas_w].copy()
    else:
        nbw = max(canvas_w, int(round(bw_s * scale_bg)))
        nbh = max(canvas_h, int(round(bh_s * scale_bg)))
        interp = cv2.INTER_AREA if scale_bg < 1.0 else cv2.INTER_LINEAR
        bg_res = cv2.resize(bg_src, (nbw, nbh), interpolation=interp)
        ox_b = int(rng.integers(0, max(1, nbw - canvas_w + 1)))
        oy_b = int(rng.integers(0, max(1, nbh - canvas_h + 1)))
        canvas = bg_res[oy_b : oy_b + canvas_h, ox_b : ox_b + canvas_w].copy()

    # Optional subtle sign-color tint on background (expands dark blue / brass / silver diversity)
    if rng.random() < 0.30:
        tint = rng.uniform(0.55, 1.20, size=(1, 1, 3)).astype(np.float32)
        canvas = np.clip(canvas.astype(np.float32) * tint, 0, 255).astype(np.uint8)

    n_strips = int(rng.choice([1, 1, 2, 2, 3]))
    placed_boxes: list[list[float]] = []
    canvas_area = float(canvas_w * canvas_h)

    for _ in range(n_strips):
        strip = strip_pool[int(rng.integers(len(strip_pool)))]
        s_rgb = strip.rgb.copy()
        sh, sw = s_rgb.shape[:2]
        ix0, iy0, ix1, iy1 = strip.inner_box
        inner_w = max(1.0, ix1 - ix0)
        inner_h = max(1.0, iy1 - iy0)

        # Target realistic wild Braille scale: area fraction ~0.5%..5.5%, height 22..78 px
        target_area = canvas_area * float(rng.uniform(0.005, 0.055))
        scale_area = math.sqrt(target_area / max(1.0, inner_w * inner_h))
        min_s = 22.0 / inner_h
        max_s = min(78.0 / inner_h, (0.85 * canvas_w) / max(1.0, sw), (0.45 * canvas_h) / max(1.0, sh))
        if max_s <= min_s * 0.8:
            continue
        s = float(np.clip(scale_area, min_s, max(min_s, max_s)))
        nw = max(12, min(canvas_w - 4, int(round(sw * s))))
        nh = max(10, min(canvas_h - 4, int(round(sh * s))))
        interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
        s_res = cv2.resize(s_rgb, (nw, nh), interpolation=interp)
        sx = nw / float(sw)
        sy = nh / float(sh)
        res_inner = (ix0 * sx, iy0 * sy, ix1 * sx, iy1 * sy)

        # Optional random polarity inversion on embossed strips (simulates dark dots on light or light dots on dark)
        if rng.random() < 0.15:
            s_res = 255 - s_res

        # Try up to 12 random non-overlapping placements
        placed = False
        for _attempt in range(12):
            px = int(rng.integers(0, max(1, canvas_w - nw + 1)))
            py = int(rng.integers(0, max(1, canvas_h - nh + 1)))
            cand_box = [px + res_inner[0], py + res_inner[1], px + res_inner[2], py + res_inner[3]]
            # Reject overlap with existing placed boxes (with 8px margin)
            overlap = False
            for eb in placed_boxes:
                if not (cand_box[2] + 8 < eb[0] or cand_box[0] - 8 > eb[2] or cand_box[3] + 8 < eb[1] or cand_box[1] - 8 > eb[3]):
                    overlap = True
                    break
            if overlap:
                continue

            patch_bg = canvas[py : py + nh, px : px + nw].astype(np.float32)
            s_f = s_res.astype(np.float32)

            # Soft local color & illumination matching (65% of pastes) to eliminate seam artifacts
            if rng.random() < 0.65:
                bg_mean = patch_bg.mean(axis=(0, 1), keepdims=True)
                st_mean = s_f.mean(axis=(0, 1), keepdims=True)
                blend = float(rng.uniform(0.35, 0.80))
                # Shift strip mean partially toward local background mean while preserving embossed dot contrast
                s_f = np.clip(s_f + blend * (bg_mean - st_mean), 0.0, 255.0)

            alpha = _feathered_alpha_mask(nh, nw, res_inner)
            blended = alpha * s_f + (1.0 - alpha) * patch_bg
            canvas[py : py + nh, px : px + nw] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
            placed_boxes.append(cand_box)
            placed = True
            break
        if not placed:
            continue

    boxes_arr = (
        np.asarray(placed_boxes, dtype=np.float32).reshape(-1, 4)
        if placed_boxes
        else np.zeros((0, 4), dtype=np.float32)
    )
    return canvas, boxes_arr


def compose_elevator_grid_sample(
    strip_pool: list[RealBrailleStrip],
    neg_backgrounds: list[np.ndarray],
    imgsz: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Phase 4: Real-on-Real Multi-Button Elevator-Grid Copy-Paste (100% real embossed pixels).

    Selects short 2-5 cell real strips (aspect <= 4.2) and arranges 4..12 of them in a
    realistic 1-column or 2-column vertical elevator button grid onto a real non-Braille
    metallic/dark-tinted background so Stage 1 learns to detect EVERY button in dense panels.
    """
    short_pool = [
        s for s in strip_pool if (s.inner_box[2] - s.inner_box[0]) / max(1.0, s.inner_box[3] - s.inner_box[1]) <= 4.2
    ]
    use_pool = short_pool if len(short_pool) >= 12 else strip_pool

    good_bgs = [b for b in neg_backgrounds if min(b.shape[:2]) >= 120 and max(b.shape[:2]) >= 240]
    bg_pool = good_bgs if good_bgs else neg_backgrounds
    bg_src = bg_pool[int(rng.integers(len(bg_pool)))]
    bh_s, bw_s = bg_src.shape[:2]

    canvas_w = int(rng.integers(int(0.65 * imgsz), imgsz + 1))
    canvas_h = int(rng.integers(int(0.75 * imgsz), imgsz + 1))
    scale_bg = max(canvas_w / max(1, bw_s), canvas_h / max(1, bh_s)) * float(rng.uniform(1.0, 1.30))
    if scale_bg > 3.0:
        bg_res = cv2.resize(
            bg_src,
            (max(1, int(round(bw_s * 3.0))), max(1, int(round(bh_s * 3.0)))),
            interpolation=cv2.INTER_LINEAR,
        )
        pad_r = max(0, canvas_w - bg_res.shape[1])
        pad_b = max(0, canvas_h - bg_res.shape[0])
        if pad_r > 0 or pad_b > 0:
            bg_res = cv2.copyMakeBorder(bg_res, 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101)
        ox_b = int(rng.integers(0, max(1, bg_res.shape[1] - canvas_w + 1)))
        oy_b = int(rng.integers(0, max(1, bg_res.shape[0] - canvas_h + 1)))
        canvas = bg_res[oy_b : oy_b + canvas_h, ox_b : ox_b + canvas_w].copy()
    else:
        nbw = max(canvas_w, int(round(bw_s * scale_bg)))
        nbh = max(canvas_h, int(round(bh_s * scale_bg)))
        interp = cv2.INTER_AREA if scale_bg < 1.0 else cv2.INTER_LINEAR
        bg_res = cv2.resize(bg_src, (nbw, nbh), interpolation=interp)
        ox_b = int(rng.integers(0, max(1, nbw - canvas_w + 1)))
        oy_b = int(rng.integers(0, max(1, nbh - canvas_h + 1)))
        canvas = bg_res[oy_b : oy_b + canvas_h, ox_b : ox_b + canvas_w].copy()

    # 55% metallic/dark-slate tone shift mimicking brushed stainless or dark-anodized panels
    if rng.random() < 0.55:
        if rng.random() < 0.50:
            # Desaturated metallic / dark anodized
            g = cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY).astype(np.float32)
            tone = float(rng.uniform(0.35, 1.05))
            tint = rng.uniform(0.92, 1.08, size=(1, 1, 3)).astype(np.float32)
            canvas = np.clip(g[:, :, None] * tone * tint, 0, 255).astype(np.uint8)
        else:
            tint = rng.uniform(0.40, 1.05, size=(1, 1, 3)).astype(np.float32)
            canvas = np.clip(canvas.astype(np.float32) * tint, 0, 255).astype(np.uint8)

    # Choose 1-column (4..7 rows) or 2-column (3..6 rows) elevator button layout
    n_cols = int(rng.choice([1, 2, 2]))
    n_rows = int(rng.integers(3, 7)) if n_cols == 2 else int(rng.integers(4, 8))
    btn_h = float(rng.uniform(22.0, 54.0))
    row_step = btn_h * float(rng.uniform(2.1, 3.4))
    col_step = btn_h * float(rng.uniform(3.4, 5.5))

    grid_h = (n_rows - 1) * row_step + btn_h * 1.6
    grid_w = (n_cols - 1) * col_step + btn_h * 3.8
    if grid_h > canvas_h - 32:
        s_fit = (canvas_h - 32) / max(1.0, grid_h)
        btn_h *= s_fit
        row_step *= s_fit
        col_step *= s_fit
        grid_h = (n_rows - 1) * row_step + btn_h * 1.6
        grid_w = (n_cols - 1) * col_step + btn_h * 3.8
    if grid_w > canvas_w - 32:
        s_fit = (canvas_w - 32) / max(1.0, grid_w)
        btn_h *= s_fit
        row_step *= s_fit
        col_step *= s_fit
        grid_h = (n_rows - 1) * row_step + btn_h * 1.6
        grid_w = (n_cols - 1) * col_step + btn_h * 3.8

    btn_h = max(16.0, btn_h)
    ox0 = int(rng.integers(12, max(13, int(canvas_w - grid_w - 12))))
    oy0 = int(rng.integers(12, max(13, int(canvas_h - grid_h - 12))))

    placed_boxes: list[list[float]] = []
    invert_panel = rng.random() < 0.25

    for r in range(n_rows):
        for c in range(n_cols):
            # Occasional blank slot in a 2-col panel (e.g., asymmetric floor bank)
            if n_rows * n_cols >= 6 and rng.random() < 0.12:
                continue
            strip = use_pool[int(rng.integers(len(use_pool)))]
            s_rgb = strip.rgb.copy()
            sh, sw = s_rgb.shape[:2]
            ix0, iy0, ix1, iy1 = strip.inner_box
            inner_h = max(1.0, iy1 - iy0)
            s = (btn_h * float(rng.uniform(0.90, 1.10))) / inner_h
            nw = max(12, min(int(col_step * 0.85) if n_cols == 2 else canvas_w - 24, int(round(sw * s))))
            nh = max(10, min(int(row_step * 0.80), int(round(sh * s))))
            if nw < 12 or nh < 10:
                continue
            interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
            s_res = cv2.resize(s_rgb, (nw, nh), interpolation=interp)
            sx = nw / float(sw)
            sy = nh / float(sh)
            res_inner = (ix0 * sx, iy0 * sy, ix1 * sx, iy1 * sy)

            if invert_panel or rng.random() < 0.12:
                s_res = 255 - s_res

            px = int(round(ox0 + c * col_step + rng.uniform(-0.08, 0.08) * btn_h))
            py = int(round(oy0 + r * row_step + rng.uniform(-0.08, 0.08) * btn_h))
            px = max(2, min(canvas_w - nw - 2, px))
            py = max(2, min(canvas_h - nh - 2, py))

            cand_box = [px + res_inner[0], py + res_inner[1], px + res_inner[2], py + res_inner[3]]
            if any(
                not (cand_box[2] + 4 < eb[0] or cand_box[0] - 4 > eb[2] or cand_box[3] + 4 < eb[1] or cand_box[1] - 4 > eb[3])
                for eb in placed_boxes
            ):
                continue

            patch_bg = canvas[py : py + nh, px : px + nw].astype(np.float32)
            s_f = s_res.astype(np.float32)
            if rng.random() < 0.80:
                bg_mean = patch_bg.mean(axis=(0, 1), keepdims=True)
                st_mean = s_f.mean(axis=(0, 1), keepdims=True)
                blend = float(rng.uniform(0.45, 0.85))
                s_f = np.clip(s_f + blend * (bg_mean - st_mean), 0.0, 255.0)
            alpha = _feathered_alpha_mask(nh, nw, res_inner)
            canvas[py : py + nh, px : px + nw] = np.clip(alpha * s_f + (1.0 - alpha) * patch_bg, 0.0, 255.0).astype(np.uint8)
            placed_boxes.append(cand_box)

    boxes_arr = (
        np.asarray(placed_boxes, dtype=np.float32).reshape(-1, 4)
        if placed_boxes
        else np.zeros((0, 4), dtype=np.float32)
    )
    return canvas, boxes_arr


def _augment_sample(
    rgb: np.ndarray,
    boxes_xyxy: np.ndarray,
    imgsz: int,
    rng: np.random.Generator,
    *,
    metal_aug: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale/zoom-out, crop, H-flip, mild rotation, and photometric/blur/JPEG jitter."""
    h, w = rgb.shape[:2]
    boxes = boxes_xyxy.copy().astype(np.float32).reshape(-1, 4)

    # 1. Horizontal flip (safe for 1-class braille_region)
    if rng.random() < 0.5:
        rgb = rgb[:, ::-1].copy()
        if len(boxes):
            nx0 = w - boxes[:, 2]
            nx1 = w - boxes[:, 0]
            boxes[:, 0] = nx0
            boxes[:, 2] = nx1

    # 2. Mild rotation (±15 deg) preserving rotated bounding boxes
    if rng.random() < 0.5:
        angle = float(rng.uniform(-15.0, 15.0))
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
        rgb = cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
        if len(boxes):
            corners = np.stack(
                [
                    np.stack([boxes[:, 0], boxes[:, 1]], axis=-1),
                    np.stack([boxes[:, 2], boxes[:, 1]], axis=-1),
                    np.stack([boxes[:, 2], boxes[:, 3]], axis=-1),
                    np.stack([boxes[:, 0], boxes[:, 3]], axis=-1),
                ],
                axis=1,
            )  # [N, 4, 2]
            ones = np.ones((len(boxes), 4, 1), dtype=np.float32)
            pts = np.concatenate([corners, ones], axis=-1) @ M.T  # [N, 4, 2]
            boxes[:, 0] = np.clip(pts[:, :, 0].min(axis=1), 0, w)
            boxes[:, 1] = np.clip(pts[:, :, 1].min(axis=1), 0, h)
            boxes[:, 2] = np.clip(pts[:, :, 0].max(axis=1), 0, w)
            boxes[:, 3] = np.clip(pts[:, :, 1].max(axis=1), 0, h)

    # 3. Multi-scale placement on imgsz x imgsz canvas (zoom-out + zoom-in)
    base_scale = min(imgsz / max(1, w), imgsz / max(1, h))
    if len(boxes) and rng.random() < 0.70:
        scale_mult = float(rng.uniform(0.50, 1.35))
    elif not len(boxes):
        scale_mult = float(rng.uniform(0.60, 1.25))
    else:
        scale_mult = 1.0
    scale = base_scale * scale_mult
    nw = max(16, int(round(w * scale)))
    nh = max(16, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
    if len(boxes):
        boxes *= scale

    pad_col = int(rng.integers(30, 225)) if rng.random() < 0.4 else 114
    canvas = np.full((imgsz, imgsz, 3), pad_col, dtype=np.uint8)

    # Compute placement offset (if larger than imgsz, random crop that keeps at least one box if positive)
    if nw <= imgsz:
        ox = int(rng.integers(0, imgsz - nw + 1))
        src_x0, dst_x0, copy_w = 0, ox, nw
    else:
        max_x0 = nw - imgsz
        if len(boxes):
            pick = boxes[int(rng.integers(len(boxes)))]
            cx = 0.5 * (pick[0] + pick[2])
            lo = int(np.clip(int(cx - imgsz * 0.85), 0, max_x0))
            hi = int(np.clip(int(cx - imgsz * 0.15), lo, max_x0))
            src_x0 = int(rng.integers(lo, hi + 1)) if hi > lo else lo
        else:
            src_x0 = int(rng.integers(0, max_x0 + 1))
        dst_x0, copy_w = 0, imgsz
        ox = -src_x0

    if nh <= imgsz:
        oy = int(rng.integers(0, imgsz - nh + 1))
        src_y0, dst_y0, copy_h = 0, oy, nh
    else:
        max_y0 = nh - imgsz
        if len(boxes):
            pick = boxes[int(rng.integers(len(boxes)))]
            cy = 0.5 * (pick[1] + pick[3])
            lo = int(np.clip(int(cy - imgsz * 0.85), 0, max_y0))
            hi = int(np.clip(int(cy - imgsz * 0.15), lo, max_y0))
            src_y0 = int(rng.integers(lo, hi + 1)) if hi > lo else lo
        else:
            src_y0 = int(rng.integers(0, max_y0 + 1))
        dst_y0, copy_h = 0, imgsz
        oy = -src_y0

    canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = resized[
        src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
    ]

    if len(boxes):
        orig_areas = np.maximum(1.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] + ox, 0.0, float(imgsz))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] + oy, 0.0, float(imgsz))
        new_w = boxes[:, 2] - boxes[:, 0]
        new_h = boxes[:, 3] - boxes[:, 1]
        keep = (new_w >= 6.0) & (new_h >= 4.0) & ((new_w * new_h) / orig_areas >= 0.40)
        boxes = boxes[keep]

    # 4. Photometric jitter (brightness, contrast, gamma, RGB channel gain, occasional grayscale)
    img_f = canvas.astype(np.float32)
    contrast = float(rng.uniform(0.75, 1.30))
    bright = float(rng.uniform(-25.0, 25.0))
    gains = rng.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
    img_f = np.clip(((img_f - 127.5) * contrast + 127.5 + bright) * gains, 0.0, 255.0)
    if rng.random() < 0.30:
        gamma = float(rng.uniform(0.75, 1.35))
        img_f = 255.0 * np.power(np.clip(img_f / 255.0, 0.0, 1.0), gamma)
    if metal_aug:
        # Occasional dark-anodized / recessed low-contrast metallic lighting
        if rng.random() < 0.20:
            dark_gamma = float(rng.uniform(1.35, 2.05))
            img_f = 255.0 * np.power(np.clip(img_f / 255.0, 0.0, 1.0), dark_gamma)
            low_c = float(rng.uniform(0.62, 0.88))
            img_f = np.clip((img_f - img_f.mean()) * low_c + img_f.mean(), 0.0, 255.0)
        # Occasional soft specular glare streak (fluorescent reflections on brushed steel)
        if rng.random() < 0.20:
            yy, xx = np.mgrid[0:imgsz, 0:imgsz].astype(np.float32)
            gx = float(rng.uniform(0.1 * imgsz, 0.9 * imgsz))
            gy = float(rng.uniform(0.1 * imgsz, 0.9 * imgsz))
            ang = float(rng.uniform(0.0, math.pi))
            dx = (xx - gx) * math.cos(ang) + (yy - gy) * math.sin(ang)
            dy = -(xx - gx) * math.sin(ang) + (yy - gy) * math.cos(ang)
            sx = float(rng.uniform(0.12 * imgsz, 0.40 * imgsz))
            sy = float(rng.uniform(0.04 * imgsz, 0.16 * imgsz))
            glare = np.exp(-0.5 * ((dx / sx) ** 2 + (dy / sy) ** 2)) * float(rng.uniform(30.0, 85.0))
            img_f = np.clip(img_f + glare[:, :, None], 0.0, 255.0)
    canvas = img_f.astype(np.uint8)
    if rng.random() < 0.10:
        g = cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY)
        canvas = np.stack([g, g, g], axis=-1)
    if rng.random() < 0.15:
        k = int(rng.choice([3, 5]))
        canvas = cv2.GaussianBlur(canvas, (k, k), 0)
    if rng.random() < 0.20:
        q = int(rng.integers(45, 92))
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                canvas = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    return canvas, boxes


def _collate_batch(samples: list[tuple[np.ndarray, np.ndarray]], imgsz: int, device: str) -> dict:
    imgs = np.stack([s[0] for s in samples])  # [B, H, W, 3]
    boxes_list = []
    cls_list = []
    idx_list = []
    for i, (_, b) in enumerate(samples):
        if len(b):
            xywh = np.concatenate(((b[:, :2] + b[:, 2:]) * 0.5, b[:, 2:] - b[:, :2]), axis=1) / float(imgsz)
            boxes_list.append(xywh.astype(np.float32))
            cls_list.append(np.zeros((len(b), 1), dtype=np.float32))
            idx_list.append(np.full(len(b), i, dtype=np.int64))
    if boxes_list:
        bboxes = torch.from_numpy(np.concatenate(boxes_list, axis=0)).to(device)
        cls = torch.from_numpy(np.concatenate(cls_list, axis=0)).to(device)
        batch_idx = torch.from_numpy(np.concatenate(idx_list, axis=0)).to(device)
    else:
        bboxes = torch.zeros((0, 4), dtype=torch.float32, device=device)
        cls = torch.zeros((0, 1), dtype=torch.float32, device=device)
        batch_idx = torch.zeros((0,), dtype=torch.int64, device=device)
    return {
        "img": torch.from_numpy(imgs.transpose(0, 3, 1, 2).copy()).to(device).float() / 255.0,
        "bboxes": bboxes,
        "cls": cls,
        "batch_idx": batch_idx,
    }


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema_model.buffers(), model.buffers()):
            eb.copy_(b)


def _eval_split_and_negs(
    model,
    manifest: dict,
    val_split: str,
    val_images: dict[str, np.ndarray],
    neg_sign_imgs: dict[str, np.ndarray],
    neg_doc_imgs: dict[str, np.ndarray],
    *,
    imgsz: int,
    conf_thr: float = 0.25,
    iou_thr: float = 0.45,
) -> tuple[dict, dict[str, list[RegionBox]], dict[str, list[RegionBox]], dict[str, list[RegionBox]]]:
    model.eval()
    val_preds = {
        sid: predict_regions(model, rgb, imgsz=imgsz, conf_thr=conf_thr, iou_thr=iou_thr)
        for sid, rgb in val_images.items()
    }
    ns_preds = {
        nid: predict_regions(model, rgb, imgsz=imgsz, conf_thr=conf_thr, iou_thr=iou_thr)
        for nid, rgb in neg_sign_imgs.items()
    }
    nd_preds = {
        nid: predict_regions(model, rgb, imgsz=imgsz, conf_thr=conf_thr, iou_thr=iou_thr)
        for nid, rgb in neg_doc_imgs.items()
    }
    metrics = evaluate_stage1(
        manifest,
        val_split,
        val_preds,
        merge=True,
        neg_sign_preds=ns_preds,
        neg_doc_preds=nd_preds,
    )
    return metrics, val_preds, ns_preds, nd_preds


def _render_val_overlays(
    manifest: dict,
    val_split: str,
    val_images: dict[str, np.ndarray],
    val_preds: dict[str, list[RegionBox]],
    per_scene: list[dict],
    out_path: Path,
) -> None:
    # Show up to 20 scenes (8 worst-coverage first, then remaining best) so failures are impossible to hide
    ordered = sorted(per_scene, key=lambda r: (r["cell_coverage"], -r["gt_cells"]))
    if len(ordered) <= 20:
        chosen = ordered
    else:
        chosen = ordered[:8] + ordered[-8:][::-1]
    cols = 4
    rows = max(1, (len(chosen) + cols - 1) // cols)
    cw, ch = 360, 220
    canvas = Image.new("RGB", (cols * cw, rows * ch + 32), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 8),
        f"Stage-1 {val_split} Overlays (Sorted worst->best) | GT=cyan, Pred=green, Pad=yellow",
        fill=(255, 255, 255),
    )
    for i, item in enumerate(chosen):
        sid = item["scene_id"]
        r, c = divmod(i, cols)
        ox, oy = c * cw, 32 + r * ch
        draw.rectangle([ox + 1, oy + 1, ox + cw - 2, oy + ch - 2], outline=(55, 55, 55))
        im = Image.fromarray(val_images[sid].copy())
        imd = ImageDraw.Draw(im)
        for seg in manifest["scenes"][sid]["segments"]:
            imd.rectangle(seg["box_native"], outline=(0, 220, 255), width=2)
        merged = merge_fragment_boxes(val_preds.get(sid, []))
        for b in merged:
            imd.rectangle([b.x0, b.y0, b.x1, b.y1], outline=(0, 255, 80), width=2)
            pb = pad_region_box(b, im.width, im.height)
            imd.rectangle(pb, outline=(255, 220, 0), width=1)
        im.thumbnail((cw - 12, ch - 30))
        canvas.paste(im, (ox + 6, oy + 24))
        lbl = f"{sid}: cov={item['cell_coverage']*100:.0f}% ({item['covered_cells']}/{item['gt_cells']}) pred={item['pred_boxes']}"
        draw.text((ox + 6, oy + 4), lbl[:54], fill=(200, 235, 255))
    canvas.save(out_path, quality=88)


def _render_copypaste_preview(
    strip_pool: list[RealBrailleStrip],
    neg_data: list[np.ndarray],
    imgsz: int,
    seed: int,
    out_path: Path,
) -> None:
    rng = np.random.default_rng(seed + 77)
    cols, rows = 4, 4
    cw, ch = 320, 260
    canvas = Image.new("RGB", (cols * cw, rows * ch + 30), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 7),
        "Arm S1-B Real-on-Real Copy-Paste Samples (100% Real Braille Pixels + Feathered Color-Matched Blending)",
        fill=(255, 255, 255),
    )
    for i in range(cols * rows):
        rgb, boxes = compose_copy_paste_sample(strip_pool, neg_data, imgsz, rng)
        aug_rgb, aug_boxes = _augment_sample(rgb, boxes, imgsz, rng)
        im = Image.fromarray(aug_rgb)
        imd = ImageDraw.Draw(im)
        for bx0, by0, bx1, by1 in aug_boxes:
            imd.rectangle([bx0, by0, bx1, by1], outline=(0, 255, 100), width=3)
        im.thumbnail((cw - 10, ch - 26))
        r, c = divmod(i, cols)
        ox, oy = c * cw, 30 + r * ch
        draw.rectangle([ox + 1, oy + 1, ox + cw - 2, oy + ch - 2], outline=(55, 55, 55))
        canvas.paste(im, (ox + 5, oy + 20))
        draw.text((ox + 5, oy + 3), f"sample {i + 1}: {len(aug_boxes)} strips", fill=(180, 235, 255))
    canvas.save(out_path, quality=88)


def preflight_stage1(
    *,
    manifest_path: Path,
    split: str,
    val_split: str | None = None,
    copy_paste_prob: float = 0.0,
    copy_paste_closeup_split: str | None = None,
    init_checkpoint: Path | None = None,
    synth_manifest_path: Path | None = None,
    synth3d_prob: float = 0.0,
    synth3d_neg_prob: float = 0.0,
    cooldown_epochs: int = 0,
    cooldown_synth_prob: float = 0.0,
) -> dict:
    """Fail-fast preflight validation so Stage-1 training can NEVER silently skip synthetic data or weights."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Stage-1 manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    resolved_val_split = val_split or "clean_val_v2_wild"
    for name, sp in (("split", split), ("val_split", resolved_val_split)):
        ids = manifest.get("splits", {}).get(sp)
        if not ids:
            raise ValueError(f"Stage-1 {name}={sp!r} is missing or empty in {manifest_path}")

    if copy_paste_prob > 0.0 and copy_paste_closeup_split is not None:
        cp_ids = manifest.get("splits", {}).get(copy_paste_closeup_split)
        if not cp_ids:
            raise ValueError(
                f"Stage-1 copy_paste_closeup_split={copy_paste_closeup_split!r} is missing or empty in {manifest_path}"
            )

    if init_checkpoint is not None and not init_checkpoint.exists():
        raise FileNotFoundError(f"Stage-1 --init-checkpoint not found: {init_checkpoint}")

    if not (0.0 <= synth3d_prob < 1.0):
        raise ValueError(f"synth3d_prob must be in [0, 1), got {synth3d_prob}")
    if not (0.0 <= synth3d_neg_prob <= 1.0):
        raise ValueError(f"synth3d_neg_prob must be in [0, 1], got {synth3d_neg_prob}")
    if not (0.0 <= cooldown_synth_prob < 1.0):
        raise ValueError(f"cooldown_synth_prob must be in [0, 1), got {cooldown_synth_prob}")
    if cooldown_epochs < 0:
        raise ValueError(f"cooldown_epochs must be >= 0, got {cooldown_epochs}")

    wants_synth_pos = synth3d_prob > 0.0 or cooldown_synth_prob > 0.0
    wants_synth_neg = synth3d_neg_prob > 0.0
    if (wants_synth_pos or wants_synth_neg) and synth_manifest_path is None:
        raise ValueError(
            "Stage-1 synthetic sampling requested "
            f"(synth3d_prob={synth3d_prob}, synth3d_neg_prob={synth3d_neg_prob}, "
            f"cooldown_synth_prob={cooldown_synth_prob}) without --synth-manifest"
        )

    synth_pos_count = 0
    synth_neg_count = 0
    synth_archetypes: dict[str, int] = {}
    synth_patterns = 0
    if synth_manifest_path is not None:
        if not synth_manifest_path.exists():
            raise FileNotFoundError(f"Stage-1 --synth-manifest not found: {synth_manifest_path}")
        if not (wants_synth_pos or wants_synth_neg):
            raise ValueError(
                f"Stage-1 --synth-manifest {synth_manifest_path} was provided, "
                "but synth3d_prob, synth3d_neg_prob, and cooldown_synth_prob are all 0.0"
            )
        sm = json.loads(synth_manifest_path.read_text(encoding="utf-8"))
        pos_ids = sm.get("splits", {}).get("synth_3d_train", [])
        neg_items = sm.get("negatives", {}).get("synth_3d_hard_neg", [])
        scenes = sm.get("scenes", {})

        missing_imgs: list[str] = []
        pattern_set: set[int] = set()
        for sid in pos_ids:
            if sid not in scenes:
                raise ValueError(f"Stage-1 synth manifest {synth_manifest_path} missing scene entry {sid!r}")
            sc = scenes[sid]
            segs = sc.get("segments") or []
            if not segs:
                raise ValueError(f"Stage-1 synth scene {sid!r} has 0 segments")
            img_p = ROOT / sc["image"]
            if not img_p.exists():
                missing_imgs.append(str(img_p))
            arch = str(sc.get("archetype", "unknown"))
            synth_archetypes[arch] = synth_archetypes.get(arch, 0) + 1
            for seg in segs:
                for c in seg.get("cells_native") or []:
                    m = int(c.get("mask", 0))
                    if 1 <= m <= 63:
                        pattern_set.add(m)
        for item in neg_items:
            img_p = ROOT / item["image"]
            if not img_p.exists():
                missing_imgs.append(str(img_p))
        if missing_imgs:
            raise FileNotFoundError(
                f"Stage-1 synth manifest {synth_manifest_path} references {len(missing_imgs)} missing image(s), "
                f"first: {missing_imgs[0]}"
            )
        synth_pos_count = len(pos_ids)
        synth_neg_count = len(neg_items)
        synth_patterns = len(pattern_set)
        if wants_synth_pos and synth_pos_count == 0:
            raise ValueError(
                f"Stage-1 synth3d_prob={synth3d_prob} requested, but synth_3d_train is empty in {synth_manifest_path}"
            )
        if wants_synth_neg and synth_neg_count == 0:
            raise ValueError(
                f"Stage-1 synth3d_neg_prob={synth3d_neg_prob} requested, "
                f"but negatives.synth_3d_hard_neg is empty in {synth_manifest_path}"
            )

    return {
        "ok": True,
        "manifest": str(manifest_path),
        "split": split,
        "val_split": resolved_val_split,
        "real_train_scenes": len(manifest["splits"][split]),
        "val_scenes": len(manifest["splits"][resolved_val_split]),
        "init_checkpoint": str(init_checkpoint) if init_checkpoint is not None else None,
        "synth_manifest": str(synth_manifest_path) if synth_manifest_path is not None else None,
        "synth3d_pos_scenes": synth_pos_count,
        "synth3d_neg_scenes": synth_neg_count,
        "synth3d_prob": synth3d_prob,
        "synth3d_neg_prob": synth3d_neg_prob,
        "cooldown_epochs": cooldown_epochs,
        "cooldown_synth_prob": cooldown_synth_prob,
        "synth_archetypes": synth_archetypes,
        "synth_distinct_6bit_patterns": synth_patterns,
    }


def train_stage1(
    *,
    manifest_path: Path,
    split: str,
    val_split: str | None = None,
    out_dir: Path,
    imgsz: int,
    epochs: int,
    batch_size: int,
    lr: float,
    neg_prob: float,
    copy_paste_prob: float = 0.0,
    elevator_grid_prob: float = 0.0,
    metal_aug: bool = False,
    copy_paste_closeup_split: str | None = None,
    init_checkpoint: Path | None = None,
    synth_manifest_path: Path | None = None,
    synth3d_prob: float = 0.0,
    synth3d_neg_prob: float = 0.0,
    hard_neg_doc_boost: float = 1.0,
    cooldown_epochs: int = 0,
    cooldown_synth_prob: float = 0.0,
    eval_every: int = 15,
    arch: str = "clean_rtmdet_s",
    coco_weights: Path | None = None,
    seed: int,
    device: str,
) -> dict:
    if min(epochs, batch_size, eval_every) <= 0 or not 0 <= neg_prob < 1:
        raise ValueError("Invalid training budget or negative probability")
    preflight = preflight_stage1(
        manifest_path=manifest_path,
        split=split,
        val_split=val_split,
        copy_paste_prob=copy_paste_prob,
        copy_paste_closeup_split=copy_paste_closeup_split,
        init_checkpoint=init_checkpoint,
        synth_manifest_path=synth_manifest_path,
        synth3d_prob=synth3d_prob,
        synth3d_neg_prob=synth3d_neg_prob,
        cooldown_epochs=cooldown_epochs,
        cooldown_synth_prob=cooldown_synth_prob,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    random.seed(seed)
    torch.manual_seed(seed)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    val_split = preflight["val_split"]
    train_ids = manifest["splits"][split]
    val_ids = manifest["splits"][val_split]

    # Preload train positives into RAM
    pos_data: list[tuple[np.ndarray, np.ndarray]] = []
    for sid in train_ids:
        sc = manifest["scenes"][sid]
        rgb = np.asarray(load_image(ROOT / sc["image"], "RGB"))
        boxes = np.asarray([seg["box_native"] for seg in sc["segments"]], dtype=np.float32).reshape(-1, 4)
        pos_data.append((rgb, boxes))

    # Preload train hard negatives (sign headers from train split + verified Wikimedia full negs + public neg docs)
    train_id_set = set(train_ids)
    neg_data: list[np.ndarray] = []
    for item in manifest["negatives"]["neg_train_sign_crops"]:
        if item["scene_id"] in train_id_set:
            rgb = np.asarray(load_image(ROOT / item["image"], "RGB"))
            x0, y0, x1, y1 = item["crop_box"]
            neg_data.append(rgb[y0:y1, x0:x1].copy())
    for item in manifest["negatives"].get("neg_train_wikimedia_full", []):
        rgb = np.asarray(load_image(ROOT / item["image"], "RGB"))
        if max(rgb.shape[:2]) > 1024:
            s = 1024.0 / max(rgb.shape[:2])
            rgb = cv2.resize(rgb, (int(round(rgb.shape[1] * s)), int(round(rgb.shape[0] * s))), interpolation=cv2.INTER_AREA)
        neg_data.append(rgb)
    for rel_img in manifest["negatives"]["neg_train_public_docs"]:
        rgb = np.asarray(load_image(ROOT / rel_img, "RGB"))
        if max(rgb.shape[:2]) > 1024:
            s = 1024.0 / max(rgb.shape[:2])
            rgb = cv2.resize(rgb, (int(round(rgb.shape[1] * s)), int(round(rgb.shape[0] * s))), interpolation=cv2.INTER_AREA)
        # Optional hard-negative boost for dense printed text / book / grid pages
        n_rep = max(1, int(round(hard_neg_doc_boost)))
        for _ in range(n_rep):
            neg_data.append(rgb)

    # Optional clean-room Track-A 3D synthetic scenes & matched 3D hard negatives
    # Strictly validated by preflight_stage1() and sampled via decoupled probabilities!
    synth_pos_data: list[tuple[np.ndarray, np.ndarray]] = []
    synth_neg_data: list[np.ndarray] = []
    if synth_manifest_path is not None:
        sm = json.loads(synth_manifest_path.read_text(encoding="utf-8"))
        for sid in sm["splits"]["synth_3d_train"]:
            sc = sm["scenes"][sid]
            rgb = np.asarray(load_image(ROOT / sc["image"], "RGB"))
            boxes = np.asarray([seg["box_native"] for seg in sc["segments"]], dtype=np.float32).reshape(-1, 4)
            synth_pos_data.append((rgb, boxes))
        for item in sm.get("negatives", {}).get("synth_3d_hard_neg", []):
            rgb = np.asarray(load_image(ROOT / item["image"], "RGB"))
            synth_neg_data.append(rgb)

    # Optional Real-on-Real Copy-Paste strip pool (Arm S1-B / Phase 4 elevator grids)
    strip_pool: list[RealBrailleStrip] = []
    if copy_paste_prob > 0.0:
        strip_pool = extract_real_strip_pool(
            manifest,
            wild_split=split,
            closeup_split=copy_paste_closeup_split,
            seed=seed,
        )
        if not strip_pool or not neg_data:
            raise RuntimeError("Copy-Paste requested but strip_pool or neg_data is empty")
        _render_copypaste_preview(strip_pool, neg_data, imgsz, seed, out_dir / "copypaste_samples.jpg")
        if elevator_grid_prob > 0.0:
            # Render quick 16-panel sanity preview of real-pixel elevator-grid composites
            erng = np.random.default_rng(seed + 177)
            cols, rows, cw, ch = 4, 4, 320, 260
            ecanv = Image.new("RGB", (cols * cw, rows * ch + 30), (20, 20, 20))
            edraw = ImageDraw.Draw(ecanv)
            edraw.text((8, 7), "Phase 4 Real-on-Real Multi-Button Elevator-Grid Samples (100% Real Braille Pixels)", fill=(255, 255, 255))
            for i in range(cols * rows):
                ergb, eboxes = compose_elevator_grid_sample(strip_pool, neg_data, imgsz, erng)
                argb, aboxes = _augment_sample(ergb, eboxes, imgsz, erng, metal_aug=metal_aug)
                im = Image.fromarray(argb)
                imd = ImageDraw.Draw(im)
                for bx0, by0, bx1, by1 in aboxes:
                    imd.rectangle([bx0, by0, bx1, by1], outline=(0, 255, 100), width=3)
                im.thumbnail((cw - 10, ch - 26))
                r, c = divmod(i, cols)
                ox, oy = c * cw, 30 + r * ch
                edraw.rectangle([ox + 1, oy + 1, ox + cw - 2, oy + ch - 2], outline=(55, 55, 55))
                ecanv.paste(im, (ox + 5, oy + 20))
                edraw.text((ox + 5, oy + 3), f"grid {i + 1}: {len(aboxes)} buttons", fill=(180, 235, 255))
            ecanv.save(out_dir / "elevator_grid_samples.jpg", quality=88)

    # Preload val & val/eval negatives (supports both clean manifest `neg_val_sign_crops` and NSCR `neg_eval_sign_crops`)
    val_images = {sid: np.asarray(load_image(ROOT / manifest["scenes"][sid]["image"], "RGB")) for sid in val_ids}
    val_neg_key = "neg_val_sign_crops" if "neg_val_sign_crops" in manifest["negatives"] else "neg_eval_sign_crops"
    neg_sign_imgs = {}
    for item in manifest["negatives"][val_neg_key]:
        rgb = np.asarray(load_image(ROOT / item["image"], "RGB"))
        x0, y0, x1, y1 = item["crop_box"]
        neg_sign_imgs[item["id"]] = rgb[y0:y1, x0:x1].copy()
    for item in manifest["negatives"].get("neg_val_wikimedia_full", []):
        rgb = np.asarray(load_image(ROOT / item["image"], "RGB"))
        neg_sign_imgs[item["id"]] = rgb
    neg_doc_imgs = {
        rel_img: np.asarray(load_image(ROOT / rel_img, "RGB"))
        for rel_img in manifest["negatives"]["neg_eval_public_docs"]
    }

    # Virtual samples per epoch: keep wild scenes 1x per epoch, plus proportional Copy-Paste composites if enabled
    n_pos_epoch = len(pos_data) if copy_paste_prob <= 0.0 else int(round(len(pos_data) / max(0.25, 1.0 - copy_paste_prob)))
    print(
        f"[stage1] split={split} ({len(pos_data)} wild pos, {len(neg_data)} neg, "
        f"cp_prob={copy_paste_prob:.2f} pool={len(strip_pool)}, "
        f"synth3d_pos={len(synth_pos_data)}@{synth3d_prob:.2f}, synth3d_neg={len(synth_neg_data)}@{synth3d_neg_prob:.2f}, "
        f"init={'ckpt:' + init_checkpoint.name if init_checkpoint else 'coco'}) | "
        f"val={val_split}({len(val_images)}) | imgsz={imgsz} epochs={epochs} bs={batch_size} lr={lr}",
        flush=True,
    )

    if arch in ("clean_yolox_s", "clean_mnv4", "clean_rtmdet_s"):
        from debrailler_train.clean_loss import AnchorFreeDetectionLoss

        default_init = (
            RTMDET_S_INIT_PATH
            if arch == "clean_rtmdet_s"
            else (MNV4_INIT_PATH if arch == "clean_mnv4" else COCO_YOLOX_S_PATH)
        )
        if init_checkpoint is not None:
            model = make_region_model(device=device, seed=seed, checkpoint=init_checkpoint, arch=arch)
        else:
            model = make_region_model(
                device=device,
                seed=seed,
                pretrained_coco=coco_weights or default_init,
                arch=arch,
            )
        ema = copy.deepcopy(model).eval()
        criterion = AnchorFreeDetectionLoss(model).to(device)
        loaded_u = [m for m in sys.modules if m == "ultralytics" or m.startswith("ultralytics.")]
        if loaded_u:
            raise RuntimeError(f"Forbidden Ultralytics import in clean Stage-1 run: {loaded_u}")
    else:
        raise ValueError("Only clean-room Apache-2.0 Stage-1 training is supported (use --arch clean_rtmdet_s).")

    steps_per_epoch = max(1, math.ceil(n_pos_epoch / max(1, batch_size - 1)))
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(total_steps // 10, 100)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=5e-4)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    best_score = -1e9
    best_metrics: dict = {}
    history: list[dict] = []
    global_step = 0
    empty_boxes = np.zeros((0, 4), dtype=np.float32)
    drawn_counts: dict[str, int] = {
        "real_pos": 0,
        "synth3d_pos": 0,
        "copy_paste": 0,
        "real_neg": 0,
        "synth3d_neg": 0,
    }

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(pos_data))
        ep_loss = 0.0
        ep_box = 0.0
        ep_cls = 0.0
        ep_dfl = 0.0
        n_batches = 0

        idx_ptr = 0
        pos_drawn = 0
        eff_synth3d_prob = (
            cooldown_synth_prob
            if (cooldown_epochs > 0 and epoch > epochs - cooldown_epochs)
            else synth3d_prob
        )
        while pos_drawn < n_pos_epoch:
            samples: list[tuple[np.ndarray, np.ndarray]] = []
            for b_i in range(batch_size):
                if (neg_data or synth_neg_data) and (
                    (b_i == batch_size - 1 and rng.random() < min(1.0, neg_prob * batch_size))
                    or (b_i < batch_size - 1 and rng.random() < neg_prob * 0.5)
                ):
                    if synth_neg_data and rng.random() < synth3d_neg_prob:
                        neg_img = synth_neg_data[int(rng.integers(len(synth_neg_data)))]
                        drawn_counts["synth3d_neg"] += 1
                    else:
                        neg_img = neg_data[int(rng.integers(len(neg_data)))]
                        drawn_counts["real_neg"] += 1
                    samples.append(_augment_sample(neg_img, empty_boxes, imgsz, rng, metal_aug=metal_aug))
                elif synth_pos_data and eff_synth3d_prob > 0.0 and rng.random() < eff_synth3d_prob:
                    si = int(rng.integers(len(synth_pos_data)))
                    pos_drawn += 1
                    drawn_counts["synth3d_pos"] += 1
                    samples.append(_augment_sample(synth_pos_data[si][0], synth_pos_data[si][1], imgsz, rng, metal_aug=metal_aug))
                elif strip_pool and rng.random() < copy_paste_prob:
                    if elevator_grid_prob > 0.0 and rng.random() < elevator_grid_prob:
                        cp_rgb, cp_boxes = compose_elevator_grid_sample(strip_pool, neg_data, imgsz, rng)
                    else:
                        cp_rgb, cp_boxes = compose_copy_paste_sample(strip_pool, neg_data, imgsz, rng)
                    samples.append(_augment_sample(cp_rgb, cp_boxes, imgsz, rng, metal_aug=metal_aug))
                    pos_drawn += 1
                    drawn_counts["copy_paste"] += 1
                else:
                    pi = int(order[idx_ptr % len(order)])
                    idx_ptr += 1
                    pos_drawn += 1
                    drawn_counts["real_pos"] += 1
                    samples.append(_augment_sample(pos_data[pi][0], pos_data[pi][1], imgsz, rng, metal_aug=metal_aug))

            batch = _collate_batch(samples, imgsz, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                preds = model(batch["img"])
                loss_vec, loss_items = criterion(preds, batch)
                loss = loss_vec.sum()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch} step {global_step}: {loss_items}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            ema_decay = 0.995 * (1.0 - math.exp(-global_step / 200.0))
            _update_ema(ema, model, ema_decay)

            ep_loss += float(loss.item())
            if isinstance(loss_items, dict):
                ep_box += float(loss_items["box_loss"].item())
                ep_cls += float(loss_items["cls_loss"].item())
                ep_dfl += float(loss_items["dfl_loss"].item())
            else:
                ep_box += float(loss_items[0].item())
                ep_cls += float(loss_items[1].item())
                ep_dfl += float(loss_items[2].item())
            n_batches += 1

        if epoch % eval_every == 0 or epoch == epochs:
            val_m, _, _, _ = _eval_split_and_negs(
                ema, manifest, val_split, val_images, neg_sign_imgs, neg_doc_imgs, imgsz=imgsz, conf_thr=0.25
            )
            neg_fps = val_m["neg_sign_crops"]["total_fp_boxes"] + val_m["neg_public_docs"]["total_fp_boxes"]
            sel_score = 0.65 * val_m["cell_coverage_recall_pct"] + 0.35 * val_m["region_f1_pct"] - 0.5 * neg_fps
            row = {
                "epoch": epoch,
                "step": global_step,
                "loss": round(ep_loss / max(1, n_batches), 4),
                "box": round(ep_box / max(1, n_batches), 4),
                "cls": round(ep_cls / max(1, n_batches), 4),
                "dfl": round(ep_dfl / max(1, n_batches), 4),
                "val_cell_cov_pct": val_m["cell_coverage_recall_pct"],
                "val_reg_rec_pct": val_m["region_recall_pct"],
                "val_reg_prec_pct": val_m["region_precision_pct"],
                "val_reg_f1_pct": val_m["region_f1_pct"],
                "neg_sign_fps": val_m["neg_sign_crops"]["total_fp_boxes"],
                "neg_doc_fps": val_m["neg_public_docs"]["total_fp_boxes"],
                "sel_score": round(sel_score, 3),
            }
            history.append(row)
            print(
                f"  ep {epoch:3d}/{epochs} (step {global_step:4d}) | loss={row['loss']:.3f} | "
                f"val cell_cov={row['val_cell_cov_pct']:.2f}% reg_rec={row['val_reg_rec_pct']:.2f}% "
                f"prec={row['val_reg_prec_pct']:.2f}% F1={row['val_reg_f1_pct']:.2f}% | "
                f"neg_fp={row['neg_sign_fps']}+{row['neg_doc_fps']}",
                flush=True,
            )
            if sel_score > best_score:
                best_score = sel_score
                best_metrics = {k: v for k, v in val_m.items() if k != "per_scene"}
                torch.save(
                    {
                        "arch": arch,
                        "ema": ema.state_dict(),
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "imgsz": imgsz,
                        "split": split,
                        "val_split": val_split,
                        "copy_paste_prob": copy_paste_prob,
                        "copy_paste_closeup_split": copy_paste_closeup_split,
                        "seed": seed,
                        "val_metrics_conf025": best_metrics,
                    },
                    out_dir / "best.pt",
                )

    torch.save(
        {
            "arch": arch,
            "ema": ema.state_dict(),
            "model": model.state_dict(),
            "epoch": epochs,
            "imgsz": imgsz,
            "split": split,
            "val_split": val_split,
            "copy_paste_prob": copy_paste_prob,
            "copy_paste_closeup_split": copy_paste_closeup_split,
            "seed": seed,
        },
        out_dir / "last.pt",
    )

    # Calibrate confidence threshold on best.pt strictly on val_split + clean/eval negatives
    best_model = make_region_model(device=device, checkpoint=out_dir / "best.pt").eval()
    raw_val_preds = {sid: predict_regions(best_model, rgb, imgsz=imgsz, conf_thr=0.05) for sid, rgb in val_images.items()}
    raw_ns_preds = {nid: predict_regions(best_model, rgb, imgsz=imgsz, conf_thr=0.05) for nid, rgb in neg_sign_imgs.items()}
    raw_nd_preds = {nid: predict_regions(best_model, rgb, imgsz=imgsz, conf_thr=0.05) for nid, rgb in neg_doc_imgs.items()}

    sweep: list[dict] = []
    chosen_thr = 0.25
    chosen_obj = -1e9
    chosen_full_eval: dict = {}
    for thr in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
        vp = {k: [b for b in v if b.score >= thr] for k, v in raw_val_preds.items()}
        nsp = {k: [b for b in v if b.score >= thr] for k, v in raw_ns_preds.items()}
        ndp = {k: [b for b in v if b.score >= thr] for k, v in raw_nd_preds.items()}
        m = evaluate_stage1(manifest, val_split, vp, merge=True, neg_sign_preds=nsp, neg_doc_preds=ndp)
        nfp = m["neg_sign_crops"]["total_fp_boxes"] + m["neg_public_docs"]["total_fp_boxes"]
        obj = 0.70 * m["cell_coverage_recall_pct"] + 0.30 * m["region_f1_pct"] - 0.5 * nfp
        sweep.append(
            {
                "conf_thr": thr,
                "cell_coverage_recall_pct": m["cell_coverage_recall_pct"],
                "region_recall_pct": m["region_recall_pct"],
                "region_precision_pct": m["region_precision_pct"],
                "region_f1_pct": m["region_f1_pct"],
                "scenes_100pct_covered": m["scenes_100pct_covered"],
                "scenes_zero_det": m["scenes_zero_det"],
                "neg_sign_fps": m["neg_sign_crops"]["total_fp_boxes"],
                "neg_doc_fps": m["neg_public_docs"]["total_fp_boxes"],
                "objective": round(obj, 3),
            }
        )
        if obj > chosen_obj:
            chosen_obj = obj
            chosen_thr = thr
            chosen_full_eval = m

    final_vp = {k: [b for b in v if b.score >= chosen_thr] for k, v in raw_val_preds.items()}
    _render_val_overlays(manifest, val_split, val_images, final_vp, chosen_full_eval["per_scene"], out_dir / "val_overlays.jpg")

    result = {
        "manifest": str(manifest_path.relative_to(ROOT)) if manifest_path.is_relative_to(ROOT) else str(manifest_path),
        "split": split,
        "val_split": val_split,
        "imgsz": imgsz,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "neg_prob": neg_prob,
        "copy_paste_prob": copy_paste_prob,
        "copy_paste_closeup_split": copy_paste_closeup_split,
        "copy_paste_pool_size": len(strip_pool),
        "arch": arch,
        "metal_aug": metal_aug,
        "elevator_grid_prob": elevator_grid_prob,
        "synth_manifest": (
            str(synth_manifest_path.relative_to(ROOT))
            if (synth_manifest_path and synth_manifest_path.is_relative_to(ROOT))
            else (str(synth_manifest_path) if synth_manifest_path else None)
        ),
        "synth3d_prob": synth3d_prob,
        "synth3d_neg_prob": synth3d_neg_prob,
        "synth3d_pos_count": len(synth_pos_data),
        "synth3d_neg_count": len(synth_neg_data),
        "hard_neg_doc_boost": hard_neg_doc_boost,
        "cooldown_epochs": cooldown_epochs,
        "cooldown_synth_prob": cooldown_synth_prob,
        "drawn_counts": drawn_counts,
        "preflight": preflight,
        "seed": seed,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "selected_conf_thr": chosen_thr,
        "selected_val_metrics": {k: v for k, v in chosen_full_eval.items() if k != "per_scene"},
        "threshold_sweep": sweep,
        "history": history,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--split", default="clean_train_v2_s1")
    ap.add_argument("--val-split", default=None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT / "run_960")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--neg-prob", type=float, default=0.18)
    ap.add_argument("--copy-paste-prob", type=float, default=0.0)
    ap.add_argument("--elevator-grid-prob", type=float, default=0.0)
    ap.add_argument("--metal-aug", action="store_true")
    ap.add_argument("--copy-paste-closeup-split", default=None)
    ap.add_argument("--init-checkpoint", type=Path, default=None)
    ap.add_argument("--synth-manifest", type=Path, default=None)
    ap.add_argument("--synth3d-prob", type=float, default=0.0)
    ap.add_argument("--synth3d-neg-prob", type=float, default=0.0)
    ap.add_argument("--hard-neg-doc-boost", type=float, default=1.0)
    ap.add_argument("--cooldown-epochs", type=int, default=0)
    ap.add_argument("--cooldown-synth-prob", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--arch", choices=("clean_yolox_s", "clean_mnv4", "clean_rtmdet_s"), default="clean_rtmdet_s")
    ap.add_argument("--coco-weights", type=Path, default=None)
    ap.add_argument("--preflight-only", action="store_true", help="Verify manifests, splits, and synth pools then exit")
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.preflight_only:
        pf = preflight_stage1(
            manifest_path=args.manifest,
            split=args.split,
            val_split=args.val_split,
            copy_paste_prob=args.copy_paste_prob,
            copy_paste_closeup_split=args.copy_paste_closeup_split,
            init_checkpoint=args.init_checkpoint,
            synth_manifest_path=args.synth_manifest,
            synth3d_prob=args.synth3d_prob,
            synth3d_neg_prob=args.synth3d_neg_prob,
            cooldown_epochs=args.cooldown_epochs,
            cooldown_synth_prob=args.cooldown_synth_prob,
        )
        print(json.dumps(pf, indent=2))
        return

    res = train_stage1(
        manifest_path=args.manifest,
        split=args.split,
        val_split=args.val_split,
        out_dir=args.out,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        neg_prob=args.neg_prob,
        copy_paste_prob=args.copy_paste_prob,
        elevator_grid_prob=args.elevator_grid_prob,
        metal_aug=args.metal_aug,
        copy_paste_closeup_split=args.copy_paste_closeup_split,
        init_checkpoint=args.init_checkpoint,
        synth_manifest_path=args.synth_manifest,
        synth3d_prob=args.synth3d_prob,
        synth3d_neg_prob=args.synth3d_neg_prob,
        hard_neg_doc_boost=args.hard_neg_doc_boost,
        cooldown_epochs=args.cooldown_epochs,
        cooldown_synth_prob=args.cooldown_synth_prob,
        eval_every=args.eval_every,
        arch=args.arch,
        coco_weights=args.coco_weights,
        seed=args.seed,
        device=args.device,
    )
    print("\n=== STAGE 1 SUMMARY ===")
    print(json.dumps({"selected_conf_thr": res["selected_conf_thr"], **res["selected_val_metrics"]}, indent=2))


if __name__ == "__main__":
    main()

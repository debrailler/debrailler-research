"""Shared Stage-2 natural-scene crop loading, scale normalization, and Braille-safe augmentations.

Guarantees identical data splits, simulated Stage-1 crop jitter, exact symmetry
permutations (H-flip: 1<->4,2<->5,3<->6; V-flip: 1<->3,4<->6), and hard-negative
crops across all Stage-2 arms (3.0 yolo63, 3A factorized YOLO, 3B HybridReader).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json

import cv2
import numpy as np

from debrailler_data.annotation import ROOT, load_image
from debrailler_data.braille_cells import horizontal_flip, mask_to_class_id, vertical_flip


@dataclass
class SceneEntry:
    scene_id: str
    rgb: np.ndarray
    all_cells: np.ndarray  # [M, 5]: x0, y0, x1, y1, mask
    segments: list[tuple[str, tuple[float, float, float, float], np.ndarray]]  # (seg_id, box, cells [K,5])


def load_clean_book_replay_entries(
    manifest: dict,
    *,
    single_sided_only: bool = True,
) -> list[SceneEntry]:
    """Load clean Angelina/DSBI book pages as line-grouped SceneEntries for Stage-2 strip replay."""
    entries: list[SceneEntry] = []
    for item in manifest.get("clean_book_replay", []):
        ann_p = ROOT / item["annotation"]
        if not ann_p.exists():
            continue
        ann = json.loads(ann_p.read_text(encoding="utf-8"))
        raw_cells = ann.get("cells", [])
        if single_sided_only and any(c.get("side") == "verso" for c in raw_cells):
            continue
        recto_cells = [
            c
            for c in raw_cells
            if c.get("side", "recto") == "recto"
            and c.get("box") is not None
            and 1 <= int(c.get("dots", 0)) <= 63
        ]
        if not recto_cells:
            continue

        rgb = np.asarray(load_image(ROOT / ann["image"], "RGB"))
        by_line: dict[int, list[list[float]]] = defaultdict(list)
        all_c: list[list[float]] = []
        for c in recto_cells:
            x0, y0, x1, y1 = (float(v) for v in c["box"])
            row = [x0, y0, x1, y1, float(int(c["dots"]))]
            all_c.append(row)
            by_line[int(c.get("line", 0))].append(row)

        segs: list[tuple[str, tuple[float, float, float, float], np.ndarray]] = []
        for line_idx in sorted(by_line.keys()):
            lcells = sorted(by_line[line_idx], key=lambda r: r[0])
            if len(lcells) < 2:
                continue
            arr = np.asarray(lcells, dtype=np.float32)
            box = (
                float(arr[:, 0].min()),
                float(arr[:, 1].min()),
                float(arr[:, 2].max()),
                float(arr[:, 3].max()),
            )
            segs.append((f"{item['page_id']}_L{line_idx}", box, arr))
        if segs:
            entries.append(
                SceneEntry(
                    scene_id=f"book_{item['page_id']}",
                    rgb=rgb,
                    all_cells=np.asarray(all_c, dtype=np.float32).reshape(-1, 5),
                    segments=segs,
                )
            )
    return entries


def load_stage2_corpus(
    manifest: dict,
    split: str,
    *,
    extra_neg_scene_ids: set[str] | None = None,
) -> tuple[list[SceneEntry], list[np.ndarray]]:
    """Preload training scenes (with all native cell boxes) and hard-negative images into RAM."""
    train_ids = manifest["splits"][split]
    train_set = set(train_ids) | (set(extra_neg_scene_ids) if extra_neg_scene_ids else set())
    entries: list[SceneEntry] = []

    for sid in train_ids:
        sc = manifest["scenes"][sid]
        rgb = np.asarray(load_image(ROOT / sc["image"], "RGB"))
        all_c: list[list[float]] = []
        segs: list[tuple[str, tuple[float, float, float, float], np.ndarray]] = []
        for seg in sc["segments"]:
            cells = seg.get("cells_native") or []
            if not cells:
                continue
            arr = np.asarray(
                [[c["x0"], c["y0"], c["x1"], c["y1"], float(c["mask"])] for c in cells],
                dtype=np.float32,
            )
            all_c.extend(arr.tolist())
            segs.append((seg["segment_id"], tuple(seg["box_native"]), arr))
        if segs:
            entries.append(
                SceneEntry(
                    scene_id=sid,
                    rgb=rgb,
                    all_cells=np.asarray(all_c, dtype=np.float32).reshape(-1, 5),
                    segments=segs,
                )
            )

    neg_imgs: list[np.ndarray] = []
    for item in manifest.get("negatives", {}).get("neg_train_sign_crops", []):
        if item["scene_id"] in train_set:
            rgb = np.asarray(load_image(ROOT / item["image"], "RGB"))
            x0, y0, x1, y1 = item["crop_box"]
            crop = rgb[y0:y1, x0:x1]
            if crop.shape[0] >= 24 and crop.shape[1] >= 48:
                neg_imgs.append(crop.copy())
    for item in manifest["negatives"].get("neg_train_wikimedia_full", []):
        rgb = np.asarray(load_image(ROOT / item["image"], "RGB"))
        if max(rgb.shape[:2]) > 1024:
            s = 1024.0 / max(rgb.shape[:2])
            rgb = cv2.resize(
                rgb,
                (int(round(rgb.shape[1] * s)), int(round(rgb.shape[0] * s))),
                interpolation=cv2.INTER_AREA,
            )
        neg_imgs.append(rgb)
    for rel_img in manifest.get("negatives", {}).get("neg_train_public_docs", []):
        rgb = np.asarray(load_image(ROOT / rel_img, "RGB"))
        if max(rgb.shape[:2]) > 1024:
            s = 1024.0 / max(rgb.shape[:2])
            rgb = cv2.resize(
                rgb,
                (int(round(rgb.shape[1] * s)), int(round(rgb.shape[0] * s))),
                interpolation=cv2.INTER_AREA,
            )
        neg_imgs.append(rgb)

    return entries, neg_imgs


def fit_crop_to_canvas(
    crop_rgb: np.ndarray,
    *,
    canvas_w: int,
    canvas_h: int,
    target_h: float,
    border_mode: str = "constant",
    pad_value: int = 114,
) -> tuple[np.ndarray, float, int, int, int, int]:
    """Scale a Stage-1 crop so its height hits ~target_h (clamped to fit canvas),
    preserving aspect ratio, and center-place onto (canvas_h, canvas_w).

    Returns (canvas, scale, pad_x, pad_y, resized_w, resized_h).
    """
    h, w = crop_rgb.shape[:2]
    scale = min(target_h / max(1.0, float(h)), canvas_w / max(1.0, float(w)), canvas_h / max(1.0, float(h)))
    scale = float(np.clip(scale, 0.15, 6.0))
    nw = max(4, min(canvas_w, int(round(w * scale))))
    nh = max(4, min(canvas_h, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(crop_rgb, (nw, nh), interpolation=interp)

    pad_l = (canvas_w - nw) // 2
    pad_r = canvas_w - nw - pad_l
    pad_t = (canvas_h - nh) // 2
    pad_b = canvas_h - nh - pad_t

    if border_mode == "replicate":
        canvas = cv2.copyMakeBorder(resized, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    else:
        canvas = cv2.copyMakeBorder(
            resized, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(pad_value, pad_value, pad_value)
        )
    return canvas, scale, pad_l, pad_t, nw, nh


def extract_jittered_pos_crop(
    entry: SceneEntry,
    seg_idx: int,
    rng: np.random.Generator,
    *,
    max_window_cells: int | None = None,
    min_window_cells: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate noisy Stage-1 crop boundaries around a segment and include all GT cells inside.

    When `max_window_cells` is provided and the segment contains more cells (e.g., long tactile
    strips or book lines), slices a random contiguous `min_window_cells..max_window_cells`
    window so the crop matches wild Stage-1 strip aspect ratios.
    """
    _, seg_box, seg_cells = entry.segments[seg_idx]
    bx0, by0, bx1, by1 = seg_box
    if max_window_cells is not None and len(seg_cells) > max_window_cells:
        order = np.argsort(seg_cells[:, 0])
        sorted_c = seg_cells[order]
        hi_k = min(max_window_cells, len(sorted_c))
        lo_k = min(min_window_cells, hi_k)
        k = int(rng.integers(lo_k, hi_k + 1))
        start = int(rng.integers(0, len(sorted_c) - k + 1))
        sub = sorted_c[start : start + k]
        bx0 = float(sub[:, 0].min())
        by0 = float(sub[:, 1].min())
        bx1 = float(sub[:, 2].max())
        by1 = float(sub[:, 3].max())
    im_h, im_w = entry.rgb.shape[:2]
    bw = max(6.0, bx1 - bx0)
    bh = max(6.0, by1 - by0)

    # Independent random padding per side simulating real Stage-1 boxes
    py_t = float(rng.uniform(0.08, 0.45)) * bh
    py_b = float(rng.uniform(0.08, 0.45)) * bh
    px_l = max(float(rng.uniform(0.05, 0.25)) * bw, float(rng.uniform(0.12, 0.45)) * bh)
    px_r = max(float(rng.uniform(0.05, 0.25)) * bw, float(rng.uniform(0.12, 0.45)) * bh)

    cx0 = max(0, int(np.floor(bx0 - px_l)))
    cy0 = max(0, int(np.floor(by0 - py_t)))
    cx1 = min(im_w, int(np.ceil(bx1 + px_r)))
    cy1 = min(im_h, int(np.ceil(by1 + py_b)))

    crop = entry.rgb[cy0:cy1, cx0:cx1].copy()
    ch, cw = crop.shape[:2]

    # Keep every GT cell in the scene whose visible area inside the crop is >= 70%
    kept = []
    for x0, y0, x1, y1, mask in entry.all_cells:
        nx0, ny0, nx1, ny1 = x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0
        orig_a = max(1.0, (x1 - x0) * (y1 - y0))
        cl_x0 = float(np.clip(nx0, 0.0, cw))
        cl_y0 = float(np.clip(ny0, 0.0, ch))
        cl_x1 = float(np.clip(nx1, 0.0, cw))
        cl_y1 = float(np.clip(ny1, 0.0, ch))
        vis_a = max(0.0, cl_x1 - cl_x0) * max(0.0, cl_y1 - cl_y0)
        if vis_a / orig_a >= 0.70 and (cl_x1 - cl_x0) >= 2.0 and (cl_y1 - cl_y0) >= 2.0:
            kept.append([cl_x0, cl_y0, cl_x1, cl_y1, mask])

    cells = np.asarray(kept, dtype=np.float32).reshape(-1, 5)
    return crop, cells


def extract_random_neg_crop(neg_img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Slice a strip-like negative crop from a non-Braille sign header or document."""
    h, w = neg_img.shape[:2]
    if h <= 80 and w <= 400:
        return neg_img.copy()
    ch = int(rng.integers(max(24, min(40, h)), max(25, min(140, h)) + 1))
    aspect = float(rng.uniform(1.5, 6.0))
    cw = min(w, max(48, int(round(ch * aspect))))
    x0 = int(rng.integers(0, max(1, w - cw + 1)))
    y0 = int(rng.integers(0, max(1, h - ch + 1)))
    return neg_img[y0 : y0 + ch, x0 : x0 + cw].copy()


def _warp_boxes_affine(arr: np.ndarray, M: np.ndarray, w: int, h: int) -> np.ndarray:
    if not len(arr):
        return arr
    corners = np.stack(
        [
            np.stack([arr[:, 0], arr[:, 1]], axis=-1),
            np.stack([arr[:, 2], arr[:, 1]], axis=-1),
            np.stack([arr[:, 2], arr[:, 3]], axis=-1),
            np.stack([arr[:, 0], arr[:, 3]], axis=-1),
        ],
        axis=1,
    )
    ones = np.ones((len(arr), 4, 1), dtype=np.float32)
    pts = np.concatenate([corners, ones], axis=-1) @ M.T
    out = arr.copy()
    out[:, 0] = np.clip(pts[:, :, 0].min(axis=1), 0.0, float(w))
    out[:, 1] = np.clip(pts[:, :, 1].min(axis=1), 0.0, float(h))
    out[:, 2] = np.clip(pts[:, :, 0].max(axis=1), 0.0, float(w))
    out[:, 3] = np.clip(pts[:, :, 1].max(axis=1), 0.0, float(h))
    return out


def _warp_boxes_perspective(arr: np.ndarray, H: np.ndarray, w: int, h: int) -> np.ndarray:
    """Project [K, 5] cell boxes exactly through a 3x3 projective homography `H`."""
    if not len(arr):
        return arr
    corners = np.stack(
        [
            np.stack([arr[:, 0], arr[:, 1]], axis=-1),
            np.stack([arr[:, 2], arr[:, 1]], axis=-1),
            np.stack([arr[:, 2], arr[:, 3]], axis=-1),
            np.stack([arr[:, 0], arr[:, 3]], axis=-1),
        ],
        axis=1,
    )  # [K, 4, 2]
    ones = np.ones((len(arr), 4, 1), dtype=np.float64)
    hom = np.concatenate([corners.astype(np.float64), ones], axis=-1) @ H.T  # [K, 4, 3]
    denom = np.where(np.abs(hom[:, :, 2:3]) < 1e-6, 1e-6, hom[:, :, 2:3])
    pts = hom[:, :, :2] / denom
    out = arr.copy()
    out[:, 0] = np.clip(pts[:, :, 0].min(axis=1), 0.0, float(w))
    out[:, 1] = np.clip(pts[:, :, 1].min(axis=1), 0.0, float(h))
    out[:, 2] = np.clip(pts[:, :, 0].max(axis=1), 0.0, float(w))
    out[:, 3] = np.clip(pts[:, :, 1].max(axis=1), 0.0, float(h))
    return out


def augment_stage2_crop(
    crop_rgb: np.ndarray,
    cells: np.ndarray,
    *,
    canvas_w: int,
    canvas_h: int,
    target_h: float,
    border_mode: str,
    rng: np.random.Generator,
    max_rot_deg: float = 10.0,
    shear_max: float = 0.0,
    scale_range: tuple[float, float] = (0.72, 1.35),
    invert_prob: float = 0.12,
    persp_prob: float = 0.0,
    glare_prob: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply exact Braille-safe geometric + photometric augmentations and place on canvas.

    `cells`: [K, 5] float32 (x0, y0, x1, y1, mask in 1..63).
    """
    img = crop_rgb.copy()
    arr = cells.copy().astype(np.float32).reshape(-1, 5)
    h, w = img.shape[:2]

    # 1. Exact Horizontal Flip (1<->4, 2<->5, 3<->6)
    if rng.random() < 0.5:
        img = img[:, ::-1].copy()
        if len(arr):
            nx0 = w - arr[:, 2]
            nx1 = w - arr[:, 0]
            arr[:, 0] = nx0
            arr[:, 2] = nx1
            arr[:, 4] = [float(horizontal_flip(int(m))) for m in arr[:, 4]]

    # 2. Exact Vertical Flip (1<->3, 4<->6) — valid for single-sided natural scenes!
    if rng.random() < 0.5:
        img = img[::-1, :].copy()
        if len(arr):
            ny0 = h - arr[:, 3]
            ny1 = h - arr[:, 1]
            arr[:, 1] = ny0
            arr[:, 3] = ny1
            arr[:, 4] = [float(vertical_flip(int(m))) for m in arr[:, 4]]

    # 3. Rotation (±max_rot_deg) + optional mild affine shear (±shear_max) for oblique-sign resilience
    rot_prob = 0.60 if max_rot_deg > 12.0 else 0.50
    if rng.random() < rot_prob:
        angle = float(rng.uniform(-max_rot_deg, max_rot_deg))
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
        if shear_max > 0.0 and rng.random() < 0.55:
            shx = float(rng.uniform(-shear_max, shear_max))
            shy = float(rng.uniform(-shear_max * 0.6, shear_max * 0.6))
            S = np.array([[1.0, shx, -shx * h * 0.5], [shy, 1.0, -shy * w * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
            M3 = np.vstack([M, [0.0, 0.0, 1.0]])
            M = (S @ M3)[:2]
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        arr = _warp_boxes_affine(arr, M, w, h)
    elif shear_max > 0.0 and rng.random() < 0.35:
        shx = float(rng.uniform(-shear_max, shear_max))
        shy = float(rng.uniform(-shear_max * 0.6, shear_max * 0.6))
        M = np.array([[1.0, shx, -shx * h * 0.5], [shy, 1.0, -shy * w * 0.5]], dtype=np.float64)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        arr = _warp_boxes_affine(arr, M, w, h)

    # 3b. Phase 5: True 3D projective homography (camera yaw/pitch foreshortening on oblique doorplates)
    if persp_prob > 0.0 and min(w, h) >= 16 and rng.random() < persp_prob:
        src_pts = np.array([[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]], dtype=np.float32)
        # Asymmetric vertical pinch (simulates viewing a horizontal strip at 15-30 deg yaw!) + mild keystone
        jx = 0.06 * w
        jy = 0.14 * h
        dst_pts = src_pts + np.array(
            [
                [rng.uniform(-jx, jx), rng.uniform(-jy, jy)],
                [rng.uniform(-jx, jx), rng.uniform(-jy, jy)],
                [rng.uniform(-jx, jx), rng.uniform(-jy, jy)],
                [rng.uniform(-jx, jx), rng.uniform(-jy, jy)],
            ],
            dtype=np.float32,
        )
        H = cv2.getPerspectiveTransform(src_pts, dst_pts)
        img = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        arr = _warp_boxes_perspective(arr, H, w, h)

    # 4. Scale jitter around target_h + slight aspect jitter (simulates oblique perspective)
    scale_jitter = float(rng.uniform(scale_range[0], scale_range[1]))
    aspect_x = float(rng.uniform(0.88, 1.14))
    if abs(aspect_x - 1.0) > 0.02:
        nw0 = max(4, int(round(w * aspect_x)))
        img = cv2.resize(img, (nw0, h), interpolation=cv2.INTER_LINEAR)
        if len(arr):
            arr[:, [0, 2]] *= nw0 / max(1.0, float(w))

    pad_val = int(rng.integers(30, 225)) if (border_mode == "constant" and rng.random() < 0.4) else 114
    canvas, scale, pad_x, pad_y, _, _ = fit_crop_to_canvas(
        img,
        canvas_w=canvas_w,
        canvas_h=canvas_h,
        target_h=target_h * scale_jitter,
        border_mode=border_mode,
        pad_value=pad_val,
    )
    if len(arr):
        arr[:, [0, 2]] = np.clip(arr[:, [0, 2]] * scale + pad_x, 0.0, float(canvas_w))
        arr[:, [1, 3]] = np.clip(arr[:, [1, 3]] * scale + pad_y, 0.0, float(canvas_h))
        keep = ((arr[:, 2] - arr[:, 0]) >= 4.0) & ((arr[:, 3] - arr[:, 1]) >= 4.0)
        arr = arr[keep]

    # 5. Photometric, contrast/polarity, blur, and JPEG jitter
    img_f = canvas.astype(np.float32)
    if rng.random() < invert_prob:
        img_f = 255.0 - img_f
    contrast = float(rng.uniform(0.70, 1.35))
    bright = float(rng.uniform(-28.0, 28.0))
    gains = rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
    img_f = np.clip(((img_f - 127.5) * contrast + 127.5 + bright) * gains, 0.0, 255.0)
    if rng.random() < 0.30:
        gamma = float(rng.uniform(0.75, 1.35))
        img_f = 255.0 * np.power(np.clip(img_f / 255.0, 0.0, 1.0), gamma)
    if glare_prob > 0.0:
        ch_c, cw_c = img_f.shape[:2]
        # Linear illumination gradient ramp (directional overhead grazing light on metal/curved handrails)
        if rng.random() < glare_prob:
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            yy, xx = np.mgrid[0:ch_c, 0:cw_c].astype(np.float32)
            nx = (xx / max(1.0, float(cw_c)) - 0.5) * float(np.cos(ang))
            ny = (yy / max(1.0, float(ch_c)) - 0.5) * float(np.sin(ang))
            ramp = (nx + ny) * float(rng.uniform(30.0, 75.0))
            img_f = np.clip(img_f + ramp[:, :, None], 0.0, 255.0)
        # Soft specular glare streak (fluorescent reflections on brushed stainless steel)
        if rng.random() < glare_prob:
            yy, xx = np.mgrid[0:ch_c, 0:cw_c].astype(np.float32)
            gx = float(rng.uniform(0.05 * cw_c, 0.95 * cw_c))
            gy = float(rng.uniform(0.10 * ch_c, 0.90 * ch_c))
            ang = float(rng.uniform(0.0, np.pi))
            dx = (xx - gx) * float(np.cos(ang)) + (yy - gy) * float(np.sin(ang))
            dy = -(xx - gx) * float(np.sin(ang)) + (yy - gy) * float(np.cos(ang))
            sx = float(rng.uniform(0.10 * cw_c, 0.38 * cw_c))
            sy = float(rng.uniform(0.06 * ch_c, 0.28 * ch_c))
            glare = np.exp(-0.5 * ((dx / max(1.0, sx)) ** 2 + (dy / max(1.0, sy)) ** 2)) * float(rng.uniform(25.0, 75.0))
            img_f = np.clip(img_f + glare[:, :, None], 0.0, 255.0)
        # Occasional dark-anodized / low-contrast recessed metal lighting
        if rng.random() < 0.15:
            dg = float(rng.uniform(1.35, 1.90))
            img_f = 255.0 * np.power(np.clip(img_f / 255.0, 0.0, 1.0), dg)
            lc = float(rng.uniform(0.62, 0.88))
            img_f = np.clip((img_f - img_f.mean()) * lc + img_f.mean(), 0.0, 255.0)
    canvas = img_f.astype(np.uint8)
    if rng.random() < 0.15:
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

    return canvas, arr


def mask_to_bitvec(mask: int) -> list[float]:
    return [float((mask >> i) & 1) for i in range(6)]


def nscr_id_from_mask_zero_indexed(mask: int) -> int:
    """Return 0..62 class index for 63-class Braille detector."""
    return int(mask_to_class_id(mask)) - 1

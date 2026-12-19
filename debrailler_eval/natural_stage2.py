"""Read individual sign crops or fuse predictions across flips and overlapping tiles."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import nms

from debrailler_data.reader_settings import NATURAL_SCENE
from debrailler_eval.natural_decode import PredCell
from debrailler_train.natural_stage2_data import fit_crop_to_canvas

_NS_S2 = NATURAL_SCENE.stage2
ARM_GEOMETRY = {
    "factorized": {"canvas_w": 640, "canvas_h": 256, "target_h": 112.0, "border_mode": "constant"},
    "hybrid": {"canvas_w": 512, "canvas_h": 160, "target_h": 60.0, "border_mode": "replicate"},
}


def _compute_wide_tiles(
    orig_w: int,
    orig_h: int,
    *,
    tile_aspect_thr: float = _NS_S2.factorized_tile_aspect_thr,
    tile_window_aspect: float = _NS_S2.factorized_tile_window_aspect,
    tile_overlap: float = _NS_S2.tile_overlap,
) -> list[tuple[int, int]]:
    """Compute overlapping horizontal tile ranges [wx0, wx1] for ultra-wide strips."""
    if orig_h <= 0 or (orig_w / float(orig_h)) <= tile_aspect_thr:
        return [(0, orig_w)]
    win_w = int(round(tile_window_aspect * orig_h))
    win_w = max(min(orig_w, 120), min(orig_w, win_w))
    if win_w >= orig_w:
        return [(0, orig_w)]
    stride = max(1, int(round(win_w * (1.0 - tile_overlap))))
    tiles: list[tuple[int, int]] = []
    x0 = 0
    while x0 + win_w < orig_w:
        tiles.append((x0, x0 + win_w))
        x0 += stride
    last = (max(0, orig_w - win_w), orig_w)
    if not tiles or tiles[-1] != last:
        tiles.append(last)
    return tiles


def _invert_view_bit_probs(
    bprobs: tuple[float, float, float, float, float, float],
    view: str,
) -> tuple[float, float, float, float, float, float]:
    """Apply exact inverse Braille dot permutation for symmetry TTA views."""
    p0, p1, p2, p3, p4, p5 = bprobs
    if view == "orig":
        return (p0, p1, p2, p3, p4, p5)
    if view == "hflip":
        # H-flip swaps columns: 1<->4, 2<->5, 3<->6
        return (p3, p4, p5, p0, p1, p2)
    if view == "vflip":
        # V-flip swaps top/bottom within each column: 1<->3, 4<->6
        return (p2, p1, p0, p5, p4, p3)
    if view == "hv180":
        # 180-deg rotation: both H-flip and V-flip (1<->6, 2<->5, 3<->4)
        return (p5, p4, p3, p2, p1, p0)
    raise ValueError(f"Unknown symmetry view: {view!r}")


def _fuse_view_cells(
    views_cells: list[list[PredCell]],
    *,
    conf_thr: float = _NS_S2.ensemble_fact_solo_thr,
    dist_factor: float = _NS_S2.cell_match_dist_factor,
    iou_thr: float = _NS_S2.cell_match_iou_thr,
) -> list[PredCell]:
    """Cluster detections across symmetry views and average 6-bit probabilities.

    Missing views contribute 0.0 to the averaged objectness score (`sum(score) / V`),
    so a cell detected in one view receives less weight.
    """
    n_views = max(1, len(views_cells))
    tagged: list[tuple[int, PredCell]] = []
    for vi, clist in enumerate(views_cells):
        for c in clist:
            tagged.append((vi, c))
    if not tagged:
        return []

    tagged.sort(key=lambda t: t[1].score, reverse=True)
    clusters: list[tuple[set[int], list[PredCell]]] = []

    for vi, cand in tagged:
        best_ci = -1
        best_metric = -1.0
        for ci, (used_views, members) in enumerate(clusters):
            if vi in used_views:
                continue
            ref = members[0]
            w_ref = 0.5 * (cand.width + ref.width)
            h_ref = 0.5 * (cand.height + ref.height)
            dx = abs(cand.cx - ref.cx)
            dy = abs(cand.cy - ref.cy)
            ix0, iy0 = max(cand.x0, ref.x0), max(cand.y0, ref.y0)
            ix1, iy1 = min(cand.x1, ref.x1), min(cand.y1, ref.y1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            union = cand.width * cand.height + ref.width * ref.height - inter
            iou = inter / union if union > 0 else 0.0
            if iou >= iou_thr or (dx <= dist_factor * w_ref and dy <= dist_factor * h_ref):
                metric = iou + 1.0 / (1.0 + dx / max(1.0, w_ref) + dy / max(1.0, h_ref))
                if metric > best_metric:
                    best_metric = metric
                    best_ci = ci
        if best_ci >= 0:
            clusters[best_ci][0].add(vi)
            clusters[best_ci][1].append(cand)
        else:
            clusters.append(({vi}, [cand]))

    fused: list[PredCell] = []
    for _, members in clusters:
        w_sum = sum(m.score for m in members)
        if w_sum <= 1e-6:
            continue
        score_avg = w_sum / float(n_views)
        if score_avg < conf_thr:
            continue
        x0 = sum(m.score * m.x0 for m in members) / w_sum
        y0 = sum(m.score * m.y0 for m in members) / w_sum
        x1 = sum(m.score * m.x1 for m in members) / w_sum
        y1 = sum(m.score * m.y1 for m in members) / w_sum
        bp = tuple(sum(m.score * m.bit_probs[b] for m in members) / w_sum for b in range(6))
        mask = sum((1 << b) for b in range(6) if bp[b] >= 0.5)
        if mask == 0:
            mask = 1 << int(np.argmax(bp))
        bdist = max(m.border_dist for m in members)
        fused.append(PredCell(x0, y0, x1, y1, mask, float(score_avg), bp, bdist))
    return fused


def _fuse_tile_cells(
    tile_cells: list[PredCell],
    *,
    dist_factor: float = _NS_S2.cell_match_dist_factor,
    iou_thr: float = _NS_S2.cell_match_iou_thr,
    border_margin_px: float = _NS_S2.border_margin_px,
) -> list[PredCell]:
    """Stitch cells across overlapping horizontal wide-strip tiles, preferring interior observations."""
    if not tile_cells:
        return []
    # Prefer interior observations (far from artificial tile cut edge) then confidence
    ordered = sorted(tile_cells, key=lambda c: (min(c.border_dist, border_margin_px), c.score), reverse=True)
    clusters: list[list[PredCell]] = []
    for cand in ordered:
        matched = False
        for cl in clusters:
            ref = cl[0]
            w_ref = 0.5 * (cand.width + ref.width)
            h_ref = 0.5 * (cand.height + ref.height)
            ix0, iy0 = max(cand.x0, ref.x0), max(cand.y0, ref.y0)
            ix1, iy1 = min(cand.x1, ref.x1), min(cand.y1, ref.y1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            union = cand.width * cand.height + ref.width * ref.height - inter
            iou = inter / union if union > 0 else 0.0
            if iou >= iou_thr or (
                abs(cand.cx - ref.cx) <= dist_factor * w_ref and abs(cand.cy - ref.cy) <= dist_factor * h_ref
            ):
                cl.append(cand)
                matched = True
                break
        if not matched:
            clusters.append([cand])

    out: list[PredCell] = []
    for cl in clusters:
        # Weight observations by interior margin (capped) * confidence so clipped tile-edge ghosts don't pollute clean interior reads
        weights = [max(0.05, min(c.border_dist, border_margin_px) / border_margin_px) * c.score for c in cl]
        w_sum = sum(weights)
        if w_sum <= 1e-6:
            out.append(cl[0])
            continue
        x0 = sum(w * c.x0 for w, c in zip(weights, cl)) / w_sum
        y0 = sum(w * c.y0 for w, c in zip(weights, cl)) / w_sum
        x1 = sum(w * c.x1 for w, c in zip(weights, cl)) / w_sum
        y1 = sum(w * c.y1 for w, c in zip(weights, cl)) / w_sum
        bp = tuple(sum(w * c.bit_probs[b] for w, c in zip(weights, cl)) / w_sum for b in range(6))
        mask = sum((1 << b) for b in range(6) if bp[b] >= 0.5)
        if mask == 0:
            mask = 1 << int(np.argmax(bp))
        best_score = max(c.score for c in cl)
        best_bdist = max(c.border_dist for c in cl)
        out.append(PredCell(x0, y0, x1, y1, mask, float(best_score), bp, best_bdist))
    return out


@torch.inference_mode()
def _predict_single_window_tta(
    model: torch.nn.Module,
    arm: str,
    crop_rgb: np.ndarray,
    *,
    conf_thr: float = 0.45,
    iou_thr: float = 0.45,
    tta_views: tuple[str, ...] = ("orig",),
    view_conf_margin: float = 0.15,
) -> list[PredCell]:
    """Run one crop window through `tta_views` in one batch and fuse cell probabilities."""
    geom = ARM_GEOMETRY[arm]
    cw, ch, th, bmode = geom["canvas_w"], geom["canvas_h"], geom["target_h"], geom["border_mode"]
    orig_h, orig_w = crop_rgb.shape[:2]
    device = next(model.parameters()).device

    canvases: list[np.ndarray] = []
    metas: list[tuple[str, float, int, int, int, int]] = []
    for view in tta_views:
        if view == "orig":
            src = crop_rgb
        elif view == "hflip":
            src = crop_rgb[:, ::-1].copy()
        elif view == "vflip":
            src = crop_rgb[::-1, :].copy()
        elif view == "hv180":
            src = crop_rgb[::-1, ::-1].copy()
        else:
            raise ValueError(f"Unknown TTA view: {view!r}")
        canvas, scale, pad_x, pad_y, rw, rh = fit_crop_to_canvas(
            src, canvas_w=cw, canvas_h=ch, target_h=th, border_mode=bmode
        )
        canvases.append(canvas)
        metas.append((view, scale, pad_x, pad_y, rw, rh))

    inp = torch.from_numpy(np.stack(canvases)).permute(0, 3, 1, 2).to(device).float() / 255.0
    v_thr = conf_thr if tta_views == ("orig",) else max(_NS_S2.tta_min_view_conf, conf_thr - view_conf_margin)
    views_cells: list[list[PredCell]] = []

    if arm == "factorized":
        out = model(inp)
        raw_b = out[0] if isinstance(out, (tuple, list)) else out  # [V, 4+nc, A]
        for vi, (view, scale, pad_x, pad_y, rw, rh) in enumerate(metas):
            raw = raw_b[vi]
            v_cells: list[PredCell] = []
            obj = raw[4]
            keep = obj >= v_thr
            if keep.any():
                cx, cy, bw, bh = raw[0, keep], raw[1, keep], raw[2, keep], raw[3, keep]
                sc = obj[keep]
                bits_p = raw[5:11, keep].T
                boxes = torch.stack((cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh), dim=1)
                idx = nms(boxes, sc, iou_thr)
                for (bx0, by0, bx1, by1), s, bp in zip(
                    boxes[idx].cpu().numpy(), sc[idx].cpu().numpy(), bits_p[idx].cpu().numpy()
                ):
                    nx0 = (bx0 - pad_x) / scale
                    ny0 = (by0 - pad_y) / scale
                    nx1 = (bx1 - pad_x) / scale
                    ny1 = (by1 - pad_y) / scale
                    cx_v, cy_v = 0.5 * (nx0 + nx1), 0.5 * (ny0 + ny1)
                    if not (-4.0 <= cx_v <= orig_w + 4.0 and -4.0 <= cy_v <= orig_h + 4.0):
                        continue
                    if view in ("hflip", "hv180"):
                        nx0, nx1 = orig_w - nx1, orig_w - nx0
                    if view in ("vflip", "hv180"):
                        ny0, ny1 = orig_h - ny1, orig_h - ny0
                    nx0 = float(np.clip(nx0, 0.0, orig_w))
                    ny0 = float(np.clip(ny0, 0.0, orig_h))
                    nx1 = float(np.clip(nx1, 0.0, orig_w))
                    ny1 = float(np.clip(ny1, 0.0, orig_h))
                    inv_bp = _invert_view_bit_probs(tuple(float(x) for x in bp), view)
                    mask = sum((1 << b) for b in range(6) if inv_bp[b] >= 0.5)
                    if mask == 0:
                        mask = 1 << int(np.argmax(inv_bp))
                    bdist = max(0.0, min(nx0, ny0, orig_w - nx1, orig_h - ny1))
                    v_cells.append(PredCell(nx0, ny0, nx1, ny1, mask, float(s), inv_bp, bdist))
            views_cells.append(v_cells)
    else:
        probs_b = model(inp).float().sigmoid()  # [V, 9, mh, mw]
        for vi, (view, scale, pad_x, pad_y, rw, rh) in enumerate(metas):
            probs = probs_b[vi]
            center = probs[2]
            bits_map = probs[3:9]
            pooled = F.max_pool2d(center[None, None], kernel_size=3, stride=1, padding=1)[0, 0]
            peaks = (center == pooled) & (center >= v_thr)
            ys, xs = torch.where(peaks)
            mh, mw = center.shape
            v_cells = []
            for py_i, px_i in zip(ys.cpu().tolist(), xs.cpu().tolist()):
                s = float(center[py_i, px_i].item())
                cx_c, cy_c = (px_i + 0.5) * 4.0, (py_i + 0.5) * 4.0
                if not (pad_x - 6 <= cx_c <= pad_x + rw + 6 and pad_y - 6 <= cy_c <= pad_y + rh + 6):
                    continue
                y_lo, y_hi = max(0, py_i - 1), min(mh, py_i + 2)
                x_lo, x_hi = max(0, px_i - 1), min(mw, px_i + 2)
                w_patch = center[y_lo:y_hi, x_lo:x_hi].clamp(min=1e-4)
                bp = (
                    (bits_map[:, y_lo:y_hi, x_lo:x_hi] * (w_patch / w_patch.sum())[None])
                    .sum(dim=(1, 2))
                    .cpu()
                    .numpy()
                )
                nx0 = (cx_c - 12.0 - pad_x) / scale
                ny0 = (cy_c - 18.0 - pad_y) / scale
                nx1 = (cx_c + 12.0 - pad_x) / scale
                ny1 = (cy_c + 18.0 - pad_y) / scale
                if view in ("hflip", "hv180"):
                    nx0, nx1 = orig_w - nx1, orig_w - nx0
                if view in ("vflip", "hv180"):
                    ny0, ny1 = orig_h - ny1, orig_h - ny0
                nx0, ny0 = float(np.clip(nx0, 0.0, orig_w)), float(np.clip(ny0, 0.0, orig_h))
                nx1, ny1 = float(np.clip(nx1, 0.0, orig_w)), float(np.clip(ny1, 0.0, orig_h))
                inv_bp = _invert_view_bit_probs(tuple(float(x) for x in bp), view)
                mask = sum((1 << b) for b in range(6) if inv_bp[b] >= 0.5)
                if mask == 0:
                    mask = 1 << int(np.argmax(inv_bp))
                bdist = max(0.0, min(nx0, ny0, orig_w - nx1, orig_h - ny1))
                v_cells.append(PredCell(nx0, ny0, nx1, ny1, mask, s, inv_bp, bdist))
            views_cells.append(v_cells)

    if tta_views == ("orig",):
        return views_cells[0]
    return _fuse_view_cells(views_cells, conf_thr=conf_thr)


@torch.inference_mode()
def predict_crop_cells_enhanced(
    model: torch.nn.Module,
    arm: str,
    crop_rgb: np.ndarray,
    *,
    conf_thr: float = 0.45,
    iou_thr: float = 0.45,
    tta_views: tuple[str, ...] = ("orig",),
    view_conf_margin: float = 0.15,
    tile_wide: bool = False,
    tile_aspect_thr: float = 5.8,
    tile_window_aspect: float = 4.6,
    tile_overlap: float = 0.35,
) -> list[PredCell]:
    """Read a crop in native coordinates, optionally with tiling and symmetry views."""
    orig_h, orig_w = crop_rgb.shape[:2]
    if not tile_wide:
        return _predict_single_window_tta(
            model,
            arm,
            crop_rgb,
            conf_thr=conf_thr,
            iou_thr=iou_thr,
            tta_views=tta_views,
            view_conf_margin=view_conf_margin,
        )

    tiles = _compute_wide_tiles(
        orig_w,
        orig_h,
        tile_aspect_thr=tile_aspect_thr,
        tile_window_aspect=tile_window_aspect,
        tile_overlap=tile_overlap,
    )
    if len(tiles) == 1:
        return _predict_single_window_tta(
            model,
            arm,
            crop_rgb,
            conf_thr=conf_thr,
            iou_thr=iou_thr,
            tta_views=tta_views,
            view_conf_margin=view_conf_margin,
        )

    all_tile_cells: list[PredCell] = []
    for wx0, wx1 in tiles:
        sub_rgb = crop_rgb[:, wx0:wx1]
        pcs = _predict_single_window_tta(
            model,
            arm,
            sub_rgb,
            conf_thr=conf_thr,
            iou_thr=iou_thr,
            tta_views=tta_views,
            view_conf_margin=view_conf_margin,
        )
        for c in pcs:
            # Compute interior distance from artificial tile cut edge(s)
            left_cut = (c.cx) if wx0 > 0 else 1e6
            right_cut = ((wx1 - wx0) - c.cx) if wx1 < orig_w else 1e6
            cut_dist = min(left_cut, right_cut)
            # Drop heavily truncated ghosts right on an internal cut edge (adjacent overlapping tile sees them cleanly!)
            if cut_dist < 0.30 * c.width:
                continue
            nx0, nx1 = c.x0 + wx0, c.x1 + wx0
            outer_bdist = max(0.0, min(nx0, c.y0, orig_w - nx1, orig_h - c.y1))
            eff_bdist = min(cut_dist, outer_bdist) if cut_dist < 1e5 else outer_bdist
            all_tile_cells.append(PredCell(nx0, c.y0, nx1, c.y1, c.mask, c.score, c.bit_probs, eff_bdist))
    return _fuse_tile_cells(all_tile_cells)

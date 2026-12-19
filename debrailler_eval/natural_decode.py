"""Shared natural-scene Stage-2 cell decoding, cross-crop deduplication, and evaluation."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np

from debrailler_data import braille
from debrailler_data.braille_cells import CellBox, cells_to_lines, mask_to_class_id
from debrailler_data.reader_settings import NATURAL_SCENE
from debrailler_eval.metrics import edit_distance

_NS_S1 = NATURAL_SCENE.stage1
_NS_S2 = NATURAL_SCENE.stage2
_NS_DEC = NATURAL_SCENE.decode


@dataclass(frozen=True)
class PredCell:
    x0: float
    y0: float
    x1: float
    y1: float
    mask: int
    score: float
    bit_probs: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    border_dist: float = 1e6  # distance from crop border (used for overlap tie-breaking)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)

    @property
    def width(self) -> float:
        return max(1.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)

    @property
    def char(self) -> str:
        return braille.to_char(self.mask)

    def to_cellbox(self) -> CellBox:
        return CellBox(
            x0=self.x0,
            y0=self.y0,
            x1=self.x1,
            y1=self.y1,
            class_id=mask_to_class_id(self.mask) if 1 <= self.mask <= 63 else "0",
            mask=self.mask,
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["char"] = self.char
        return d


def normalize_braille(text: str) -> str:
    text = text.replace("\u2800", " ")
    lines = [re.sub(r" +", " ", ln.strip()) for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines)


def dedupe_cells(
    cells: Iterable[PredCell],
    *,
    dist_factor: float = _NS_S2.cell_match_dist_factor,
    iou_thr: float = _NS_S2.cell_match_iou_thr,
    border_margin_px: float = _NS_S2.border_margin_px,
) -> list[PredCell]:
    """Deduplicate cells detected in overlapping padded Stage-1 crops.

    Prefers higher-confidence detections, breaking ties by distance from crop edge.
    """
    ordered = sorted(cells, key=lambda c: (c.score, min(c.border_dist, border_margin_px)), reverse=True)
    kept: list[PredCell] = []
    for cand in ordered:
        duplicate = False
        for k in kept:
            w_ref = 0.5 * (cand.width + k.width)
            h_ref = 0.5 * (cand.height + k.height)
            dx = abs(cand.cx - k.cx)
            dy = abs(cand.cy - k.cy)
            if dx <= dist_factor * w_ref and dy <= dist_factor * h_ref:
                duplicate = True
                break
            ix0 = max(cand.x0, k.x0)
            iy0 = max(cand.y0, k.y0)
            ix1 = min(cand.x1, k.x1)
            iy1 = min(cand.y1, k.y1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            union = cand.width * cand.height + k.width * k.height - inter
            if union > 0 and (inter / union) >= iou_thr:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


def filter_singletons(cells: list[PredCell], singleton_thr: float = 0.55) -> list[PredCell]:
    """Require slightly higher confidence for isolated 1-cell predictions."""
    if len(cells) == 1 and cells[0].score < singleton_thr:
        return []
    return cells


def _predict_local_line_y(line: list[PredCell], x: float, max_slope: float = 0.45) -> float:
    """Predict expected y-center at horizontal position `x` using the rightmost cells of `line`."""
    if len(line) == 1:
        return line[0].cy
    tail = line[-min(len(line), 5) :]
    xs = np.asarray([c.cx for c in tail], dtype=np.float64)
    ys = np.asarray([c.cy for c in tail], dtype=np.float64)
    dx = xs - xs.mean()
    denom = float(np.dot(dx, dx))
    if denom < 1e-6:
        return float(ys.mean())
    slope = float(np.clip(np.dot(dx, ys - ys.mean()) / denom, -max_slope, max_slope))
    return float(ys.mean() + slope * (x - xs.mean()))


def group_cells_slanted_lines(
    cells: list[PredCell],
    *,
    y_tol_factor: float = 0.55,
    max_slope: float = 0.45,
) -> list[list[PredCell]]:
    """Group cells into reading lines allowing smooth tilt up to ~24 deg (`|slope| <= max_slope`).

    Unlike flat horizontal y-bands, tracking each line's local slope prevents tilted signs
    (10-20 deg camera roll) from splitting a single physical line into multiple fragments.
    """
    if not cells:
        return []
    hs = [c.height for c in cells if c.height > 0]
    h_med = float(np.median(hs)) if hs else 1.0
    ordered = sorted(cells, key=lambda c: (c.cx, c.cy))

    lines: list[list[PredCell]] = []
    for c in ordered:
        best_i = -1
        best_dy = 1e9
        for i, ln in enumerate(lines):
            # Only attach to lines whose rightmost cell is not wildly far behind vertically/horizontally
            y_pred = _predict_local_line_y(ln, c.cx, max_slope=max_slope)
            dy = abs(c.cy - y_pred)
            if dy <= y_tol_factor * h_med and dy < best_dy:
                best_dy = dy
                best_i = i
        if best_i >= 0:
            lines[best_i].append(c)
        else:
            lines.append([c])

    for ln in lines:
        ln.sort(key=lambda c: c.cx)
    lines.sort(key=lambda ln: float(np.median([c.cy for c in ln])))
    return lines


def _line_angle_theil_sen(line: list[PredCell], max_slope: float = 0.45) -> float:
    """Robust line tilt angle in radians via median pairwise slope."""
    if len(line) < 2:
        return 0.0
    slopes: list[float] = []
    for i in range(len(line)):
        for j in range(i + 1, len(line)):
            dx = line[j].cx - line[i].cx
            if abs(dx) >= 0.5 * max(line[i].width, line[j].width, 4.0):
                slopes.append((line[j].cy - line[i].cy) / dx)
    if not slopes:
        return 0.0
    m = float(np.clip(np.median(slopes), -max_slope, max_slope))
    return float(np.arctan(m))


def _estimate_line_pitch(us: list[float], w_ref: float) -> float | None:
    """Estimate horizontal 1-cell pitch along line axis `u` from consecutive cell spacings."""
    if len(us) < 2:
        return None
    dxs = [us[i + 1] - us[i] for i in range(len(us) - 1)]
    # Standard Braille pitch is ~1.25x..1.85x two-column cell width
    step_dxs = [d for d in dxs if 0.95 * w_ref <= d <= 2.25 * w_ref]
    if not step_dxs:
        return None
    return float(np.median(step_dxs))


def lattice_refine_cells(
    cells: list[PredCell],
    *,
    col_shift_thr: float = 0.18,
    max_conf_to_flip: float = 0.85,
) -> list[PredCell]:
    """Lever 1B: Line-level 2D pitch-lattice snapping for single-column L<->R shifts.

    Physics: Because Stage 2 predicts full 2-column-width boxes even for 1-column cells,
    a left-column letter (`l`, `k`, `a`, dots in {1,2,3}) misread as a right-column pattern
    (`⠸`, `⠨`, `⠈`, dots in {4,5,6}) shifts its predicted box center LEFTWARD by ~0.35*pitch
    relative to the flanking 2-column anchors (and vice versa for R->L shifts).

    Uses local flanking 2-column anchors (invariant to page curvature and perspective pitch
    drift!) to snap strongly off-lattice 1-column cells back to their true column while
    leaving aligned punctuation/indicators untouched.
    """
    if len(cells) < 3:
        return list(cells)

    lines = group_cells_slanted_lines(cells)
    out: list[PredCell] = []

    for ln in lines:
        if len(ln) < 3:
            out.extend(ln)
            continue

        anchors_idx = [
            i for i, c in enumerate(ln) if (c.mask & 0b000111) and (c.mask & 0b111000) and c.score >= 0.50
        ]
        if len(anchors_idx) < 2:
            out.extend(ln)
            continue

        theta = _line_angle_theil_sen(ln)
        ct, st = float(np.cos(theta)), float(np.sin(theta))
        us = [c.cx * ct + c.cy * st for c in ln]
        w_ref = float(np.median([ln[i].width for i in anchors_idx]))
        pitch = _estimate_line_pitch(us, w_ref)
        if pitch is None or pitch <= 4.0:
            out.extend(ln)
            continue

        # Also check global circular phase residuals on 2-col anchors as a line-regularity check
        for idx, c in enumerate(ln):
            is_left_only = bool(c.mask & 0b000111) and not bool(c.mask & 0b111000)
            is_right_only = bool(c.mask & 0b111000) and not bool(c.mask & 0b000111)
            if not (is_left_only or is_right_only) or c.score > max_conf_to_flip:
                out.append(c)
                continue

            # Compute local pitch residual relative to nearby 2-column anchors (within <= 4.5 pitch)
            local_res: list[float] = []
            u_c = us[idx]
            for ai in anchors_idx:
                du = u_c - us[ai]
                if abs(du) <= 4.5 * pitch:
                    # Signed wrapped residual in [-0.5, +0.5] pitch units
                    r = ((du / pitch) + 0.5) % 1.0 - 0.5
                    local_res.append(r)

            if not local_res:
                out.append(c)
                continue

            # Require consistent sign across nearby anchors when >= 2 flanking anchors exist
            r_med = float(np.median(local_res))
            if len(local_res) >= 2 and abs(np.max(local_res) - np.min(local_res)) > 0.25:
                out.append(c)
                continue

            bp = c.bit_probs
            if is_right_only and r_med <= -col_shift_thr:
                # Box shifted LEFTWARD -> physical dots are actually in the LEFT column (1,2,3)!
                new_mask = c.mask >> 3
                new_bp = (bp[3], bp[4], bp[5], bp[0], bp[1], bp[2])
                shift_u = -r_med * pitch
                dx, dy = shift_u * ct, shift_u * st
                out.append(
                    PredCell(
                        x0=c.x0 + dx,
                        y0=c.y0 + dy,
                        x1=c.x1 + dx,
                        y1=c.y1 + dy,
                        mask=new_mask,
                        score=c.score,
                        bit_probs=new_bp,
                        border_dist=c.border_dist,
                    )
                )
            elif is_left_only and r_med >= col_shift_thr:
                # Box shifted RIGHTWARD -> physical dots are actually in the RIGHT column (4,5,6)!
                new_mask = c.mask << 3
                new_bp = (bp[3], bp[4], bp[5], bp[0], bp[1], bp[2])
                shift_u = -r_med * pitch
                dx, dy = shift_u * ct, shift_u * st
                out.append(
                    PredCell(
                        x0=c.x0 + dx,
                        y0=c.y0 + dy,
                        x1=c.x1 + dx,
                        y1=c.y1 + dy,
                        mask=new_mask,
                        score=c.score,
                        bit_probs=new_bp,
                        border_dist=c.border_dist,
                    )
                )
            else:
                out.append(c)

    return out


def _slanted_lines_to_text(
    cells: list[PredCell],
    *,
    space_gap_factor: float = 0.85,
    lattice_spacing: bool = False,
) -> list[str]:
    """Decode cells into text lines using slanted-line grouping and optional pitch-quantized spacing."""
    if not cells:
        return []
    hs = [c.height for c in cells if c.height > 0]
    h_med = float(np.median(hs)) if hs else 1.0
    two_col_ws = [c.width for c in cells if (c.mask & 0b000111) and (c.mask & 0b111000) and c.width > 0]
    nom_w = float(np.median(two_col_ws)) if two_col_ws else 0.65 * h_med

    lines_cells = group_cells_slanted_lines(cells)
    out_lines: list[str] = []
    for ln in lines_cells:
        theta = _line_angle_theil_sen(ln)
        ct, st = float(np.cos(theta)), float(np.sin(theta))
        us = [c.cx * ct + c.cy * st for c in ln]
        pitch = _estimate_line_pitch(us, nom_w) if lattice_spacing else None

        chars = [ln[0].char]
        for i in range(1, len(ln)):
            du = us[i] - us[i - 1]
            if pitch is not None and pitch > 4.0:
                if du >= 1.52 * pitch:
                    chars.append(" ")
            else:
                edge_gap = du - 0.5 * (ln[i - 1].width + ln[i].width)
                if edge_gap > space_gap_factor * nom_w:
                    chars.append(" ")
            chars.append(ln[i].char)
        out_lines.append("".join(chars))
    return out_lines


def estimate_region_tilt(
    cells: list[PredCell],
    *,
    min_slope: float = _NS_DEC.tilt_min_slope,
    max_slope: float = _NS_DEC.tilt_max_slope,
) -> float:
    """Fix 2A: Robust region tilt angle (radians) from immediate same-line right neighbors.

    Returns 0.0 on flat/near-horizontal strips (`|median_slope| < min_slope`) so horizontal
    multi-line strips incur zero rotation drift.
    """
    if len(cells) < 3:
        return 0.0
    h_med = float(np.median([c.height for c in cells if c.height > 0] or [1.0]))
    w_med = float(np.median([c.width for c in cells if c.width > 0] or [0.65 * h_med]))
    slopes: list[float] = []
    for i, a in enumerate(cells):
        best_dx = 1e9
        best_s: float | None = None
        for j, b in enumerate(cells):
            if i == j:
                continue
            dx = b.cx - a.cx
            dy = b.cy - a.cy
            if 0.6 * w_med <= dx <= 2.8 * w_med and abs(dy) <= max_slope * dx + 0.35 * h_med:
                if dx < best_dx:
                    best_dx = dx
                    best_s = dy / dx
        if best_s is not None and abs(best_s) <= max_slope:
            slopes.append(best_s)
    if len(slopes) < 3:
        return 0.0
    med_s = float(np.median(slopes))
    if abs(med_s) < min_slope:
        return 0.0
    return float(math.atan(med_s))


def cells_to_lines_derotated(
    cells: list[PredCell],
    *,
    space_gap_factor: float = _NS_DEC.space_gap_factor,
    min_slope: float = _NS_DEC.tilt_min_slope,
    max_slope: float = _NS_DEC.tilt_max_slope,
) -> list[str]:
    """Decode cells into lines after derotating by the region's global tilt angle when tilted."""
    if not cells:
        return []
    theta = estimate_region_tilt(cells, min_slope=min_slope, max_slope=max_slope)
    if theta == 0.0:
        return cells_to_lines([c.to_cellbox() for c in cells], space_gap_factor=space_gap_factor)
    ct, st = math.cos(theta), math.sin(theta)
    rot_boxes: list[CellBox] = []
    for c in cells:
        u = c.cx * ct + c.cy * st
        v = -c.cx * st + c.cy * ct
        hw, hh = 0.5 * c.width, 0.5 * c.height
        cb = c.to_cellbox()
        rot_boxes.append(CellBox(u - hw, v - hh, u + hw, v + hh, cb.class_id, cb.mask))
    return cells_to_lines(rot_boxes, space_gap_factor=space_gap_factor)


def _group_cells_derotated_rows(cells: list[PredCell], *, y_tol_factor: float = _NS_DEC.row_y_tol_heights) -> list[list[PredCell]]:
    """Group cells into horizontal rows in the region's derotated `(u, v)` frame."""
    if not cells:
        return []
    theta = estimate_region_tilt(cells)
    ct, st = math.cos(theta), math.sin(theta)
    h_med = float(np.median([c.height for c in cells if c.height > 0] or [1.0]))
    uv = [(c.cx * ct + c.cy * st, -c.cx * st + c.cy * ct, c) for c in cells]
    uv.sort(key=lambda t: t[1])
    rows: list[list[tuple[float, float, PredCell]]] = []
    row_vs: list[float] = []
    for item in uv:
        placed = False
        for i, rv in enumerate(row_vs):
            if abs(item[1] - rv) <= y_tol_factor * h_med:
                rows[i].append(item)
                row_vs[i] = float(np.mean([x[1] for x in rows[i]]))
                placed = True
                break
        if not placed:
            rows.append([item])
            row_vs.append(item[1])
    order = sorted(range(len(rows)), key=lambda i: row_vs[i])
    return [[t[2] for t in sorted(rows[i], key=lambda x: x[0])] for i in order]


def dedupe_twin_lr_cells(
    cells: list[PredCell],
    *,
    max_dx_w: float = _NS_DEC.twin_lr_max_dx_widths,
    max_dy_h: float = _NS_S2.cell_match_dist_factor,
    anchor_min_score: float = _NS_DEC.lattice_anchor_min_score,
    anchor_reach_pitch: float = _NS_DEC.lattice_anchor_reach_pitch,
    phase_margin: float = _NS_DEC.twin_lr_phase_margin,
) -> list[PredCell]:
    """Fix 1A: Deduplicate physically impossible R-only + L-only twin detections of one dot column.

    When adjacent cells `(a, b)` satisfy `a` right-only (bits 4..6), `b` left-only (bits 1..3),
    `(a.mask >> 3) == b.mask`, and `0 < du <= max_dx_w * w_ref`, they are competing L/R box
    interpretations of the exact same physical column of dots. Keep whichever aligns better with
    nearby 2-column lattice anchors (falling back to higher confidence).
    """
    if len(cells) < 2:
        return list(cells)
    out: list[PredCell] = []
    for ln in _group_cells_derotated_rows(cells):
        if len(ln) < 2:
            out.extend(ln)
            continue
        two_col = [c for c in ln if (c.mask & 0b000111) and (c.mask & 0b111000)]
        w_med = float(np.median([c.width for c in (two_col or ln)]))
        theta = _line_angle_theil_sen(ln)
        ct, st = math.cos(theta), math.sin(theta)
        us = [c.cx * ct + c.cy * st for c in ln]
        pitch = _estimate_line_pitch(us, w_med)
        anchors = [us[i] for i, c in enumerate(ln) if (c.mask & 0b000111) and (c.mask & 0b111000) and c.score >= anchor_min_score]

        drop: set[int] = set()
        for i in range(len(ln) - 1):
            if i in drop:
                continue
            a, b = ln[i], ln[i + 1]
            is_a_r = bool(a.mask & 0b111000) and not bool(a.mask & 0b000111)
            is_b_l = bool(b.mask & 0b000111) and not bool(b.mask & 0b111000)
            if not (is_a_r and is_b_l and (a.mask >> 3) == b.mask):
                continue
            w_ref = 0.5 * (a.width + b.width)
            h_ref = 0.5 * (a.height + b.height)
            du = us[i + 1] - us[i]
            dv = abs((-b.cx * st + b.cy * ct) - (-a.cx * st + a.cy * ct))
            if 0.0 < du <= max_dx_w * w_ref and dv <= max_dy_h * h_ref:
                keep_a = a.score >= b.score
                if pitch and pitch > 4.0 and anchors:
                    mid_u = 0.5 * (us[i] + us[i + 1])
                    near = [ua for ua in anchors if abs(ua - mid_u) <= anchor_reach_pitch * pitch]
                    if near:
                        err_a = float(np.median([abs(((us[i] - ua) / pitch + 0.5) % 1.0 - 0.5) for ua in near]))
                        err_b = float(np.median([abs(((us[i + 1] - ua) / pitch + 0.5) % 1.0 - 0.5) for ua in near]))
                        if abs(err_a - err_b) >= phase_margin:
                            keep_a = err_a < err_b
                drop.add(i + 1 if keep_a else i)
        out.extend(c for idx, c in enumerate(ln) if idx not in drop)
    return out


def _fit_lattice_phase(us_anchors: list[float], pitch_init: float) -> tuple[float, float, float]:
    """Refine pitch within +/-6% to minimize 75th-percentile wrapped phase error of 2-column anchors."""
    arr = np.asarray(us_anchors, dtype=np.float64)
    best = (pitch_init, 0.0, 1.0)
    for mult in np.linspace(0.94, 1.06, 25):
        p = pitch_init * float(mult)
        ang = 2.0 * math.pi * (arr / p)
        phi = math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang))))
        u0 = (phi / (2.0 * math.pi)) * p
        res = ((arr - u0) / p + 0.5) % 1.0 - 0.5
        err = float(np.quantile(np.abs(res), 0.75))
        if err < best[2]:
            best = (p, u0, err)
    return best


def snap_shifted_right_cells(
    cells: list[PredCell],
    *,
    col_shift_thr: float = _NS_DEC.column_shift_thr,
    max_anchor_err: float = _NS_DEC.lattice_max_anchor_err,
    anchor_min_score: float = _NS_DEC.lattice_anchor_min_score,
    word_gap_pitch: float = _NS_DEC.lattice_word_gap_pitch,
    anchor_reach_pitch: float = _NS_DEC.lattice_anchor_reach_pitch,
) -> list[PredCell]:
    """Fix 1B: Anchor-verified R->L column-phase snapping for left-shifted 1-column cells.

    Only snaps right-column-only cells (`4/5/6`) whose box center shifts strongly leftward
    (`r <= -col_shift_thr`) relative to a verified tight 2-column anchor lattice (within-word,
    or line-global for pure 1-column words like `ball`/`all` when anchor error <= `max_anchor_err`).
    Never fabricates right-column prefixes from left-column letters.
    """
    if len(cells) < 3:
        return list(cells)
    out: list[PredCell] = []
    for ln in _group_cells_derotated_rows(cells):
        two_col = [
            i for i, c in enumerate(ln) if (c.mask & 0b000111) and (c.mask & 0b111000) and c.score >= anchor_min_score
        ]
        if len(ln) < 3 or len(two_col) < 2:
            out.extend(ln)
            continue
        w_med = float(np.median([ln[i].width for i in two_col]))
        theta = _line_angle_theil_sen(ln)
        ct, st = math.cos(theta), math.sin(theta)
        us = [c.cx * ct + c.cy * st for c in ln]
        pitch0 = _estimate_line_pitch(us, w_med)
        if pitch0 is None or pitch0 <= 4.0:
            out.extend(ln)
            continue

        pitch_g, u0_g, err_g = _fit_lattice_phase([us[i] for i in two_col], pitch0)

        # Segment line into contiguous words so irregular word spaces never corrupt phase
        words: list[list[int]] = [[0]]
        for i in range(1, len(ln)):
            if (us[i] - us[i - 1]) > word_gap_pitch * pitch0:
                words.append([i])
            else:
                words[-1].append(i)

        for w_idx in words:
            w_anc = [i for i in w_idx if i in two_col]
            for i in w_idx:
                c = ln[i]
                is_r = bool(c.mask & 0b111000) and not bool(c.mask & 0b000111)
                if not is_r:
                    out.append(c)
                    continue
                r_val: float | None = None
                p_use = pitch0
                if len(w_anc) >= 2:
                    pw, u0w, errw = _fit_lattice_phase([us[a] for a in w_anc], pitch0)
                    if errw <= max_anchor_err:
                        r_val = ((us[i] - u0w) / pw + 0.5) % 1.0 - 0.5
                        p_use = pw
                elif len(w_anc) == 1:
                    if err_g <= max_anchor_err and abs(us[i] - us[w_anc[0]]) <= anchor_reach_pitch * pitch_g:
                        r_val = ((us[i] - us[w_anc[0]]) / pitch_g + 0.5) % 1.0 - 0.5
                        p_use = pitch_g
                elif err_g <= max_anchor_err and len(two_col) >= 3:
                    # Pure 1-column word (e.g., 'all', 'ball'): use global lattice only when tight
                    r_val = ((us[i] - u0_g) / pitch_g + 0.5) % 1.0 - 0.5
                    p_use = pitch_g

                if r_val is not None and r_val <= -col_shift_thr:
                    shift_u = -r_val * p_use
                    dx, dy = shift_u * ct, shift_u * st
                    bp = c.bit_probs
                    out.append(
                        PredCell(
                            x0=c.x0 + dx,
                            y0=c.y0 + dy,
                            x1=c.x1 + dx,
                            y1=c.y1 + dy,
                            mask=c.mask >> 3,
                            score=c.score,
                            bit_probs=(bp[3], bp[4], bp[5], bp[0], bp[1], bp[2]),
                            border_dist=c.border_dist,
                        )
                    )
                else:
                    out.append(c)
    return out


def merge_adjacent_region_groups(
    groups: list[list[PredCell]],
    *,
    overlap_area_thr: float = _NS_DEC.region_overlap_area_thr,
    v_overlap_thr: float = _NS_DEC.region_adj_v_overlap_thr,
    h_gap_heights: float = _NS_DEC.region_adj_h_gap_heights,
    max_height_ratio: float = _NS_S1.max_height_ratio,
) -> list[list[PredCell]]:
    """Fix 2B: Merge overlapping or horizontally adjacent Stage-1 region cell groups before line decoding."""
    if len(groups) <= 1:
        return [list(g) for g in groups]

    def _bbox(cs: list[PredCell]) -> tuple[float, float, float, float, float]:
        return (
            min(c.x0 for c in cs),
            min(c.y0 for c in cs),
            max(c.x1 for c in cs),
            max(c.y1 for c in cs),
            float(np.median([c.height for c in cs if c.height > 0] or [1.0])),
        )

    cur = [list(g) for g in groups]
    changed = True
    while changed:
        changed = False
        used = [False] * len(cur)
        nxt: list[list[PredCell]] = []
        for i in range(len(cur)):
            if used[i]:
                continue
            gi = cur[i]
            used[i] = True
            bi = _bbox(gi)
            for j in range(i + 1, len(cur)):
                if used[j]:
                    continue
                bj = _bbox(cur[j])
                inter_x = max(0.0, min(bi[2], bj[2]) - max(bi[0], bj[0]))
                inter_y = max(0.0, min(bi[3], bj[3]) - max(bi[1], bj[1]))
                area_min = max(1.0, min((bi[2] - bi[0]) * (bi[3] - bi[1]), (bj[2] - bj[0]) * (bj[3] - bj[1])))
                min_bh = max(1.0, min(bi[3] - bi[1], bj[3] - bj[1]))
                h_cell = max(bi[4], bj[4])
                h_gap = max(bi[0], bj[0]) - min(bi[2], bj[2])
                overlap_boxes = (inter_x * inter_y) / area_min >= overlap_area_thr
                horiz_adj = (
                    (inter_y / min_bh) >= v_overlap_thr
                    and h_gap <= h_gap_heights * h_cell
                    and (max(bi[4], bj[4]) / max(1.0, min(bi[4], bj[4]))) <= max_height_ratio
                )
                if overlap_boxes or horiz_adj:
                    gi = gi + cur[j]
                    bi = _bbox(gi)
                    used[j] = True
                    changed = True
            nxt.append(gi)
        cur = nxt
    return cur


def decode_crop_cells(
    cells: list[PredCell],
    *,
    space_gap_factor: float = 0.85,
    singleton_thr: float = 0.55,
    use_lattice: bool = False,
    lattice_col_shift_thr: float = 0.18,
    lattice_spacing: bool = False,
    refine_columns: bool = False,
    derotate: bool = False,
) -> tuple[str, list[PredCell]]:
    """Decode cells inside one Stage-1 crop into normalized raw Unicode Braille."""
    valid = [c for c in cells if 1 <= c.mask <= 63]
    valid = dedupe_cells(valid)
    if refine_columns:
        valid = dedupe_twin_lr_cells(valid)
    valid = filter_singletons(valid, singleton_thr=singleton_thr)
    if not valid:
        return "", []
    if refine_columns:
        valid = snap_shifted_right_cells(valid, col_shift_thr=lattice_col_shift_thr)
    if use_lattice:
        valid = lattice_refine_cells(valid, col_shift_thr=lattice_col_shift_thr)
        lines = _slanted_lines_to_text(valid, space_gap_factor=space_gap_factor, lattice_spacing=lattice_spacing)
    elif derotate:
        lines = cells_to_lines_derotated(valid, space_gap_factor=space_gap_factor)
    else:
        lines = cells_to_lines([c.to_cellbox() for c in valid], space_gap_factor=space_gap_factor)
    return normalize_braille("\n".join(lines)), valid


def decode_scene_crops(
    crop_cells_full: list[tuple[tuple[int, int, int, int], list[PredCell]]],
    *,
    space_gap_factor: float = 0.85,
    singleton_thr: float = 0.55,
    use_lattice: bool = False,
    lattice_col_shift_thr: float = 0.18,
    lattice_spacing: bool = False,
    merge_global_lines: bool = False,
    refine_columns: bool = False,
    derotate: bool = False,
    merge_adjacent_regions: bool = False,
) -> tuple[str, list[PredCell]]:
    """Combine detections across multiple Stage-1 crops in full-scene coordinates.

    Deduplicates cells across overlapping crops globally, then reconstructs lines per
    region block (merging overlapping/adjacent regions when `merge_adjacent_regions=True`)
    in top-to-bottom, left-to-right reading order.
    """
    all_raw: list[tuple[int, PredCell]] = []
    for region_idx, (_, cells) in enumerate(crop_cells_full):
        for c in cells:
            if 1 <= c.mask <= 63:
                all_raw.append((region_idx, c))
    if not all_raw:
        return "", []

    # Global cross-crop deduplication keeping the best observation of each physical cell
    ordered = sorted(all_raw, key=lambda t: (t[1].score, min(t[1].border_dist, _NS_S2.border_margin_px)), reverse=True)
    kept_pairs: list[tuple[int, PredCell]] = []
    for ridx, cand in ordered:
        dup = False
        for _, k in kept_pairs:
            w_ref = 0.5 * (cand.width + k.width)
            h_ref = 0.5 * (cand.height + k.height)
            if abs(cand.cx - k.cx) <= _NS_S2.cell_match_dist_factor * w_ref and abs(cand.cy - k.cy) <= _NS_S2.cell_match_dist_factor * h_ref:
                dup = True
                break
            ix0 = max(cand.x0, k.x0)
            iy0 = max(cand.y0, k.y0)
            ix1 = min(cand.x1, k.x1)
            iy1 = min(cand.y1, k.y1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            union = cand.width * cand.height + k.width * k.height - inter
            if union > 0 and (inter / union) >= _NS_S2.cell_match_iou_thr:
                dup = True
                break
        if not dup:
            kept_pairs.append((ridx, cand))

    # Group surviving cells back by their originating region, filter isolated low-conf singletons
    by_region: dict[int, list[PredCell]] = {}
    for ridx, c in kept_pairs:
        by_region.setdefault(ridx, []).append(c)

    surviving_regions: list[list[PredCell]] = []
    for rcells in by_region.values():
        rcells = filter_singletons(rcells, singleton_thr=singleton_thr)
        if rcells:
            surviving_regions.append(rcells)
    if not surviving_regions:
        return "", []

    if merge_adjacent_regions:
        surviving_regions = merge_adjacent_region_groups(surviving_regions)

    if merge_global_lines:
        flat_cells = [c for grp in surviving_regions for c in grp]
        if refine_columns:
            flat_cells = dedupe_twin_lr_cells(flat_cells)
            flat_cells = snap_shifted_right_cells(flat_cells, col_shift_thr=lattice_col_shift_thr)
        if use_lattice:
            flat_cells = lattice_refine_cells(flat_cells, col_shift_thr=lattice_col_shift_thr)
        lines = _slanted_lines_to_text(flat_cells, space_gap_factor=space_gap_factor, lattice_spacing=lattice_spacing)
        return normalize_braille("\n".join(lines)), flat_cells

    region_blocks: list[tuple[float, float, float, str, list[PredCell]]] = []
    for rcells in surviving_regions:
        if refine_columns:
            rcells = dedupe_twin_lr_cells(rcells)
            rcells = snap_shifted_right_cells(rcells, col_shift_thr=lattice_col_shift_thr)
        if use_lattice:
            rcells = lattice_refine_cells(rcells, col_shift_thr=lattice_col_shift_thr)
            lines = _slanted_lines_to_text(rcells, space_gap_factor=space_gap_factor, lattice_spacing=lattice_spacing)
        elif derotate:
            lines = cells_to_lines_derotated(rcells, space_gap_factor=space_gap_factor)
        else:
            lines = cells_to_lines([c.to_cellbox() for c in rcells], space_gap_factor=space_gap_factor)
        txt = normalize_braille("\n".join(lines))
        if not txt:
            continue
        y_mid = float(np.median([c.cy for c in rcells]))
        x_min = float(min(c.x0 for c in rcells))
        h_med = float(np.median([c.height for c in rcells]))
        region_blocks.append((y_mid, x_min, h_med, txt, rcells))

    if not region_blocks:
        return "", []

    # Sort blocks top-to-bottom; blocks on roughly the same horizontal band sort left-to-right
    region_blocks.sort(key=lambda t: t[0])
    bands: list[list[tuple[float, float, float, str, list[PredCell]]]] = []
    for blk in region_blocks:
        placed = False
        for band in bands:
            ref_y = float(np.mean([b[0] for b in band]))
            ref_h = float(np.mean([b[2] for b in band]))
            if abs(blk[0] - ref_y) <= _NS_DEC.band_y_tol_heights * max(ref_h, blk[2]):
                band.append(blk)
                placed = True
                break
        if not placed:
            bands.append([blk])

    final_lines: list[str] = []
    final_cells: list[PredCell] = []
    for band in bands:
        band.sort(key=lambda b: b[1])
        # Same horizontal band of separate word segments joins with a space if each is 1 line
        if all("\n" not in b[3] for b in band):
            final_lines.append(" ".join(b[3] for b in band))
        else:
            for b in band:
                final_lines.append(b[3])
        for b in band:
            final_cells.extend(b[4])

    return normalize_braille("\n".join(final_lines)), final_cells


def ground_truth_scene_transcript(scene_dict: dict) -> str:
    """Build deterministic scene-level ground-truth Unicode Braille transcript in reading order."""
    blocks: list[tuple[float, float, float, str]] = []
    for seg in scene_dict["segments"]:
        txt = normalize_braille(seg.get("transcript", ""))
        if not txt or not seg.get("cells_native"):
            continue
        bx0, by0, bx1, by1 = seg["box_native"]
        blocks.append((0.5 * (by0 + by1), bx0, max(1.0, by1 - by0), txt))
    if not blocks:
        return ""
    blocks.sort(key=lambda b: b[0])
    bands: list[list[tuple[float, float, float, str]]] = []
    for blk in blocks:
        placed = False
        for band in bands:
            ref_y = float(np.mean([b[0] for b in band]))
            ref_h = float(np.mean([b[2] for b in band]))
            if abs(blk[0] - ref_y) <= _NS_DEC.band_y_tol_heights * max(ref_h, blk[2]):
                band.append(blk)
                placed = True
                break
        if not placed:
            bands.append([blk])
    lines: list[str] = []
    for band in bands:
        band.sort(key=lambda b: b[1])
        if all("\n" not in b[3] for b in band):
            lines.append(" ".join(b[3] for b in band))
        else:
            for b in band:
                lines.append(b[3])
    return normalize_braille("\n".join(lines))


def summarize_cer_records(records: list[dict]) -> dict:
    cers = [r["cer"] for r in records]
    total_edits = sum(r["edits"] for r in records)
    total_ref = sum(r["ref_len"] for r in records)
    empty = sum(1 for r in records if r["pred_len"] == 0)
    exact = sum(1 for r in records if r["edits"] == 0)
    le2 = sum(1 for c in cers if c <= 0.02)
    le5 = sum(1 for c in cers if c <= 0.05)
    le15 = sum(1 for c in cers if c <= 0.15)
    return {
        "n": len(records),
        "median_cer_pct": round(100.0 * float(np.quantile(cers, 0.5, method="linear")), 3) if cers else 0.0,
        "p90_cer_pct": round(100.0 * float(np.quantile(cers, 0.9, method="linear")), 3) if cers else 0.0,
        "mean_cer_pct": round(100.0 * float(np.mean(cers)), 3) if cers else 0.0,
        "pooled_cer_pct": round(100.0 * total_edits / max(1, total_ref), 3),
        "total_edits": int(total_edits),
        "total_ref_chars": int(total_ref),
        "empty_reads": int(empty),
        "exact_matches": int(exact),
        "le_2pct": int(le2),
        "le_5pct": int(le5),
        "le_15pct": int(le15),
    }


def evaluate_cell_matching(
    gt_cells: list[dict],
    pred_cells: list[PredCell],
    train_class_counts: dict[str, int] | None = None,
) -> dict:
    """Spatial cell matching for per-dot bit accuracy and rare-pattern accuracy."""
    used_pred = set()
    matched = 0
    exact_pattern = 0
    bit_correct = np.zeros(6, dtype=np.int64)
    rare5_total = 0
    rare5_exact = 0
    rare15_total = 0
    rare15_exact = 0

    for gc in gt_cells:
        gx = 0.5 * (gc["x0"] + gc["x1"])
        gy = 0.5 * (gc["y0"] + gc["y1"])
        gw = max(4.0, gc["x1"] - gc["x0"])
        gh = max(4.0, gc["y1"] - gc["y0"])
        gmask = int(gc["mask"])
        gcid = str(gc["class_id"])
        is_r5 = train_class_counts is not None and train_class_counts.get(gcid, 0) <= 5
        is_r15 = train_class_counts is not None and train_class_counts.get(gcid, 0) <= 15
        if is_r5:
            rare5_total += 1
        if is_r15:
            rare15_total += 1

        best_i = -1
        best_d = 1e9
        for i, pc in enumerate(pred_cells):
            if i in used_pred:
                continue
            dx = abs(pc.cx - gx) / gw
            dy = abs(pc.cy - gy) / gh
            if dx <= 0.65 and dy <= 0.65:
                d = dx * dx + dy * dy
                if d < best_d:
                    best_d = d
                    best_i = i
        if best_i >= 0:
            used_pred.add(best_i)
            matched += 1
            pmask = pred_cells[best_i].mask
            if pmask == gmask:
                exact_pattern += 1
                if is_r5:
                    rare5_exact += 1
                if is_r15:
                    rare15_exact += 1
            for b in range(6):
                if ((pmask >> b) & 1) == ((gmask >> b) & 1):
                    bit_correct[b] += 1

    return {
        "gt_total": len(gt_cells),
        "matched_loc": matched,
        "exact_pattern": exact_pattern,
        "bit_correct": bit_correct.tolist(),
        "rare5_total": rare5_total,
        "rare5_exact": rare5_exact,
        "rare15_total": rare15_total,
        "rare15_exact": rare15_exact,
    }


def score_transcript(ref: str, hyp: str) -> dict:
    ref_n = normalize_braille(ref)
    hyp_n = normalize_braille(hyp)
    ed = edit_distance(ref_n, hyp_n)
    return {
        "ref": ref_n,
        "hyp": hyp_n,
        "edits": ed,
        "ref_len": len(ref_n),
        "pred_len": len(hyp_n),
        "cer": ed / max(1, len(ref_n)),
    }

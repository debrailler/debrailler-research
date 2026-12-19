"""Phase 3: Cross-architecture Stage-2 cell probability ensemble (`Factorized CleanRTMDetS` + `HybridReader`).

Fuses detections from two genuinely orthogonal clean-room Stage-2 architectures:
  - `Factorized CleanRTMDetS` (multi-scale box regression + 6 dot sigmoids, 640x256)
  - `HybridReader` (stride-4 dense center heatmap + 3x3 local bit voting, 512x160)

Because `Factorized` regresses exact bounding boxes while `HybridReader` predicts
centers with fixed nominal boxes, matching uses center-distance + IoU and retains
`Factorized`'s learned bounding boxes for matched pairs while fusing 6-bit probabilities.
"""

from __future__ import annotations

import math

import numpy as np

from debrailler_data.reader_settings import NATURAL_SCENE
from debrailler_eval.natural_decode import PredCell

_NS_S2 = NATURAL_SCENE.stage2


def _logit(p: float, eps: float = 1e-3) -> float:
    pc = min(1.0 - eps, max(eps, float(p)))
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def fuse_two_arch_cells(
    fact_cells: list[PredCell],
    hyb_cells: list[PredCell],
    *,
    w_fact: float = _NS_S2.ensemble_w_fact,
    matched_thr: float = _NS_S2.ensemble_matched_thr,
    fact_solo_thr: float = _NS_S2.ensemble_fact_solo_thr,
    hyb_solo_thr: float = _NS_S2.ensemble_hyb_solo_thr,
    use_log_odds: bool = True,
    dist_factor: float = _NS_S2.ensemble_match_dist_factor,
    iou_thr: float = _NS_S2.ensemble_match_iou_thr,
) -> list[PredCell]:
    """Match and fuse cell predictions from Factorized CleanRTMDetS and HybridReader.

    Args:
      fact_cells: Candidate cells from Factorized CleanRTMDetS (typically run at a permissive
        per-model threshold such as `0.30` so cross-model consensus can rescue faint cells).
      hyb_cells: Candidate cells from HybridReader (similarly run at a permissive threshold).
      w_fact: Weight on Factorized probabilities (`1 - w_fact` on Hybrid).
      matched_thr: Minimum weighted consensus objectness score for matched pairs.
      fact_solo_thr: Stricter threshold for cells detected ONLY by Factorized.
      hyb_solo_thr: Stricter threshold for cells detected ONLY by Hybrid.
      use_log_odds: If True, average clipped log-odds (lets a confident model overrule an
        uncertain 0.51 prediction); if False, linearly average probabilities.
    """
    w_hyb = 1.0 - w_fact
    candidates: list[tuple[float, int, int]] = []
    for fi, fc in enumerate(fact_cells):
        for hi, hc in enumerate(hyb_cells):
            w_ref = max(4.0, 0.5 * (fc.width + hc.width))
            h_ref = max(4.0, 0.5 * (fc.height + hc.height))
            dx = abs(fc.cx - hc.cx) / w_ref
            dy = abs(fc.cy - hc.cy) / h_ref
            ix0, iy0 = max(fc.x0, hc.x0), max(fc.y0, hc.y0)
            ix1, iy1 = min(fc.x1, hc.x1), min(fc.y1, hc.y1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            union = fc.width * fc.height + hc.width * hc.height - inter
            iou = inter / union if union > 0 else 0.0
            if (dx <= dist_factor and dy <= dist_factor) or iou >= iou_thr:
                dist = math.hypot(dx, dy) - 0.5 * iou
                candidates.append((dist, fi, hi))

    candidates.sort(key=lambda t: t[0])
    used_f: set[int] = set()
    used_h: set[int] = set()
    fused: list[PredCell] = []

    for _, fi, hi in candidates:
        if fi in used_f or hi in used_h:
            continue
        used_f.add(fi)
        used_h.add(hi)
        fc = fact_cells[fi]
        hc = hyb_cells[hi]
        score_ens = w_fact * fc.score + w_hyb * hc.score
        if score_ens < matched_thr:
            continue

        if use_log_odds:
            bp = tuple(
                _sigmoid(w_fact * _logit(fc.bit_probs[b]) + w_hyb * _logit(hc.bit_probs[b]))
                for b in range(6)
            )
        else:
            bp = tuple(w_fact * fc.bit_probs[b] + w_hyb * hc.bit_probs[b] for b in range(6))

        mask = sum((1 << b) for b in range(6) if bp[b] >= 0.5)
        if mask == 0:
            mask = 1 << int(np.argmax(bp))

        # Preserve Factorized's learned tight bounding box; keep stronger border margin
        fused.append(
            PredCell(
                x0=fc.x0,
                y0=fc.y0,
                x1=fc.x1,
                y1=fc.y1,
                mask=mask,
                score=float(score_ens),
                bit_probs=bp,
                border_dist=max(fc.border_dist, hc.border_dist),
            )
        )

    for fi, fc in enumerate(fact_cells):
        if fi not in used_f and fc.score >= fact_solo_thr:
            fused.append(fc)

    for hi, hc in enumerate(hyb_cells):
        if hi not in used_h and hc.score >= hyb_solo_thr:
            fused.append(hc)

    return fused

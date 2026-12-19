"""Losses (PLAN 1.4): CenterNet focal loss on the heatmaps, BCE (or CE) on the cell bits."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

N_HEAT = 3


def _validate_hard_center_options(weight: float, threshold: float):
    if not math.isfinite(weight) or weight < 1.0:
        raise ValueError("hard_center_positive_weight must be finite and >= 1")
    if not math.isfinite(threshold) or not 0.0 < threshold < 1.0:
        raise ValueError("hard_center_threshold must be finite and strictly between 0 and 1")


def focal_heatmap_loss(logits, target, mask, alpha: float = 2.0, beta: float = 4.0, *,
                       hard_center_positive_weight: float = 1.0, hard_center_threshold: float = 0.4):
    """Penalty-reduced pixel focal loss (CenterNet, Zhou et al. 2019), per channel.

    logits, target, mask: (N, C, H, W). Positives are pixels where target == 1.
    Returns (C,) losses, each normalized by that channel's number of positives
    in the batch (at least 1).

    The opt-in multiplier only affects positive centre (channel 2) terms whose
    detached probability is strictly below the threshold, not their count.
    """
    _validate_hard_center_options(hard_center_positive_weight, hard_center_threshold)
    logits = logits.float()
    pos = (target >= 1.0).float() * mask
    neg = (target < 1.0).float() * mask
    log_p, log_1mp = F.logsigmoid(logits), F.logsigmoid(-logits)
    p = torch.sigmoid(logits)
    pos_terms = log_p * (1 - p) ** alpha * pos
    if hard_center_positive_weight != 1.0:
        # Extra weighting on top of focal's existing hard-example emphasis.
        # Keep the original masks/counts, and never weight negative terms.
        weight = torch.ones_like(p)
        weight[:, 2] = torch.where(p[:, 2].detach() < hard_center_threshold,
                                   hard_center_positive_weight, 1.0)
        pos_terms = pos_terms * weight
    pos_l = -pos_terms.sum((0, 2, 3))
    neg_l = -(log_1mp * p ** alpha * (1 - target) ** beta * neg).sum((0, 2, 3))
    n_pos = pos.sum((0, 2, 3)).clamp(min=1)
    return (pos_l + neg_l) / n_pos


def bits_loss(logits, bits, mask):
    """BCE on the 6 dot logits over the cell-centre discs."""
    l = F.binary_cross_entropy_with_logits(logits.float(), bits, reduction="none").sum(1)
    return (l * mask).sum() / mask.sum().clamp(min=1) / 6


def class_loss(logits, cls, mask):
    """E2: cross-entropy over 64 classes on the same discs."""
    l = F.cross_entropy(logits.float(), cls, reduction="none")
    return (l * mask).sum() / mask.sum().clamp(min=1)


def total_loss(out, batch, head: str, w_heat=(1.0, 1.0, 1.0), w_bits: float = 1.0, *,
               hard_center_positive_weight: float = 1.0, hard_center_threshold: float = 0.4):
    heat = focal_heatmap_loss(out[:, :N_HEAT], batch["heat"], batch["heat_mask"],
                              hard_center_positive_weight=hard_center_positive_weight,
                              hard_center_threshold=hard_center_threshold)
    if head == "bits":
        b = bits_loss(out[:, N_HEAT:], batch["bits"], batch["bits_mask"])
    else:
        b = class_loss(out[:, N_HEAT:], batch["cls"], batch["bits_mask"])
    w = torch.tensor(w_heat, device=heat.device)
    loss = (heat * w).sum() + w_bits * b
    return loss, {"recto": heat[0].item(), "verso": heat[1].item(), "center": heat[2].item(), "bits": b.item()}

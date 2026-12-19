"""Clean-room anchor-free object detection & factorized Braille dot losses.

Zero third-party AGPL dependencies (no `ultralytics` imports). Implements standard
published anchor-free detection math directly in PyTorch:
  - Task-Aligned Assigner (Feng et al., TOOD, ICCV 2021)
  - Complete IoU box regression loss (Zheng et al., AAAI 2020)
  - Distribution Focal Loss (Li et al., GFL, NeurIPS 2020)
  - Factorized 6-dot Braille bit BCE strictly on assigned foreground anchors
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_anchors(
    feats: list[torch.Tensor],
    strides: torch.Tensor | tuple[int, ...] | list[int],
    grid_cell_offset: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate concatenated (A, 2) grid anchor centers and (A, 1) stride tensor."""
    anchor_points: list[torch.Tensor] = []
    stride_tensors: list[torch.Tensor] = []
    dtype = feats[0].dtype
    device = feats[0].device
    for feat, stride in zip(feats, strides):
        h, w = feat.shape[-2], feat.shape[-1]
        sx = torch.arange(w, device=device, dtype=dtype) + grid_cell_offset
        sy = torch.arange(h, device=device, dtype=dtype) + grid_cell_offset
        gy, gx = torch.meshgrid(sy, sx, indexing="ij")
        anchor_points.append(torch.stack((gx, gy), dim=-1).reshape(-1, 2))
        stride_tensors.append(torch.full((h * w, 1), float(stride), dtype=dtype, device=device))
    return torch.cat(anchor_points, dim=0), torch.cat(stride_tensors, dim=0)


def dist2bbox(
    distance: torch.Tensor,
    anchor_points: torch.Tensor,
    xywh: bool = False,
    dim: int = -1,
) -> torch.Tensor:
    """Decode (left, top, right, bottom) distances from anchor centers to xyxy or xywh."""
    lt, rb = distance.chunk(2, dim)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    if xywh:
        c_xy = (x1y1 + x2y2) * 0.5
        wh = x2y2 - x1y1
        return torch.cat((c_xy, wh), dim)
    return torch.cat((x1y1, x2y2), dim)


def bbox2dist(anchor_points: torch.Tensor, bbox: torch.Tensor, reg_max: int) -> torch.Tensor:
    """Encode xyxy boxes (in stride units) to clamped (l, t, r, b) distances for DFL."""
    x1y1, x2y2 = bbox.chunk(2, -1)
    return torch.cat((anchor_points - x1y1, x2y2 - anchor_points), -1).clamp_(0.0, float(reg_max - 1) - 1e-4)


def xywh2xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert (..., 4) center-size (cx, cy, w, h) boxes to (x1, y1, x2, y2)."""
    cx, cy, w, h = boxes.unbind(-1)
    half_w = w * 0.5
    half_h = h * 0.5
    return torch.stack((cx - half_w, cy - half_h, cx + half_w, cy + half_h), dim=-1)


def bbox_iou(
    box1: torch.Tensor,
    box2: torch.Tensor,
    *,
    ciou: bool = False,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Elementwise IoU or Complete IoU (CIoU) between broadcastable xyxy box tensors."""
    b1_x1, b1_y1, b1_x2, b1_y2 = box1.unbind(-1)
    b2_x1, b2_y1, b2_x2, b2_y2 = box2.unbind(-1)

    inter_w = (torch.minimum(b1_x2, b2_x2) - torch.maximum(b1_x1, b2_x1)).clamp_(min=0.0)
    inter_h = (torch.minimum(b1_y2, b2_y2) - torch.maximum(b1_y1, b2_y1)).clamp_(min=0.0)
    inter = inter_w * inter_h

    w1 = (b1_x2 - b1_x1).clamp_(min=0.0)
    h1 = (b1_y2 - b1_y1).clamp_(min=0.0)
    w2 = (b2_x2 - b2_x1).clamp_(min=0.0)
    h2 = (b2_y2 - b2_y1).clamp_(min=0.0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union
    if not ciou:
        return iou

    cw = torch.maximum(b1_x2, b2_x2) - torch.minimum(b1_x1, b2_x1)
    ch = torch.maximum(b1_y2, b2_y2) - torch.minimum(b1_y1, b2_y1)
    c2 = cw * cw + ch * ch + eps
    rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 + (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) * 0.25
    v = (4.0 / (math.pi * math.pi)) * (torch.atan(w2 / (h2 + eps)) - torch.atan(w1 / (h1 + eps))) ** 2
    with torch.no_grad():
        alpha = v / (v - iou + (1.0 + eps))
    return iou - (rho2 / c2 + alpha * v)


def distribution_focal_loss(pred_dist: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Distribution Focal Loss (Li et al., NeurIPS 2020).

    pred_dist: (N, 4, reg_max) logits
    target:    (N, 4) continuous distances in [0, reg_max - 1)
    Returns per-box mean DFL of shape (N,).
    """
    n, four, reg_max = pred_dist.shape
    pred_flat = pred_dist.reshape(-1, reg_max)
    target_flat = target.reshape(-1)
    tl = target_flat.long()
    tr = (tl + 1).clamp(max=reg_max - 1)
    wl = tr.to(pred_flat.dtype) - target_flat
    wr = 1.0 - wl
    loss_l = F.cross_entropy(pred_flat, tl, reduction="none") * wl
    loss_r = F.cross_entropy(pred_flat, tr, reduction="none") * wr
    return (loss_l + loss_r).reshape(n, four).mean(dim=-1)


class TaskAlignedAssigner(nn.Module):
    """Clean-room Task-Aligned Assigner (Feng et al., TOOD, ICCV 2021)."""

    def __init__(
        self,
        topk: int = 10,
        num_classes: int = 80,
        alpha: float = 0.5,
        beta: float = 6.0,
        eps: float = 1e-9,
    ):
        super().__init__()
        self.topk = topk
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    @torch.no_grad()
    def forward(
        self,
        pred_scores: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_px: torch.Tensor,
        gt_labels: torch.Tensor,
        gt_bboxes: torch.Tensor,
        mask_gt: torch.Tensor,
        valid_anchors: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assign ground-truth boxes to anchor points.

        Args:
            pred_scores:   (B, A, C) post-sigmoid predicted class probabilities
            pred_bboxes:   (B, A, 4) decoded predicted xyxy boxes in pixel coordinates
            anchor_px:     (A, 2) anchor center (x, y) in pixel coordinates
            gt_labels:     (B, M, 1) integer class indices in [0, C)
            gt_bboxes:     (B, M, 4) GT xyxy boxes in pixel coordinates
            mask_gt:       (B, M, 1) boolean mask for valid (non-padded) GT boxes
            valid_anchors: optional (B, A) boolean mask excluding ignored anchor sites

        Returns:
            target_labels: (B, A) long
            target_bboxes: (B, A, 4) float xyxy in pixel coordinates
            target_scores: (B, A, C) float soft classification targets
            fg_mask:       (B, A) bool foreground anchor mask
            target_gt_idx: (B, A) long index into M for each anchor
        """
        bs, num_anchors, _ = pred_scores.shape
        num_gt = gt_bboxes.shape[1]
        device = pred_scores.device

        if num_gt == 0:
            return (
                torch.full((bs, num_anchors), self.num_classes, dtype=torch.long, device=device),
                torch.zeros((bs, num_anchors, 4), dtype=torch.float32, device=device),
                torch.zeros((bs, num_anchors, self.num_classes), dtype=torch.float32, device=device),
                torch.zeros((bs, num_anchors), dtype=torch.bool, device=device),
                torch.zeros((bs, num_anchors), dtype=torch.long, device=device),
            )

        mask_gt_2d = mask_gt.squeeze(-1).bool()  # (B, M)
        # 1. Anchor centers strictly inside GT bounding boxes
        lt = anchor_px[None, None, :, :] - gt_bboxes[:, :, None, :2]  # (B, M, A, 2)
        rb = gt_bboxes[:, :, None, 2:] - anchor_px[None, None, :, :]  # (B, M, A, 2)
        in_gt = torch.cat((lt, rb), dim=-1).amin(dim=-1) > self.eps  # (B, M, A)
        in_gt = in_gt & mask_gt_2d[:, :, None]
        if valid_anchors is not None:
            in_gt = in_gt & valid_anchors[:, None, :]

        # 2. Pairwise IoU overlap & class alignment metric (TOOD Eq. 1) strictly on in-box candidates.
        # Uses standard IoU (always >= 0, strictly > 0 for any overlapping box — critical for high-aspect
        # 10:1..20:1 Braille strips where CIoU can be negative at initialization).
        overlaps = torch.zeros((bs, num_gt, num_anchors), dtype=torch.float32, device=device)
        bbox_scores = torch.zeros((bs, num_gt, num_anchors), dtype=torch.float32, device=device)
        if in_gt.any():
            b_idx, g_idx, a_idx = in_gt.nonzero(as_tuple=True)
            cand_gt = gt_bboxes[b_idx, g_idx].float()
            cand_pb = pred_bboxes[b_idx, a_idx].float()
            overlaps[b_idx, g_idx, a_idx] = bbox_iou(cand_gt, cand_pb, ciou=False).clamp_(min=0.0)
            cand_cls = gt_labels[b_idx, g_idx, 0].long().clamp_(0, self.num_classes - 1)
            bbox_scores[b_idx, g_idx, a_idx] = pred_scores[b_idx, a_idx, cand_cls].float()

        align_metric = bbox_scores.pow(self.alpha) * overlaps.pow(self.beta)

        # 3. Top-k candidates per GT
        k = min(self.topk, num_anchors)
        topk_metrics, topk_idxs = torch.topk(align_metric, k, dim=-1, largest=True)
        topk_valid = (topk_metrics.amax(dim=-1, keepdim=True) > self.eps).expand(-1, -1, k)
        topk_idxs = torch.where(topk_valid, topk_idxs, torch.zeros_like(topk_idxs))
        is_topk = torch.zeros((bs, num_gt, num_anchors), dtype=torch.bool, device=device)
        is_topk.scatter_(2, topk_idxs, topk_valid)
        mask_pos = is_topk & in_gt

        # 4. Resolve anchors matched to multiple GTs by highest overlap
        fg_counts = mask_pos.sum(dim=1)  # (B, A)
        if (fg_counts > 1).any():
            max_iou_gt = (overlaps * mask_pos.float()).argmax(dim=1)  # (B, A)
            one_hot_gt = F.one_hot(max_iou_gt, num_classes=num_gt).permute(0, 2, 1).bool()
            mask_pos = torch.where((fg_counts > 1)[:, None, :], one_hot_gt, mask_pos)

        fg_mask = mask_pos.any(dim=1)  # (B, A)
        target_gt_idx = mask_pos.float().argmax(dim=1)  # (B, A)

        # 5. Gather target labels & boxes
        batch_offsets = torch.arange(bs, device=device, dtype=torch.long)[:, None] * num_gt
        flat_gt_idx = (target_gt_idx + batch_offsets).reshape(-1)
        target_labels = gt_labels.long().reshape(-1)[flat_gt_idx].reshape(bs, num_anchors)
        target_bboxes = gt_bboxes.float().reshape(-1, 4)[flat_gt_idx].reshape(bs, num_anchors, 4)

        # 6. Soft normalized alignment scores (TOOD Eq. 2)
        masked_align = align_metric * mask_pos.float()
        max_align_per_gt = masked_align.amax(dim=-1, keepdim=True)
        max_iou_per_gt = (overlaps * mask_pos.float()).amax(dim=-1, keepdim=True)
        norm_align = (masked_align * max_iou_per_gt / (max_align_per_gt + self.eps)).amax(dim=1)  # (B, A)

        target_scores = torch.zeros((bs, num_anchors, self.num_classes), dtype=torch.float32, device=device)
        if fg_mask.any():
            fb, fa = fg_mask.nonzero(as_tuple=True)
            fc = target_labels[fb, fa].clamp_(0, self.num_classes - 1)
            target_scores[fb, fa, fc] = norm_align[fb, fa]

        if valid_anchors is not None:
            target_scores = target_scores * valid_anchors.unsqueeze(-1).float()
            fg_mask = fg_mask & valid_anchors

        return target_labels, target_bboxes, target_scores, fg_mask, target_gt_idx


def _pack_ground_truth(
    batch: dict[str, Any],
    batch_size: int,
    img_h: int,
    img_w: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Pack flat batch targets (`batch_idx`, `cls`, `bboxes` norm xywh) into padded (B, M, *) xyxy px."""
    b_idx = batch["batch_idx"].to(device=device, dtype=torch.long)
    cls = batch["cls"].to(device=device, dtype=torch.float32).reshape(-1, 1)
    bboxes = batch["bboxes"].to(device=device, dtype=torch.float32).reshape(-1, 4)

    if len(b_idx) == 0:
        return (
            torch.zeros((batch_size, 0, 1), dtype=torch.long, device=device),
            torch.zeros((batch_size, 0, 4), dtype=torch.float32, device=device),
            torch.zeros((batch_size, 0, 1), dtype=torch.bool, device=device),
            0,
        )

    counts = torch.bincount(b_idx, minlength=batch_size)
    max_gt = int(counts.max().item())
    gt_labels = torch.zeros((batch_size, max_gt, 1), dtype=torch.long, device=device)
    gt_bboxes = torch.zeros((batch_size, max_gt, 4), dtype=torch.float32, device=device)
    mask_gt = torch.zeros((batch_size, max_gt, 1), dtype=torch.bool, device=device)

    scale = torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32, device=device)
    xyxy_px = xywh2xyxy(bboxes * scale)
    for bi in range(batch_size):
        sel = b_idx == bi
        n_i = int(sel.sum().item())
        if n_i > 0:
            gt_labels[bi, :n_i] = cls[sel].long()
            gt_bboxes[bi, :n_i] = xyxy_px[sel]
            mask_gt[bi, :n_i] = True
    return gt_labels, gt_bboxes, mask_gt, max_gt


def _build_valid_anchor_mask(
    ignores: list[Any] | None,
    anchor_px: torch.Tensor,
    batch_size: int,
) -> torch.Tensor | None:
    """Build (B, A) boolean mask excluding anchor centers inside any ignore [x1, y1, x2, y2] rect."""
    if ignores is None:
        return None
    if len(ignores) != batch_size:
        raise ValueError(f"ignore batch size mismatch: expected {batch_size}, got {len(ignores)}")
    valid = torch.ones((batch_size, anchor_px.shape[0]), dtype=torch.bool, device=anchor_px.device)
    for bi, regions in enumerate(ignores):
        rects = torch.as_tensor(regions, device=anchor_px.device, dtype=torch.float32).reshape(-1, 4)
        if rects.numel() == 0:
            continue
        if not torch.isfinite(rects).all() or (rects[:, 2:] <= rects[:, :2]).any():
            raise ValueError("invalid ignore rectangle")
        for left, top, right, bottom in rects:
            inside = (
                (anchor_px[:, 0] >= left)
                & (anchor_px[:, 0] < right)
                & (anchor_px[:, 1] >= top)
                & (anchor_px[:, 1] < bottom)
            )
            valid[bi] &= ~inside
    return valid


class AnchorFreeDetectionLoss(nn.Module):
    """Clean-room TaskAlignedAssigner + CIoU + DFL + BCE detection loss.

    Compatible with `CleanYOLOX` raw multi-scale training outputs `(reg_feats, cls_feats)`
    and supports optional `batch["ignore"]` anchor-site exclusion masks.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        box_gain: float = 7.5,
        cls_gain: float = 0.5,
        dfl_gain: float = 1.5,
        topk: int = 10,
        alpha: float = 0.5,
        beta: float = 6.0,
        num_classes: int | None = None,
    ):
        super().__init__()
        head = model.head
        self.strides = tuple(int(s) for s in head.strides)
        self.reg_max = int(head.reg_max)
        self.nc = int(num_classes if num_classes is not None else head.nc)
        self.box_gain = float(box_gain)
        self.cls_gain = float(cls_gain)
        self.dfl_gain = float(dfl_gain) if self.reg_max > 1 else 0.0
        self.assigner = TaskAlignedAssigner(topk=topk, num_classes=self.nc, alpha=alpha, beta=beta)
        self.register_buffer("proj", torch.arange(self.reg_max, dtype=torch.float32), persistent=False)

    def _decode_reg(self, reg_raw: torch.Tensor) -> torch.Tensor:
        """Decode (B, A, 4 * reg_max) regression logits to (B, A, 4) positive LTRB distances."""
        if self.reg_max > 1:
            bs, num_anchors, _ = reg_raw.shape
            probs = F.softmax(reg_raw.float().view(bs, num_anchors, 4, self.reg_max), dim=-1)
            proj = self.proj.to(device=reg_raw.device, dtype=torch.float32)
            return torch.matmul(probs, proj)
        return F.softplus(reg_raw.float())

    def compute_with_assignment(
        self,
        reg_feats: list[torch.Tensor],
        cls_feats: list[torch.Tensor],
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, torch.Tensor, int]:
        """Compute per-component losses (unscaled by batch_size) plus assignment metadata."""
        device = reg_feats[0].device
        bs = reg_feats[0].shape[0]
        img_h = reg_feats[0].shape[-2] * self.strides[0]
        img_w = reg_feats[0].shape[-1] * self.strides[0]

        anchor_points, stride_tensor = make_anchors(reg_feats, self.strides, grid_cell_offset=0.5)
        anchor_points = anchor_points.float()
        stride_tensor = stride_tensor.float()
        anchor_px = anchor_points * stride_tensor  # (A, 2)

        # Flatten multi-scale maps to (B, A, C)
        pred_reg_raw = torch.cat(
            [f.flatten(2).transpose(1, 2) for f in reg_feats], dim=1
        ).float()  # (B, A, 4 * reg_max)
        pred_cls_logits = torch.cat(
            [f.flatten(2).transpose(1, 2) for f in cls_feats], dim=1
        ).float()  # (B, A, nc)

        pred_ltrb = self._decode_reg(pred_reg_raw)  # (B, A, 4) in stride units
        pred_bboxes_stride = dist2bbox(pred_ltrb, anchor_points.unsqueeze(0), xywh=False)
        pred_bboxes_px = pred_bboxes_stride * stride_tensor.unsqueeze(0)

        gt_labels, gt_bboxes, mask_gt, max_gt = _pack_ground_truth(batch, bs, img_h, img_w, device)
        valid_anchors = _build_valid_anchor_mask(batch.get("ignore"), anchor_px, bs)

        _, target_bboxes_px, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_cls_logits.detach().sigmoid(),
            pred_bboxes_px.detach(),
            anchor_px,
            gt_labels,
            gt_bboxes,
            mask_gt,
            valid_anchors=valid_anchors,
        )

        target_scores_sum = target_scores.sum().clamp(min=1.0)

        # 1. Classification BCE loss (all non-ignored anchors)
        bce = F.binary_cross_entropy_with_logits(pred_cls_logits, target_scores, reduction="none")
        if valid_anchors is not None:
            bce = bce * valid_anchors.unsqueeze(-1).float()
        loss_cls = bce.sum() / target_scores_sum

        # 2. Box CIoU + DFL loss (foreground anchors only)
        if fg_mask.any():
            weight = target_scores.sum(dim=-1)[fg_mask]  # (N_fg,)
            target_bboxes_stride = target_bboxes_px / stride_tensor.unsqueeze(0)
            ciou = bbox_iou(pred_bboxes_stride[fg_mask], target_bboxes_stride[fg_mask], ciou=True)
            loss_box = ((1.0 - ciou) * weight).sum() / target_scores_sum

            if self.reg_max > 1:
                anchors_exp = anchor_points.unsqueeze(0).expand(bs, -1, -1)
                target_ltrb = bbox2dist(anchors_exp[fg_mask], target_bboxes_stride[fg_mask], self.reg_max)
                fg_dist = pred_reg_raw[fg_mask].view(-1, 4, self.reg_max)
                loss_dfl = (distribution_focal_loss(fg_dist, target_ltrb) * weight).sum() / target_scores_sum
            else:
                loss_dfl = pred_reg_raw.sum() * 0.0
        else:
            loss_box = pred_reg_raw.sum() * 0.0
            loss_dfl = pred_reg_raw.sum() * 0.0

        loss_vec = torch.stack((
            loss_box * self.box_gain,
            loss_cls * self.cls_gain,
            loss_dfl * self.dfl_gain,
        ))
        items = {
            "box_loss": loss_vec[0].detach(),
            "cls_loss": loss_vec[1].detach(),
            "dfl_loss": loss_vec[2].detach(),
            "box": loss_vec[0].detach(),
            "cls": loss_vec[1].detach(),
            "dfl": loss_vec[2].detach(),
        }
        return loss_vec, items, fg_mask, target_gt_idx, max_gt

    def forward(
        self,
        preds: tuple[list[torch.Tensor], list[torch.Tensor]],
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute detection loss vector scaled by batch size."""
        reg_feats, cls_feats = preds
        bs = reg_feats[0].shape[0]
        loss_vec, items, _, _, _ = self.compute_with_assignment(reg_feats, cls_feats, batch)
        return loss_vec * bs, items


class CleanFactorizedDetectionLoss(nn.Module):
    """Clean-room factorized Braille cell detector loss: 1-class cell_obj + 6 dot sigmoids.

    Channel 0 of `cls_feats` is supervised via `AnchorFreeDetectionLoss(nc=1)` for
    cell presence & box regression; channels 1..6 (`dot_1..dot_6`) receive
    `binary_cross_entropy_with_logits` strictly on assigned foreground anchors.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        bit_weight: float = 2.0,
        box_gain: float = 7.5,
        cls_gain: float = 0.5,
        dfl_gain: float = 1.5,
        topk: int = 10,
    ):
        super().__init__()
        if int(model.head.nc) != 7:
            raise ValueError(f"CleanFactorizedDetectionLoss requires head.nc == 7, got {model.head.nc}")
        self.bit_weight = float(bit_weight)
        self.det_loss = AnchorFreeDetectionLoss(
            model,
            box_gain=box_gain,
            cls_gain=cls_gain,
            dfl_gain=dfl_gain,
            topk=topk,
            num_classes=1,
        )

    def forward(
        self,
        preds: tuple[list[torch.Tensor], list[torch.Tensor]],
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        reg_feats, cls_feats = preds
        bs = reg_feats[0].shape[0]
        device = reg_feats[0].device

        obj_feats = [f[:, 0:1, :, :] for f in cls_feats]
        bit_logits = torch.cat(
            [f[:, 1:7, :, :].flatten(2).transpose(1, 2) for f in cls_feats], dim=1
        ).float()  # (B, A, 6)

        det_vec, det_items, fg_mask, target_gt_idx, max_gt = self.det_loss.compute_with_assignment(
            reg_feats, obj_feats, batch
        )

        b_idx = batch["batch_idx"].to(device=device, dtype=torch.long)
        gt_bits_flat = batch["bits"].to(device=device, dtype=torch.float32)  # (N_gt, 6)
        if fg_mask.any() and len(gt_bits_flat) > 0 and max_gt > 0:
            gt_bits_pad = torch.zeros((bs, max_gt, 6), device=device, dtype=torch.float32)
            for bi in range(bs):
                sel = b_idx == bi
                n_i = int(sel.sum().item())
                if n_i > 0:
                    gt_bits_pad[bi, :n_i] = gt_bits_flat[sel]
            matched_bits = gt_bits_pad.gather(
                1, target_gt_idx.clamp(max=max_gt - 1).unsqueeze(-1).expand(-1, -1, 6)
            )
            pred_fg_bits = bit_logits[fg_mask]
            targ_fg_bits = matched_bits[fg_mask]
            bit_l = F.binary_cross_entropy_with_logits(pred_fg_bits, targ_fg_bits)
        else:
            bit_l = bit_logits.sum() * 0.0

        total_vec = torch.cat((det_vec, (self.bit_weight * bit_l).unsqueeze(0))) * bs
        items = {**det_items, "bit_loss": bit_l.detach()}
        return total_vec, items

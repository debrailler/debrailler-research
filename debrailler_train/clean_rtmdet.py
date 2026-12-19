"""Clean-room RTMDet-s (`CSPNeXt-s` + `CSPNeXtPAFPN` + decoupled anchor-free head).

Architecture based on OpenMMLab MMDetection RTMDet (Apache License 2.0):
  https://github.com/open-mmlab/mmdetection
Implemented cleanly in standalone PyTorch with zero `ultralytics` and zero
`mmdet`/`mmengine` runtime dependencies.

Key properties for Debrailler Stage-1 natural-scene Braille region detection:
  - Overlapping 3x3 stride-2 stem (3 stacked 3x3 convs — no Focus 2x2 aliasing)
  - 5x5 depthwise separable convolutions + Hardsigmoid channel attention
  - Pure Conv2d + BatchNorm2d + SiLU / Hardsigmoid (100% ANE FP16 native)
  - Official Apache-2.0 COCO weights (`44.6%` COCO AP, `~8.9M` params, `~17 MiB` FP16)
  - Exact Core ML / eval output contract: `(B, 4 + nc, A)` with pixel `xywh` +
    post-sigmoid probabilities (`A = 18900` @ 960, `33600` @ 1280).
"""

from __future__ import annotations

import hashlib
import math
import pickle
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from debrailler_train.clean_yolox import DFLProject

RTMDET_S_COCO_SHA256 = "387a891e157cf0ab57d76b3ffc17bf77247089d672532427930b3140f9e789d6"
# Official RTMDet COCO BGR [0, 255] normalization converted to RGB [0, 1].
_RGB_MEAN = (123.675 / 255.0, 116.28 / 255.0, 103.53 / 255.0)
_RGB_STD = (58.395 / 255.0, 57.12 / 255.0, 57.375 / 255.0)


class _MMEngineStubUnpickler(pickle.Unpickler):
    """Safely ignore mmengine metadata classes when loading official OpenMMLab .pth checkpoints."""

    def find_class(self, module: str, name: str) -> Any:
        if module.startswith("mmengine"):
            return type(
                name,
                (),
                {"__init__": lambda self, *a, **kw: None, "__setstate__": lambda self, s: None},
            )
        return super().find_class(module, name)


class _StubPickleModule:
    Unpickler = _MMEngineStubUnpickler

    @staticmethod
    def load(file_obj: Any, **kwargs: Any) -> Any:
        return _MMEngineStubUnpickler(file_obj, **kwargs).load()


class ConvBNAct(nn.Module):
    """Conv2d + BatchNorm2d (eps=1e-5, momentum=0.03) + SiLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int | None = None,
        groups: int = 1,
    ):
        super().__init__()
        if padding is None:
            padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.03)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DepthwiseSeparableConv(nn.Module):
    """Depthwise kx k ConvBNAct followed by 1x1 pointwise ConvBNAct."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5):
        super().__init__()
        self.depthwise_conv = ConvBNAct(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=(kernel_size - 1) // 2,
            groups=in_channels,
        )
        self.pointwise_conv = ConvBNAct(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise_conv(self.depthwise_conv(x))


class ChannelAttention(nn.Module):
    """Global average pooling + 1x1 conv + Hardsigmoid channel attention (ANE-native)."""

    def __init__(self, channels: int):
        super().__init__()
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.act = nn.Hardsigmoid(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.global_avgpool(x)
        out = self.fc(out)
        out = self.act(out)
        return x * out


class CSPNeXtBlock(nn.Module):
    """CSPNeXt residual block: 3x3 conv + 5x5 depthwise separable conv."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        add_identity: bool = True,
        kernel_size: int = 5,
    ):
        super().__init__()
        self.conv1 = ConvBNAct(in_channels, out_channels, kernel_size=3, stride=1)
        self.conv2 = DepthwiseSeparableConv(out_channels, out_channels, kernel_size=kernel_size)
        self.add_identity = bool(add_identity and in_channels == out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.conv1(x))
        return x + out if self.add_identity else out


class CSPNeXtLayer(nn.Module):
    """Cross-Stage Partial layer with CSPNeXt blocks and optional channel attention."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        num_blocks: int = 1,
        add_identity: bool = True,
        channel_attention: bool = True,
        expand_ratio: float = 0.5,
    ):
        super().__init__()
        mid_channels = int(out_channels * expand_ratio)
        self.main_conv = ConvBNAct(in_channels, mid_channels, kernel_size=1)
        self.short_conv = ConvBNAct(in_channels, mid_channels, kernel_size=1)
        self.final_conv = ConvBNAct(2 * mid_channels, out_channels, kernel_size=1)
        self.blocks = nn.Sequential(
            *(CSPNeXtBlock(mid_channels, mid_channels, add_identity=add_identity) for _ in range(num_blocks))
        )
        self.attention = ChannelAttention(2 * mid_channels) if channel_attention else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_short = self.short_conv(x)
        x_main = self.blocks(self.main_conv(x))
        x_final = torch.cat((x_main, x_short), dim=1)
        if self.attention is not None:
            x_final = self.attention(x_final)
        return self.final_conv(x_final)


class SPPBottleneck(nn.Module):
    """Spatial Pyramid Pooling bottleneck (kernels 5, 9, 13).

    For the default `(5, 9, 13)` pyramid, uses chained `5x5` MaxPool2d calls
    (mathematically bit-identical to parallel 5/9/13 MaxPool2d because MaxPool2d
    pads with -inf) so 100% of ops stay on Apple Neural Engine without CPU fallback.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_sizes: tuple[int, ...] = (5, 9, 13)):
        super().__init__()
        mid_channels = in_channels // 2
        self.conv1 = ConvBNAct(in_channels, mid_channels, kernel_size=1)
        self.chained_5x5 = tuple(kernel_sizes) == (5, 9, 13)
        if self.chained_5x5:
            self.pool = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        else:
            self.poolings = nn.ModuleList(
                [nn.MaxPool2d(kernel_size=ks, stride=1, padding=ks // 2) for ks in kernel_sizes]
            )
        self.conv2 = ConvBNAct(mid_channels * (len(kernel_sizes) + 1), out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        if self.chained_5x5:
            p1 = self.pool(x)
            p2 = self.pool(p1)
            p3 = self.pool(p2)
            x = torch.cat((x, p1, p2, p3), dim=1)
        else:
            x = torch.cat([x] + [pool(x) for pool in self.poolings], dim=1)
        return self.conv2(x)


class CSPNeXtBackbone(nn.Module):
    """CSPNeXt-s backbone (deepen_factor=0.33, widen_factor=0.50, P5)."""

    def __init__(self, deepen_factor: float = 0.33, widen_factor: float = 0.50):
        super().__init__()
        self.register_buffer("rgb_mean", torch.tensor(_RGB_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor(_RGB_STD, dtype=torch.float32).view(1, 3, 1, 1))

        c_stem = int(64 * widen_factor)  # 32
        self.stem = nn.Sequential(
            ConvBNAct(3, c_stem // 2, kernel_size=3, stride=2),
            ConvBNAct(c_stem // 2, c_stem // 2, kernel_size=3, stride=1),
            ConvBNAct(c_stem // 2, c_stem, kernel_size=3, stride=1),
        )

        # P5 arch: [in_c, out_c, num_blocks, add_identity, use_spp]
        arch = (
            (64, 128, 3, True, False),
            (128, 256, 6, True, False),
            (256, 512, 6, True, False),
            (512, 1024, 3, False, True),
        )
        stages: list[nn.Sequential] = []
        for in_c, out_c, n_blk, add_id, use_spp in arch:
            ic = int(in_c * widen_factor)
            oc = int(out_c * widen_factor)
            nb = max(round(n_blk * deepen_factor), 1)
            layers: list[nn.Module] = [ConvBNAct(ic, oc, kernel_size=3, stride=2)]
            if use_spp:
                layers.append(SPPBottleneck(oc, oc))
            layers.append(CSPNeXtLayer(oc, oc, num_blocks=nb, add_identity=add_id, channel_attention=True))
            stages.append(nn.Sequential(*layers))

        self.stage1, self.stage2, self.stage3, self.stage4 = stages

    def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = (rgb - self.rgb_mean) / self.rgb_std
        x = self.stem(x)
        x = self.stage1(x)
        s2 = self.stage2(x)  # stride 8, 128 ch
        s3 = self.stage3(s2)  # stride 16, 256 ch
        s4 = self.stage4(s3)  # stride 32, 512 ch
        return s2, s3, s4


class CSPNeXtPAFPN(nn.Module):
    """CSPNeXt Path Aggregation FPN neck (strides 8, 16, 32 -> 128 ch each)."""

    def __init__(
        self,
        in_channels: tuple[int, int, int] = (128, 256, 512),
        out_channels: int = 128,
        num_csp_blocks: int = 1,
    ):
        super().__init__()
        self.in_channels = tuple(in_channels)
        self.out_channels = int(out_channels)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        # Top-down path (from deepest to shallowest)
        self.reduce_layers = nn.ModuleList()
        self.top_down_blocks = nn.ModuleList()
        for idx in range(len(in_channels) - 1, 0, -1):
            self.reduce_layers.append(ConvBNAct(in_channels[idx], in_channels[idx - 1], kernel_size=1))
            self.top_down_blocks.append(
                CSPNeXtLayer(
                    in_channels[idx - 1] * 2,
                    in_channels[idx - 1],
                    num_blocks=num_csp_blocks,
                    add_identity=False,
                    channel_attention=False,
                )
            )

        # Bottom-up path
        self.downsamples = nn.ModuleList()
        self.bottom_up_blocks = nn.ModuleList()
        for idx in range(len(in_channels) - 1):
            self.downsamples.append(ConvBNAct(in_channels[idx], in_channels[idx], kernel_size=3, stride=2))
            self.bottom_up_blocks.append(
                CSPNeXtLayer(
                    in_channels[idx] * 2,
                    in_channels[idx + 1],
                    num_blocks=num_csp_blocks,
                    add_identity=False,
                    channel_attention=False,
                )
            )

        self.out_convs = nn.ModuleList(
            [ConvBNAct(c, out_channels, kernel_size=3, stride=1) for c in in_channels]
        )

    def forward(self, inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Top-down
        inner_outs = [inputs[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_high = inner_outs[0]
            feat_low = inputs[idx - 1]
            feat_high = self.reduce_layers[len(self.in_channels) - 1 - idx](feat_high)
            inner_outs[0] = feat_high
            upsample_feat = self.upsample(feat_high)
            inner_out = self.top_down_blocks[len(self.in_channels) - 1 - idx](
                torch.cat((upsample_feat, feat_low), dim=1)
            )
            inner_outs.insert(0, inner_out)

        # Bottom-up
        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_high = inner_outs[idx + 1]
            downsample_feat = self.downsamples[idx](feat_low)
            out = self.bottom_up_blocks[idx](torch.cat((downsample_feat, feat_high), dim=1))
            outs.append(out)

        return tuple(conv(o) for conv, o in zip(self.out_convs, outs))  # type: ignore[return-value]


class CleanRTMDetHead(nn.Module):
    """RTMDet SepBN decoupled head with shared conv weights and per-stride BNs.

    Supports both `reg_max=16` (DFL + CIoU via `AnchorFreeDetectionLoss`) and
    `reg_max=1` (direct positive LTRB regression).
    """

    def __init__(
        self,
        nc: int = 1,
        in_channels: int = 128,
        feat_channels: int = 128,
        stacked_convs: int = 2,
        strides: tuple[int, int, int] = (8, 16, 32),
        reg_max: int = 16,
        share_conv: bool = True,
        factorized_bits: bool | None = None,
    ):
        super().__init__()
        self.nc = int(nc)
        self.strides = tuple(int(s) for s in strides)
        self.reg_max = int(reg_max)
        self.share_conv = bool(share_conv)
        self.export = False
        self.dynamic = False
        self._cached_shape: tuple[tuple[int, int], ...] | None = None
        self._anchors: torch.Tensor | None = None
        self._stride_tensor: torch.Tensor | None = None

        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()

        for _ in self.strides:
            cls_tower = nn.ModuleList()
            reg_tower = nn.ModuleList()
            for i in range(stacked_convs):
                chn = in_channels if i == 0 else feat_channels
                cls_tower.append(ConvBNAct(chn, feat_channels, kernel_size=3, stride=1))
                reg_tower.append(ConvBNAct(chn, feat_channels, kernel_size=3, stride=1))
            self.cls_convs.append(cls_tower)
            self.reg_convs.append(reg_tower)
            self.cls_preds.append(nn.Conv2d(feat_channels, self.nc, kernel_size=1))
            self.reg_preds.append(nn.Conv2d(feat_channels, 4 * self.reg_max, kernel_size=1))

        if self.share_conv:
            for lvl in range(1, len(self.strides)):
                for i in range(stacked_convs):
                    self.cls_convs[lvl][i].conv = self.cls_convs[0][i].conv
                    self.reg_convs[lvl][i].conv = self.reg_convs[0][i].conv

        self.dfl = DFLProject(self.reg_max) if self.reg_max > 1 else None
        is_factorized = (self.nc == 7) if factorized_bits is None else bool(factorized_bits)
        self._init_biases(factorized_bits=is_factorized)

    def _init_biases(self, *, factorized_bits: bool) -> None:
        eff_nc = 1 if factorized_bits else max(1, self.nc)
        for stride, cls_pred, reg_pred in zip(self.strides, self.cls_preds, self.reg_preds):
            nn.init.normal_(cls_pred.weight, mean=0.0, std=0.01)
            nn.init.normal_(reg_pred.weight, mean=0.0, std=0.01)
            bias_val = math.log(5.0 / (eff_nc * (640.0 / float(stride)) ** 2))
            nn.init.constant_(cls_pred.bias, bias_val)
            if factorized_bits and self.nc > 1:
                nn.init.constant_(cls_pred.bias[1:], 0.0)
            nn.init.constant_(reg_pred.bias, 1.0)

    def _build_anchors(self, feats: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        anchors_list: list[torch.Tensor] = []
        strides_list: list[torch.Tensor] = []
        dtype = feats[0].dtype
        device = feats[0].device
        for feat, stride in zip(feats, self.strides):
            h, w = feat.shape[2], feat.shape[3]
            sx = torch.arange(w, device=device, dtype=dtype) + 0.5
            sy = torch.arange(h, device=device, dtype=dtype) + 0.5
            gy, gx = torch.meshgrid(sy, sx, indexing="ij")
            grid = torch.stack((gx, gy), dim=0).reshape(1, 2, -1)
            st = torch.full((1, 1, grid.shape[2]), float(stride), device=device, dtype=dtype)
            anchors_list.append(grid)
            strides_list.append(st)
        return torch.cat(anchors_list, dim=2), torch.cat(strides_list, dim=2)

    def _get_anchors(self, feats: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.dynamic or torch.jit.is_tracing():
            return self._build_anchors(feats)
        shapes = tuple((int(f.shape[2]), int(f.shape[3])) for f in feats)
        if (
            self._anchors is None
            or self._stride_tensor is None
            or self._cached_shape != shapes
            or self._anchors.device != feats[0].device
            or self._anchors.dtype != feats[0].dtype
        ):
            self._anchors, self._stride_tensor = self._build_anchors(feats)
            self._cached_shape = shapes
        return self._anchors, self._stride_tensor

    def decode(self, reg_feats: list[torch.Tensor], cls_feats: list[torch.Tensor]) -> torch.Tensor:
        b = reg_feats[0].shape[0]
        reg_cat = torch.cat([f.reshape(b, 4 * self.reg_max, -1) for f in reg_feats], dim=2)
        cls_cat = torch.cat([f.reshape(b, self.nc, -1) for f in cls_feats], dim=2)
        ltrb = self.dfl(reg_cat) if self.dfl is not None else F.softplus(reg_cat)
        anchors, strides = self._build_anchors(reg_feats) if self.dynamic else self._get_anchors(reg_feats)
        lt = ltrb[:, :2, :]
        rb = ltrb[:, 2:, :]
        x1y1 = anchors - lt
        x2y2 = anchors + rb
        cxy = (x1y1 + x2y2) * 0.5
        wh = x2y2 - x1y1
        boxes = torch.cat((cxy, wh), dim=1) * strides
        probs = torch.sigmoid(cls_cat)
        return torch.cat((boxes, probs), dim=1)

    def forward(
        self, feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> torch.Tensor | tuple[list[torch.Tensor], list[torch.Tensor]] | tuple[torch.Tensor, tuple[list[torch.Tensor], list[torch.Tensor]]]:
        reg_feats: list[torch.Tensor] = []
        cls_feats: list[torch.Tensor] = []
        for feat, cls_tower, reg_tower, cls_pred, reg_pred in zip(
            feats, self.cls_convs, self.reg_convs, self.cls_preds, self.reg_preds
        ):
            cf = feat
            for layer in cls_tower:
                cf = layer(cf)
            rf = feat
            for layer in reg_tower:
                rf = layer(rf)
            cls_feats.append(cls_pred(cf))
            reg_feats.append(reg_pred(rf))

        raw = (reg_feats, cls_feats)
        if self.export:
            return self.decode(reg_feats, cls_feats)
        if self.training:
            return raw
        return self.decode(reg_feats, cls_feats), raw


class CleanRTMDetS(nn.Module):
    """Clean-room RTMDet-s detector (Apache-2.0 OpenMMLab lineage, zero Ultralytics)."""

    def __init__(
        self,
        nc: int = 1,
        *,
        reg_max: int = 16,
        share_conv: bool = True,
        factorized_bits: bool | None = None,
    ):
        super().__init__()
        self.nc = int(nc)
        self.reg_max = int(reg_max)
        self.backbone = CSPNeXtBackbone(deepen_factor=0.33, widen_factor=0.50)
        self.neck = CSPNeXtPAFPN(in_channels=(128, 256, 512), out_channels=128, num_csp_blocks=1)
        self.head = CleanRTMDetHead(
            nc=nc,
            in_channels=128,
            feat_channels=128,
            stacked_convs=2,
            strides=(8, 16, 32),
            reg_max=reg_max,
            share_conv=share_conv,
            factorized_bits=factorized_bits,
        )

    @property
    def export(self) -> bool:
        return self.head.export

    @export.setter
    def export(self, value: bool) -> None:
        self.head.export = bool(value)

    @property
    def dynamic(self) -> bool:
        return self.head.dynamic

    @dynamic.setter
    def dynamic(self, value: bool) -> None:
        self.head.dynamic = bool(value)

    def forward(self, x: torch.Tensor) -> Any:
        feats = self.neck(self.backbone(x))
        return self.head(feats)

    def load_rtmdet_coco(
        self,
        weights_path: Path | str,
        *,
        expected_sha256: str | None = RTMDET_S_COCO_SHA256,
        use_ema: bool = True,
        min_matched: int = 490,
    ) -> tuple[int, int]:
        """Load verified Apache-2.0 official OpenMMLab `rtmdet_s_8xb32-300e_coco.pth` weights.

        Permutes `backbone.stem.0.conv.weight` BGR -> RGB so `[0, 1]` RGB inputs match
        official `[0, 255]` BGR COCO feature activations to machine precision.
        """
        path = Path(weights_path)
        if expected_sha256 is not None:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != expected_sha256:
                raise ValueError(f"RTMDet-s COCO weight SHA-256 mismatch at {path}: {digest}")
        ckpt = torch.load(path, map_location="cpu", weights_only=False, pickle_module=_StubPickleModule)
        if use_ema and isinstance(ckpt.get("ema_state_dict"), dict):
            raw_src = {
                k[len("module.") :]: v
                for k, v in ckpt["ema_state_dict"].items()
                if k.startswith("module.")
            }
        else:
            raw_src = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

        dst = self.state_dict()
        matched: dict[str, torch.Tensor] = {}
        for k, v in raw_src.items():
            # Map OpenMMLab `bbox_head.cls_convs/reg_convs` -> `head.cls_convs/reg_convs`
            dst_k = "head." + k[len("bbox_head.") :] if k.startswith("bbox_head.") else k
            if dst_k in dst and tuple(v.shape) == tuple(dst[dst_k].shape):
                if dst_k == "backbone.stem.0.conv.weight":
                    v = v[:, [2, 1, 0], :, :].clone()
                matched[dst_k] = v

        if len(matched) < min_matched:
            raise RuntimeError(
                f"Expected >={min_matched} matching tensors from {path}, got {len(matched)}/{len(dst)}"
            )
        dst.update(matched)
        self.load_state_dict(dst, strict=True)
        return len(matched), len(dst)

    def load_matching_tensors(
        self,
        weights_path: Path | str,
        *,
        min_matched: int = 400,
    ) -> tuple[int, int]:
        """Transfer all shape-matching tensors from a clean Braille-pretrained `CleanRTMDetS` checkpoint."""
        path = Path(weights_path)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        src = ckpt.get("ema") or ckpt.get("model") or ckpt
        dst = self.state_dict()
        matched = {k: v for k, v in src.items() if k in dst and tuple(v.shape) == tuple(dst[k].shape)}
        if len(matched) < min_matched:
            raise RuntimeError(
                f"Expected >={min_matched} matching CleanRTMDetS tensors from {path}, got {len(matched)}/{len(dst)}"
            )
        dst.update(matched)
        self.load_state_dict(dst, strict=True)
        return len(matched), len(dst)

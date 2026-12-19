"""Clean-room YOLOX-s (`CSPDarknet-s` + `PAFPN` + decoupled anchor-free head).

Architecture based on Megvii-BaseDetection/YOLOX (Apache License 2.0):
  https://github.com/Megvii-BaseDetection/YOLOX
Implemented cleanly in standalone PyTorch with zero `ultralytics` imports.

Supports all three detector roles in Debrailler:
  - `clean-light-v1` (nc=63): public Braille cell pretraining (1024x1024)
  - `stage1`         (nc=1):  natural-scene Braille region detector (960 / 1280)
  - `factorized`     (nc=7):  Stage-2 cell_obj + 6 independent dot sigmoids (256x640)

Core ML / eval output contract (post-sigmoid probabilities, pixel xywh):
  `(B, 4 + nc, A)` where `A = sum((H // s) * (W // s) for s in (8, 16, 32))`.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

YOLOX_S_COCO_SHA256 = "f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30"
# Permutes BGR -> RGB inside each of the four Focus 2x2 sub-patches: [tl, bl, tr, br].
_FOCUS_BGR_TO_RGB = [2, 1, 0, 5, 4, 3, 8, 7, 6, 11, 10, 9]


class BaseConv(nn.Module):
    """Conv2d + BatchNorm2d (eps=1e-3, momentum=0.03) + SiLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        ksize: int,
        stride: int,
        groups: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        pad = (ksize - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=ksize,
            stride=stride,
            padding=pad,
            groups=groups,
            bias=bias,
        )
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class Focus(nn.Module):
    """Space-to-depth 2x2 patch concatenation followed by a BaseConv stem.

    External contract is RGB float32 in [0, 1]. `input_scale=255.0` aligns
    activations with official Apache-2.0 Megvii COCO `yolox_s.pth` statistics
    (with stem conv weights permuted BGR->RGB upon loading) while keeping the
    public input tensor contract strictly RGB [0, 1].
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        ksize: int = 1,
        stride: int = 1,
        input_scale: float = 255.0,
    ):
        super().__init__()
        self.input_scale = float(input_scale)
        self.conv = BaseConv(in_channels * 4, out_channels, ksize, stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_scale != 1.0:
            x = x * self.input_scale
        patch_top_left = x[..., ::2, ::2]
        patch_top_right = x[..., ::2, 1::2]
        patch_bot_left = x[..., 1::2, ::2]
        patch_bot_right = x[..., 1::2, 1::2]
        x = torch.cat((patch_top_left, patch_bot_left, patch_top_right, patch_bot_right), dim=1)
        return self.conv(x)


class Bottleneck(nn.Module):
    """Standard CSPDarknet 1x1 -> 3x3 residual bottleneck."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        shortcut: bool = True,
        expansion: float = 0.5,
    ):
        super().__init__()
        hidden = int(out_channels * expansion)
        self.conv1 = BaseConv(in_channels, hidden, 1, stride=1)
        self.conv2 = BaseConv(hidden, out_channels, 3, stride=1)
        self.use_add = shortcut and in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv2(self.conv1(x))
        return x + y if self.use_add else y


class CSPLayer(nn.Module):
    """Cross-Stage Partial bottleneck stage (C3 in Megvii YOLOX)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n: int = 1,
        shortcut: bool = True,
        expansion: float = 0.5,
    ):
        super().__init__()
        hidden = int(out_channels * expansion)
        self.conv1 = BaseConv(in_channels, hidden, 1, stride=1)
        self.conv2 = BaseConv(in_channels, hidden, 1, stride=1)
        self.conv3 = BaseConv(2 * hidden, out_channels, 1, stride=1)
        self.m = nn.Sequential(*(Bottleneck(hidden, hidden, shortcut=shortcut, expansion=1.0) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_1 = self.m(self.conv1(x))
        x_2 = self.conv2(x)
        return self.conv3(torch.cat((x_1, x_2), dim=1))


class SPPBottleneck(nn.Module):
    """Spatial Pyramid Pooling bottleneck (kernels 5, 9, 13)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: tuple[int, ...] = (5, 9, 13),
    ):
        super().__init__()
        hidden = in_channels // 2
        self.conv1 = BaseConv(in_channels, hidden, 1, stride=1)
        self.m = nn.ModuleList(
            [nn.MaxPool2d(kernel_size=ks, stride=1, padding=ks // 2) for ks in kernel_sizes]
        )
        self.conv2 = BaseConv(hidden * (len(kernel_sizes) + 1), out_channels, 1, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = torch.cat([x] + [pool(x) for pool in self.m], dim=1)
        return self.conv2(x)


class CSPDarknet(nn.Module):
    """Megvii YOLOX CSPDarknet backbone (s-variant: dep_mul=0.33, wid_mul=0.50)."""

    def __init__(
        self,
        dep_mul: float = 0.33,
        wid_mul: float = 0.50,
        out_features: tuple[str, ...] = ("dark3", "dark4", "dark5"),
        input_scale: float = 255.0,
    ):
        super().__init__()
        self.out_features = tuple(out_features)
        base_channels = int(wid_mul * 64)  # 32 for YOLOX-s
        base_depth = max(round(dep_mul * 3), 1)  # 1 for YOLOX-s

        self.stem = Focus(3, base_channels, ksize=3, input_scale=input_scale)
        self.dark2 = nn.Sequential(
            BaseConv(base_channels, base_channels * 2, 3, 2),
            CSPLayer(base_channels * 2, base_channels * 2, n=base_depth),
        )
        self.dark3 = nn.Sequential(
            BaseConv(base_channels * 2, base_channels * 4, 3, 2),
            CSPLayer(base_channels * 4, base_channels * 4, n=base_depth * 3),
        )
        self.dark4 = nn.Sequential(
            BaseConv(base_channels * 4, base_channels * 8, 3, 2),
            CSPLayer(base_channels * 8, base_channels * 8, n=base_depth * 3),
        )
        self.dark5 = nn.Sequential(
            BaseConv(base_channels * 8, base_channels * 16, 3, 2),
            SPPBottleneck(base_channels * 16, base_channels * 16),
            CSPLayer(base_channels * 16, base_channels * 16, n=base_depth, shortcut=False),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs: dict[str, torch.Tensor] = {}
        x = self.stem(x)
        if "stem" in self.out_features:
            outputs["stem"] = x
        x = self.dark2(x)
        if "dark2" in self.out_features:
            outputs["dark2"] = x
        x = self.dark3(x)
        if "dark3" in self.out_features:
            outputs["dark3"] = x
        x = self.dark4(x)
        if "dark4" in self.out_features:
            outputs["dark4"] = x
        x = self.dark5(x)
        if "dark5" in self.out_features:
            outputs["dark5"] = x
        return outputs


class YOLOPAFPN(nn.Module):
    """Megvii YOLOX Path Aggregation FPN neck (strides 8, 16, 32)."""

    def __init__(
        self,
        depth: float = 0.33,
        width: float = 0.50,
        in_features: tuple[str, ...] = ("dark3", "dark4", "dark5"),
        in_channels: tuple[int, int, int] = (256, 512, 1024),
        input_scale: float = 255.0,
    ):
        super().__init__()
        self.backbone = CSPDarknet(depth, width, out_features=in_features, input_scale=input_scale)
        self.in_features = tuple(in_features)
        self.in_channels = tuple(in_channels)
        c3, c4, c5 = (int(c * width) for c in in_channels)
        n = max(round(3 * depth), 1)

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.lateral_conv0 = BaseConv(c5, c4, 1, 1)
        self.C3_p4 = CSPLayer(2 * c4, c4, n=n, shortcut=False)

        self.reduce_conv1 = BaseConv(c4, c3, 1, 1)
        self.C3_p3 = CSPLayer(2 * c3, c3, n=n, shortcut=False)

        self.bu_conv2 = BaseConv(c3, c3, 3, 2)
        self.C3_n3 = CSPLayer(2 * c3, c4, n=n, shortcut=False)

        self.bu_conv1 = BaseConv(c4, c4, 3, 2)
        self.C3_n4 = CSPLayer(2 * c4, c5, n=n, shortcut=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats = self.backbone(x)
        x2, x1, x0 = (feats[f] for f in self.in_features)  # strides 8, 16, 32

        fpn_out0 = self.lateral_conv0(x0)  # stride 32 -> c4
        f_out0 = self.upsample(fpn_out0)
        f_out0 = torch.cat((f_out0, x1), dim=1)
        f_out0 = self.C3_p4(f_out0)  # stride 16 -> c4

        fpn_out1 = self.reduce_conv1(f_out0)  # stride 16 -> c3
        f_out1 = self.upsample(fpn_out1)
        f_out1 = torch.cat((f_out1, x2), dim=1)
        pan_out2 = self.C3_p3(f_out1)  # stride 8 -> c3

        p_out1 = self.bu_conv2(pan_out2)
        p_out1 = torch.cat((p_out1, fpn_out1), dim=1)
        pan_out1 = self.C3_n3(p_out1)  # stride 16 -> c4

        p_out0 = self.bu_conv1(pan_out1)
        p_out0 = torch.cat((p_out0, fpn_out0), dim=1)
        pan_out0 = self.C3_n4(p_out0)  # stride 32 -> c5

        return pan_out2, pan_out1, pan_out0


class DFLProject(nn.Module):
    """ANE-friendly DFL expectation implemented via Softmax + frozen 1x1 Conv2d."""

    def __init__(self, reg_max: int = 16):
        super().__init__()
        self.reg_max = int(reg_max)
        self.conv = nn.Conv2d(self.reg_max, 1, kernel_size=1, bias=False)
        proj = torch.arange(self.reg_max, dtype=torch.float32).view(1, self.reg_max, 1, 1)
        self.conv.weight.data.copy_(proj)
        self.conv.weight.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 4 * reg_max, A) -> (B, 4, A)
        b, _, a = x.shape
        probs = F.softmax(x.view(b, 4, self.reg_max, a).transpose(2, 1), dim=1)
        return self.conv(probs).view(b, 4, a)


class CleanDetectHead(nn.Module):
    """Decoupled anchor-free detection head matching YOLOX-s stems & towers.

    Transfers `stems`, `cls_convs`, and `reg_convs` directly from `yolox_s.pth`.
    Predicts DFL (`4 * reg_max`) or direct positive LTRB (`reg_max=1`) box
    distances plus `nc` independent sigmoid class/attribute logits.
    """

    def __init__(
        self,
        nc: int,
        width: float = 0.50,
        strides: tuple[int, int, int] = (8, 16, 32),
        in_channels: tuple[int, int, int] = (256, 512, 1024),
        reg_max: int = 16,
        prior_prob: float = 0.01,
        factorized_bits: bool | None = None,
    ):
        super().__init__()
        self.nc = int(nc)
        self.strides = tuple(int(s) for s in strides)
        self.reg_max = int(reg_max)
        self.mid_channels = int(256 * width)  # 128 for YOLOX-s
        self.export = False
        self.dynamic = False
        self._cached_shape: tuple[tuple[int, int], ...] | None = None
        self._anchors: torch.Tensor | None = None
        self._stride_tensor: torch.Tensor | None = None

        self.stems = nn.ModuleList()
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()

        for in_c in in_channels:
            c_in = int(in_c * width)
            self.stems.append(BaseConv(c_in, self.mid_channels, 1, 1))
            self.cls_convs.append(
                nn.Sequential(
                    BaseConv(self.mid_channels, self.mid_channels, 3, 1),
                    BaseConv(self.mid_channels, self.mid_channels, 3, 1),
                )
            )
            self.reg_convs.append(
                nn.Sequential(
                    BaseConv(self.mid_channels, self.mid_channels, 3, 1),
                    BaseConv(self.mid_channels, self.mid_channels, 3, 1),
                )
            )
            self.cls_preds.append(nn.Conv2d(self.mid_channels, self.nc, 1))
            self.reg_preds.append(nn.Conv2d(self.mid_channels, 4 * self.reg_max, 1))

        self.dfl = DFLProject(self.reg_max) if self.reg_max > 1 else None
        is_factorized = (self.nc == 7) if factorized_bits is None else bool(factorized_bits)
        self._init_biases(prior_prob, factorized_bits=is_factorized)

    def _init_biases(self, prior_prob: float, *, factorized_bits: bool) -> None:
        # Small head weights + stride-aware classification prior (RetinaNet/FCOS/TOOD)
        # prevent a step-0 gradient shock against large-norm pretrained YOLOX BN features.
        eff_nc = 1 if factorized_bits else max(1, self.nc)
        for stride, cls_pred, reg_pred in zip(self.strides, self.cls_preds, self.reg_preds):
            nn.init.normal_(cls_pred.weight, mean=0.0, std=0.01)
            nn.init.normal_(reg_pred.weight, mean=0.0, std=0.01)
            bias_val = math.log(5.0 / (eff_nc * (640.0 / float(stride)) ** 2))
            nn.init.constant_(cls_pred.bias, bias_val)
            if factorized_bits and self.nc > 1:
                nn.init.constant_(cls_pred.bias[1:], 0.0)
            nn.init.constant_(reg_pred.bias, 1.0)

    def _build_anchors(
        self, feats: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build (1, 2, A) anchor centers and (1, 1, A) stride tensor (TorchScript-safe)."""
        anchors_list: list[torch.Tensor] = []
        strides_list: list[torch.Tensor] = []
        dtype = feats[0].dtype
        device = feats[0].device
        for feat, stride in zip(feats, self.strides):
            h = feat.shape[2]
            w = feat.shape[3]
            sx = torch.arange(w, device=device, dtype=dtype) + 0.5
            sy = torch.arange(h, device=device, dtype=dtype) + 0.5
            gy, gx = torch.meshgrid(sy, sx, indexing="ij")
            grid = torch.stack((gx, gy), dim=0).reshape(1, 2, -1)  # (1, 2, H*W)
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

    def decode(
        self,
        reg_feats: list[torch.Tensor],
        cls_feats: list[torch.Tensor],
    ) -> torch.Tensor:
        """Decode multi-scale raw predictions to (B, 4 + nc, A) [cx, cy, w, h, sigmoid(cls)]."""
        b = reg_feats[0].shape[0]
        reg_cat = torch.cat([f.reshape(b, 4 * self.reg_max, -1) for f in reg_feats], dim=2)
        cls_cat = torch.cat([f.reshape(b, self.nc, -1) for f in cls_feats], dim=2)

        if self.dfl is not None:
            ltrb = self.dfl(reg_cat)  # (B, 4, A)
        else:
            ltrb = F.softplus(reg_cat)

        anchors, strides = self._get_anchors(reg_feats)
        if self.dynamic:
            # Build dynamically every call when dynamic=True (even if eager/non-tracing)
            anchors, strides = self._build_anchors(reg_feats)

        lt = ltrb[:, :2, :]
        rb = ltrb[:, 2:, :]
        x1y1 = anchors - lt
        x2y2 = anchors + rb
        cxy = (x1y1 + x2y2) * 0.5
        wh = x2y2 - x1y1
        boxes = torch.cat((cxy, wh), dim=1) * strides  # (B, 4, A) in pixel coords
        probs = torch.sigmoid(cls_cat)
        return torch.cat((boxes, probs), dim=1)

    def forward(
        self, feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> torch.Tensor | tuple[list[torch.Tensor], list[torch.Tensor]] | tuple[torch.Tensor, tuple[list[torch.Tensor], list[torch.Tensor]]]:
        reg_feats: list[torch.Tensor] = []
        cls_feats: list[torch.Tensor] = []
        for feat, stem, cls_conv, reg_conv, cls_pred, reg_pred in zip(
            feats,
            self.stems,
            self.cls_convs,
            self.reg_convs,
            self.cls_preds,
            self.reg_preds,
        ):
            x = stem(feat)
            cls_feats.append(cls_pred(cls_conv(x)))
            reg_feats.append(reg_pred(reg_conv(x)))

        raw = (reg_feats, cls_feats)
        if self.export:
            return self.decode(reg_feats, cls_feats)
        if self.training:
            return raw
        return self.decode(reg_feats, cls_feats), raw


class CleanYOLOX(nn.Module):
    """Clean-room YOLOX-s object detector (Apache-2.0 lineage, zero Ultralytics)."""

    def __init__(
        self,
        nc: int,
        *,
        depth: float = 0.33,
        width: float = 0.50,
        reg_max: int = 16,
        input_scale: float = 255.0,
        factorized_bits: bool | None = None,
    ):
        super().__init__()
        self.nc = int(nc)
        self.reg_max = int(reg_max)
        self.backbone = YOLOPAFPN(depth=depth, width=width, input_scale=input_scale)
        self.head = CleanDetectHead(
            nc=nc,
            width=width,
            reg_max=reg_max,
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
        feats = self.backbone(x)
        return self.head(feats)

    def load_yolox_coco(
        self,
        weights_path: Path | str,
        *,
        expected_sha256: str | None = YOLOX_S_COCO_SHA256,
        min_matched: int = 444,
    ) -> tuple[int, int]:
        """Load verified Apache-2.0 official Megvii COCO `yolox_s.pth` weights.

        Permutes Focus stem channels BGR -> RGB so `[0, 1]` RGB inputs match
        official `[0, 255]` BGR COCO feature activations on step 0.
        """
        path = Path(weights_path)
        if expected_sha256 is not None:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != expected_sha256:
                raise ValueError(f"YOLOX COCO weight SHA-256 mismatch at {path}: {digest}")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        src = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        dst = self.state_dict()
        matched: dict[str, torch.Tensor] = {}
        for k, v in src.items():
            if k in dst and tuple(v.shape) == tuple(dst[k].shape):
                if k == "backbone.backbone.stem.conv.conv.weight":
                    v = v[:, _FOCUS_BGR_TO_RGB, :, :].clone()
                matched[k] = v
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
        min_matched: int = 350,
    ) -> tuple[int, int]:
        """Transfer all shape-matching tensors from a clean Braille-pretrained `CleanYOLOX` checkpoint."""
        path = Path(weights_path)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        src = ckpt.get("ema") or ckpt.get("model") or ckpt
        dst = self.state_dict()
        matched = {k: v for k, v in src.items() if k in dst and tuple(v.shape) == tuple(dst[k].shape)}
        if len(matched) < min_matched:
            raise RuntimeError(
                f"Expected >={min_matched} matching CleanYOLOX tensors from {path}, got {len(matched)}/{len(dst)}"
            )
        dst.update(matched)
        self.load_state_dict(dst, strict=True)
        return len(matched), len(dst)


MNV4_CONV_MEDIUM_SHA256 = "10f9f8057d574f71d22c52d31cadab8af0bc325841fd93939c86d45d20998cad"


class MNV4PAFPN(nn.Module):
    """Apache-2.0 MobileNetV4-Conv-Medium backbone + lightweight PAFPN neck (strides 8, 16, 32)."""

    def __init__(self, out_channels: tuple[int, int, int] = (128, 192, 256)):
        super().__init__()
        import timm

        self.encoder = timm.create_model(
            "mobilenetv4_conv_medium.e500_r224_in1k",
            pretrained=False,
            features_only=True,
            out_indices=(2, 3, 4),  # strides (8, 16, 32), channels (80, 160, 960)
        )
        e3, e4, e5 = self.encoder.feature_info.channels()
        c3, c4, c5 = out_channels
        self.register_buffer("img_mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))

        self.in3 = BaseConv(e3, c3, 1, 1)
        self.in4 = BaseConv(e4, c4, 1, 1)
        self.in5 = BaseConv(e5, c5, 1, 1)

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.lateral_conv0 = BaseConv(c5, c4, 1, 1)
        self.C3_p4 = CSPLayer(2 * c4, c4, n=1, shortcut=False)
        self.reduce_conv1 = BaseConv(c4, c3, 1, 1)
        self.C3_p3 = CSPLayer(2 * c3, c3, n=1, shortcut=False)

        self.bu_conv2 = BaseConv(c3, c3, 3, 2)
        self.C3_n3 = CSPLayer(c3 + c3, c4, n=1, shortcut=False)
        self.bu_conv1 = BaseConv(c4, c4, 3, 2)
        self.C3_n4 = CSPLayer(c4 + c4, c5, n=1, shortcut=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        normed = (x - self.img_mean) / self.img_std
        f3, f4, f5 = self.encoder(normed)
        x2, x1, x0 = self.in3(f3), self.in4(f4), self.in5(f5)

        fpn_out0 = self.lateral_conv0(x0)
        f_out0 = self.C3_p4(torch.cat((self.upsample(fpn_out0), x1), dim=1))

        fpn_out1 = self.reduce_conv1(f_out0)
        pan_out2 = self.C3_p3(torch.cat((self.upsample(fpn_out1), x2), dim=1))

        pan_out1 = self.C3_n3(torch.cat((self.bu_conv2(pan_out2), fpn_out1), dim=1))
        pan_out0 = self.C3_n4(torch.cat((self.bu_conv1(pan_out1), fpn_out0), dim=1))
        return pan_out2, pan_out1, pan_out0


class CleanMNV4Detector(nn.Module):
    """Clean-room MobileNetV4-Conv-Medium + PAFPN + decoupled anchor-free head (Apache-2.0)."""

    def __init__(
        self,
        nc: int = 1,
        *,
        reg_max: int = 16,
        neck_channels: tuple[int, int, int] = (96, 144, 192),
        factorized_bits: bool | None = None,
    ):
        super().__init__()
        self.nc = int(nc)
        self.reg_max = int(reg_max)
        self.backbone = MNV4PAFPN(out_channels=neck_channels)
        # CleanDetectHead multiplies in_channels by width; width=0.375 gives mid_ch=96 (~17 MiB FP16 total)
        w = 0.375
        self.head = CleanDetectHead(
            nc=nc,
            width=w,
            in_channels=(round(neck_channels[0] / w), round(neck_channels[1] / w), round(neck_channels[2] / w)),
            reg_max=reg_max,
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
        return self.head(self.backbone(x))

    def load_mnv4_imagenet(
        self,
        weights_path: Path | str,
        *,
        expected_sha256: str | None = MNV4_CONV_MEDIUM_SHA256,
    ) -> tuple[int, int]:
        from safetensors.torch import load_file

        path = Path(weights_path)
        if expected_sha256 is not None:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != expected_sha256:
                raise ValueError(f"MNV4 weight SHA-256 mismatch at {path}: {digest}")
        raw_sd = load_file(str(path), device="cpu")
        enc_dst = self.backbone.encoder.state_dict()
        matched = {k: v for k, v in raw_sd.items() if k in enc_dst and tuple(v.shape) == tuple(enc_dst[k].shape)}
        if len(matched) < len(enc_dst):
            raise RuntimeError(f"Expected all {len(enc_dst)} MNV4 encoder tensors, got {len(matched)}")
        enc_dst.update(matched)
        self.backbone.encoder.load_state_dict(enc_dst, strict=True)
        return len(matched), len(self.state_dict())

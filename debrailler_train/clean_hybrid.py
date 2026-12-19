"""Clean-room dense stride-4 Braille reader (`CleanHybridReader`).

Replaces `HybridReader` (Ultralytics YOLO11s encoder) with verified Apache-2.0
pure-CNN backbones while preserving the exact dense tensor contract:
  - `stride = 4`, `pitch = 16`
  - Input:  `(B, 3, H, W)` RGB float32 in `[0, 1]`
  - Output: `(B, 9, H // 4, W // 4)` logits (`recto, verso, center, dots 1..6`)

Supported Apache-2.0 backbones:
  - `cspdarknet_s` (Candidate H1): Megvii YOLOX `CSPDarknet-s` + top-down FPN
    (can initialize from `clean-light-v1` Braille pretrain or COCO `yolox_s.pth`)
  - `mobilenetv4_conv_medium` (Candidate H2, pure Conv+BN+ReLU, ANE-native)
  - `convnext_nano` (Candidate H2 challenger)
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from debrailler_train.clean_yolox import (
    _FOCUS_BGR_TO_RGB,
    YOLOX_S_COCO_SHA256,
    BaseConv,
    CSPDarknet,
    CSPLayer,
)

SUPPORTED_BACKBONES = ("cspdarknet_s", "mobilenetv4_conv_medium", "convnext_nano")

_TIMM_SPECS: dict[str, dict[str, Any]] = {
    "mobilenetv4_conv_medium": {
        "model_name": "mobilenetv4_conv_medium.e500_r224_in1k",
        "out_indices": (1, 2, 3, 4),  # strides (4, 8, 16, 32)
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "sha256": "10f9f8057d574f71d22c52d31cadab8af0bc325841fd93939c86d45d20998cad",
    },
    "convnext_nano": {
        "model_name": "convnext_nano.in12k_ft_in1k",
        "out_indices": (0, 1, 2, 3),  # strides (4, 8, 16, 32)
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "sha256": "1f7a556379b5f6e3356fed18331b98f3d405f9b33607be259c265cf692d94cec",
    },
}


def _make_dense_head(in_channels: int) -> nn.Sequential:
    head = nn.Sequential(
        nn.Conv2d(in_channels, 96, 3, padding=1, bias=False),
        nn.BatchNorm2d(96),
        nn.SiLU(inplace=True),
        nn.Conv2d(96, 64, 3, padding=1, bias=False),
        nn.BatchNorm2d(64),
        nn.SiLU(inplace=True),
        nn.Conv2d(64, 9, 1),
    )
    nn.init.constant_(head[-1].bias[:3], -2.19)
    nn.init.constant_(head[-1].bias[3:], 0.0)
    return head


def _remap_timm_features_key(key: str) -> str:
    """Remap full timm classification keys to `features_only=True` module names (e.g. ConvNeXt)."""
    if key.startswith("stem."):
        parts = key.split(".", 2)
        if len(parts) == 3 and parts[1].isdigit():
            return f"stem_{parts[1]}.{parts[2]}"
    if key.startswith("stages."):
        parts = key.split(".", 2)
        if len(parts) == 3 and parts[1].isdigit():
            return f"stages_{parts[1]}.{parts[2]}"
    return key


class CleanHybridReader(nn.Module):
    """Stride-4 dense 9-channel Braille reader built on Apache-2.0 CNN backbones."""

    stride = 4
    pitch = 16

    def __init__(
        self,
        backbone: str = "cspdarknet_s",
        *,
        init: Path | str | None = None,
        init_kind: str = "auto",
        expected_sha256: str | None = None,
        seed: int | None = None,
        fpn_channels: int = 128,
    ):
        super().__init__()
        if backbone not in SUPPORTED_BACKBONES:
            raise ValueError(f"Unsupported backbone {backbone!r}; expected one of {SUPPORTED_BACKBONES}")
        if seed is not None:
            torch.manual_seed(seed)

        self.backbone_name = backbone
        self.fpn_channels = int(fpn_channels)

        if backbone == "cspdarknet_s":
            self.encoder = CSPDarknet(
                dep_mul=0.33,
                wid_mul=0.50,
                out_features=("dark2", "dark3", "dark4", "dark5"),
                input_scale=255.0,
            )
            # Top-down FPN mirrors Megvii YOLOPAFPN so clean-light-v1 and yolox_s.pth
            # transfer both backbone AND FPN fusion weights seamlessly.
            self.lateral_conv0 = BaseConv(512, 256, 1, 1)
            self.C3_p4 = CSPLayer(512, 256, n=1, shortcut=False)
            self.reduce_conv1 = BaseConv(256, 128, 1, 1)
            self.C3_p3 = CSPLayer(256, 128, n=1, shortcut=False)
            self.head = _make_dense_head(128 + 64)
        else:
            import timm

            spec = _TIMM_SPECS[backbone]
            self.encoder = timm.create_model(
                spec["model_name"],
                pretrained=False,
                features_only=True,
                out_indices=spec["out_indices"],
            )
            c2, c3, c4, c5 = self.encoder.feature_info.channels()
            self.register_buffer(
                "img_mean",
                torch.tensor(spec["mean"], dtype=torch.float32).view(1, 3, 1, 1),
            )
            self.register_buffer(
                "img_std",
                torch.tensor(spec["std"], dtype=torch.float32).view(1, 3, 1, 1),
            )
            fc = self.fpn_channels
            self.lat5 = BaseConv(c5, fc, 1, 1)
            self.lat4 = BaseConv(c4, fc, 1, 1)
            self.lat3 = BaseConv(c3, fc, 1, 1)
            self.fuse4 = BaseConv(fc, fc, 3, 1)
            self.fuse3 = BaseConv(fc, fc, 3, 1)
            self.head = _make_dense_head(fc + c2)

        if init is not None:
            self.load_init_weights(init, kind=init_kind, expected_sha256=expected_sha256)

    def load_init_weights(
        self,
        weights_path: Path | str,
        *,
        kind: str = "auto",
        expected_sha256: str | None = None,
    ) -> tuple[int, int]:
        """Load offline pretrained backbone/FPN/reader weights into `CleanHybridReader`."""
        path = Path(weights_path)
        if expected_sha256 is not None:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != expected_sha256:
                raise ValueError(f"Init weight SHA-256 mismatch at {path}: {digest}")

        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            raw_sd = load_file(str(path), device="cpu")
        else:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(ckpt, dict):
                raw_sd = ckpt.get("ema") or ckpt.get("state_dict") or ckpt.get("model") or ckpt
            else:
                raise ValueError(f"Unsupported checkpoint format at {path}")

        dst = self.state_dict()
        if self.backbone_name == "cspdarknet_s":
            # Detect official COCO yolox_s.pth (BGR [0, 255] stem) vs CleanYOLOX / CleanHybridReader (RGB)
            is_coco_yolox = (
                kind == "yolox_coco"
                or (
                    kind == "auto"
                    and ("head.obj_preds.0.weight" in raw_sd or hashlib.sha256(path.read_bytes()).hexdigest() == YOLOX_S_COCO_SHA256)
                )
            )
            matched: dict[str, torch.Tensor] = {}
            for k, v in raw_sd.items():
                target_key: str | None = None
                if k in dst:
                    target_key = k
                elif k.startswith("backbone.backbone."):
                    target_key = "encoder." + k[len("backbone.backbone.") :]
                elif k.startswith("backbone."):
                    cand = k[len("backbone.") :]
                    if cand in dst:
                        target_key = cand
                if target_key is not None and target_key in dst and tuple(v.shape) == tuple(dst[target_key].shape):
                    if is_coco_yolox and target_key == "encoder.stem.conv.conv.weight":
                        v = v[:, _FOCUS_BGR_TO_RGB, :, :].clone()
                    matched[target_key] = v
            if len(matched) < 190:
                raise RuntimeError(
                    f"Expected >=190 matching tensors for cspdarknet_s from {path}, got {len(matched)}/{len(dst)}"
                )
            dst.update(matched)
            self.load_state_dict(dst, strict=True)
            return len(matched), len(dst)

        # timm H2 backbones (`mobilenetv4_conv_medium`, `convnext_nano`)
        enc_dst = self.encoder.state_dict()
        if all(k in dst and tuple(v.shape) == tuple(dst[k].shape) for k, v in raw_sd.items()) and len(raw_sd) == len(dst):
            self.load_state_dict(raw_sd, strict=True)
            return len(raw_sd), len(dst)

        matched_enc: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            cand = k[len("encoder.") :] if k.startswith("encoder.") else _remap_timm_features_key(k)
            if cand in enc_dst and tuple(v.shape) == tuple(enc_dst[cand].shape):
                matched_enc[cand] = v
        if len(matched_enc) < len(enc_dst):
            raise RuntimeError(
                f"Expected all {len(enc_dst)} encoder tensors for {self.backbone_name} from {path}, "
                f"got {len(matched_enc)}"
            )
        enc_dst.update(matched_enc)
        self.encoder.load_state_dict(enc_dst, strict=True)
        return len(matched_enc), len(dst)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == "cspdarknet_s":
            feats = self.encoder(rgb)
            x4, x8, x16, x32 = feats["dark2"], feats["dark3"], feats["dark4"], feats["dark5"]
            p5 = self.lateral_conv0(x32)
            p4 = self.C3_p4(
                torch.cat((F.interpolate(p5, scale_factor=2, mode="nearest"), x16), dim=1)
            )
            p4_red = self.reduce_conv1(p4)
            p3 = self.C3_p3(
                torch.cat((F.interpolate(p4_red, scale_factor=2, mode="nearest"), x8), dim=1)
            )
            top4 = torch.cat((F.interpolate(p3, scale_factor=2, mode="nearest"), x4), dim=1)
            return self.head(top4)

        normed = (rgb - self.img_mean) / self.img_std
        x4, x8, x16, x32 = self.encoder(normed)
        p5 = self.lat5(x32)
        p4 = self.fuse4(self.lat4(x16) + F.interpolate(p5, scale_factor=2, mode="nearest"))
        p3 = self.fuse3(self.lat3(x8) + F.interpolate(p4, scale_factor=2, mode="nearest"))
        top4 = torch.cat((F.interpolate(p3, scale_factor=2, mode="nearest"), x4), dim=1)
        return self.head(top4)

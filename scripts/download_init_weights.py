#!/usr/bin/env python3
"""Download and SHA-256 verify the two Apache-2.0 upstream initialization checkpoints.

Downloads strictly to `data/clean-init/` and writes `data/clean-init/MANIFEST.json`:
  1. OpenMMLab RTMDet-s COCO (`rtmdet_s_8xb32-300e_coco.pth`, Apache-2.0)
  2. timm MobileNetV4-Conv-Medium (`mobilenetv4_conv_medium.e500_r224_in1k.safetensors`, Apache-2.0)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ARTIFACTS = {
    "rtmdet_s": {
        "filename": "rtmdet_s_8xb32-300e_coco.pth",
        "url": "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_s_8xb32-300e_coco/rtmdet_s_8xb32-300e_coco_20220905_161602-387a891e.pth",
        "license": "Apache-2.0",
        "upstream": "https://github.com/open-mmlab/mmdetection",
        "sha256": "387a891e157cf0ab57d76b3ffc17bf77247089d672532427930b3140f9e789d6",
    },
    "mobilenetv4_conv_medium": {
        "filename": "mobilenetv4_conv_medium.e500_r224_in1k.safetensors",
        "url": "https://huggingface.co/timm/mobilenetv4_conv_medium.e500_r224_in1k/resolve/main/model.safetensors",
        "license": "Apache-2.0",
        "upstream": "https://github.com/huggingface/pytorch-image-models",
        "sha256": "10f9f8057d574f71d22c52d31cadab8af0bc325841fd93939c86d45d20998cad",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data/clean-init",
        help="Destination directory for verified init weights",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    manifest = {"schema_version": 1, "artifacts": {}}
    for key, spec in ARTIFACTS.items():
        dest = args.out / spec["filename"]
        if dest.exists():
            digest = sha256_file(dest)
            if digest == spec["sha256"]:
                print(f"[ok] {dest.name} already verified ({digest[:12]}...)")
            else:
                raise SystemExit(f"SHA-256 mismatch for existing {dest}: got {digest}, expected {spec['sha256']}")
        else:
            print(f"[download] {spec['url']} -> {dest}")
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            urllib.request.urlretrieve(spec["url"], tmp)
            digest = sha256_file(tmp)
            if digest != spec["sha256"]:
                tmp.unlink(missing_ok=True)
                raise SystemExit(f"SHA-256 mismatch for {dest.name}: got {digest}, expected {spec['sha256']}")
            tmp.rename(dest)
            print(f"[verified] {dest.name} ({digest[:12]}...)")
        manifest["artifacts"][key] = dict(spec, bytes=dest.stat().st_size)

    manifest_path = args.out / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[done] Wrote {manifest_path}")


if __name__ == "__main__":
    main()

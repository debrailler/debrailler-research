"""Page-first scale augmentation and tile collation for 63-class Braille cell pretraining."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from numbers import Real

import numpy as np
import torch
from PIL import Image

from debrailler_data.cell_detector import _targets, _validated_targets, tile_origins, tile_targets

BATCH_SIZE = 4
SEED = 20261110
TOTAL_STEPS = 10000
SOURCE_PROBABILITIES = {"angelina": 0.75, "dsbi": 0.25}


def _encoded(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _count(value, name, low, high):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, int) or not (low <= value <= high):
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


def collate_tiles(tiles, device):
    """Convert full-footprint pixel targets to normalized xywh detector batches."""
    images = np.stack([x[0] for x in tiles])
    h, w = images.shape[1:3]
    boxes, classes, indices, ignores = [], [], [], []
    for index, (_, targets) in enumerate(tiles):
        xyxy = np.asarray(targets["boxes"], np.float32).reshape(-1, 4)
        xywh = np.concatenate(((xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]), 1)
        boxes.append(xywh / np.array([w, h, w, h], np.float32))
        classes.append(np.asarray(targets["classes"], np.int64).reshape(-1, 1))
        indices.append(np.full(len(xyxy), index, np.int64))
        ignores.append(torch.as_tensor(targets["ignore"], dtype=torch.float32, device=device).reshape(-1, 4))
    return {
        "img": torch.from_numpy(images.transpose(0, 3, 1, 2).copy()).to(device).float() / 255,
        "bboxes": torch.from_numpy(np.concatenate(boxes)).to(device),
        "cls": torch.from_numpy(np.concatenate(classes)).to(device),
        "batch_idx": torch.from_numpy(np.concatenate(indices)).to(device),
        "ignore": ignores,
    }


def _validate_page(pixels, targets):
    if (
        not isinstance(pixels, np.ndarray)
        or pixels.dtype != np.uint8
        or pixels.ndim != 3
        or pixels.shape[2] != 3
        or min(pixels.shape[:2]) < 1
    ):
        raise ValueError("pixels must be nonempty uint8 HWC RGB")
    checked = _validated_targets(targets)
    return _targets(checked["boxes"], checked["classes"], checked["ignore"])


def resize_page(pixels, targets, scale):
    """Resize RGB and xyxy footprints by actual rounded width/height ratios."""
    checked = _validate_page(pixels, targets)
    if isinstance(scale, (bool, np.bool_)) or not isinstance(scale, Real) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    scale = float(scale)
    if scale == 1.0:
        return pixels, targets
    height, width = pixels.shape[:2]
    if any(not math.isfinite(n * scale) or n * scale > 2**31 - 1 for n in (width, height)):
        raise ValueError("scaled dimensions exceed Pillow limits")
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    ratio = np.array([new_w / width, new_h / height, new_w / width, new_h / height])
    transformed = _targets(checked["boxes"] * ratio, checked["classes"].copy(), checked["ignore"] * ratio)
    resized = np.asarray(Image.fromarray(pixels).resize((new_w, new_h), Image.Resampling.BILINEAR))
    return resized, transformed


class ScaleTileStream:
    """Addressable source/page/tile stream with log-uniform scale jitter."""

    def __init__(self, pages, ids, sources, seed=SEED, batch_size=BATCH_SIZE, enabled=True):
        if (
            not isinstance(pages, (list, tuple))
            or not pages
            or len(pages) != len(ids)
            or len(ids) != len(sources)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("nonempty unique public page/source populations required")
        for page in pages:
            _validate_page(page["pixels"], page["targets"])
        self.pages, self.ids, self.sources = pages, tuple(ids), tuple(sources)
        self.seed = _count(seed, "seed", 0, 2**32 - 1)
        self.batch_size = _count(batch_size, "batch size", 1, max(BATCH_SIZE, batch_size))
        self.enabled = bool(enabled)
        self.indices: dict[str, list[int]] = {}
        for i, src in enumerate(sources):
            self.indices.setdefault(src, []).append(i)
        self.origins = [tile_origins(page["pixels"].shape[1], page["pixels"].shape[0]) for page in pages]

    def _parent_draws(self, step):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, step]))
        has_both = "angelina" in self.indices and "dsbi" in self.indices
        avail = sorted(self.indices)
        for _ in range(self.batch_size):
            if has_both:
                source = "angelina" if rng.random() < 0.75 else "dsbi"
            else:
                source = avail[int(rng.integers(len(avail)))]
            population = self.indices[source]
            page = population[int(rng.integers(len(population)))]
            native_tile = int(rng.integers(len(self.origins[page])))
            brightness, contrast = rng.uniform(0.9, 1.1, 2)
            yield page, source, native_tile, brightness, contrast

    def batch(self, step, device):
        tiles, samples = [], []
        for sample, (page, source, native_tile, brightness, contrast) in enumerate(self._parent_draws(step)):
            pixels, targets = self.pages[page]["pixels"], self.pages[page]["targets"]
            scale = 1.0
            origin = self.origins[page][native_tile]
            if self.enabled:
                rng = np.random.default_rng(np.random.SeedSequence([self.seed, step, sample, 0x5343414C]))
                scale = 1.0 if rng.random() < 0.25 else float(np.exp(rng.uniform(np.log(0.8), np.log(2.5))))
                pixels, targets = resize_page(pixels, targets, scale)
                origins = tile_origins(pixels.shape[1], pixels.shape[0])
                origin = origins[int(rng.integers(len(origins)))]
            height, width = pixels.shape[:2]
            x, y = origin
            image = np.full((1024, 1024, 3), 114, np.uint8)
            crop = pixels[y : y + 1024, x : x + 1024]
            image[: crop.shape[0], : crop.shape[1]] = crop
            target = tile_targets(targets, origin, size=1024, image_size=(width, height))
            image = np.clip(((image.astype(np.float32) - 127.5) * contrast + 127.5) * brightness, 0, 255).astype(
                np.uint8
            )
            tiles.append((image, target))
            record = {
                "id": self.ids[page],
                "source": source,
                "native_tile": native_tile,
                "scale": scale,
                "actual_size": [width, height],
                "origin": list(origin),
                "targets": len(target["classes"]),
                "brightness": float(brightness),
                "contrast": float(contrast),
            }
            samples.append(json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")))
        return collate_tiles(tiles, device), samples

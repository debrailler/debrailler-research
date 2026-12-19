"""Photograph-derived dot shading for real, annotated sheet layouts."""

import cv2
import numpy as np


def photographed_stamps(pages):
    """Collect relief at public training dot coordinates in units of one canonical dot pitch."""
    stamps = []
    rng = np.random.default_rng(713)
    yy, xx = np.mgrid[-8:9, -8:9].astype(np.float32)
    window = np.clip((8.0 - np.hypot(xx, yy)) / 2.5, 0, 1)
    for p in pages:
        if p.source != "angelina" or not len(p.dots[0]):
            continue
        h, w = p.rgb.shape[:2]
        for index in rng.choice(len(p.dots[0]), min(64, len(p.dots[0])), replace=False):
            x, y = p.dots[0][index]
            if min(x, y, w - 1 - x, h - 1 - y) < p.pitch:
                continue
            patch = cv2.remap(
                p.rgb,
                (x + xx * p.pitch / 16).astype(np.float32),
                (y + yy * p.pitch / 16).astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
            texture = (gray - np.median(gray[window == 0])) * window
            vx, vy = (np.sum(texture * a) for a in (xx, yy))
            contrast = np.max(texture) - np.min(texture)
            if contrast < 6 or np.hypot(vx, vy) < contrast * 2:
                continue
            stamps.append((texture / contrast, np.arctan2(vy, vx)))
    return stamps


def expose(rgb, recto, verso, pitch, stamps, fully_labelled, rng):
    """Transfer measured photographic relief to the actual front/back dot coordinates."""
    h, w = rgb.shape[:2]
    blurred = cv2.GaussianBlur(rgb, (0, 0), max(2.0, 0.65 * pitch)).astype(np.float32)
    field = np.zeros((h, w), np.float32)
    target = rng.uniform(-np.pi, 0) if fully_labelled else rng.uniform(-np.pi, np.pi)
    r = max(3, round(0.53 * pitch))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float32)
    contrast = rng.uniform(9, 110)
    reverse_gain = rng.uniform(0.5, 1.15)
    for points, mult in ((recto, 1.0), (verso, -reverse_gain)):
        pts = points * 4
        pts = pts[(pts[:, 0] > -r) & (pts[:, 1] > -r) & (pts[:, 0] < w + r) & (pts[:, 1] < h + r)]
        subsets = np.array_split(rng.permutation(pts), 4)
        for subset in subsets:
            if not len(subset):
                continue
            t, angle = stamps[rng.integers(len(stamps))]
            a = target - angle + rng.uniform(-0.1, 0.1)
            size = 16 / (pitch * rng.uniform(0.85, 1.1))
            c, s = np.cos(a) * size, np.sin(a) * size
            kernel = cv2.remap(
                t,
                (8 + c * xx + s * yy).astype(np.float32),
                (8 - s * xx + c * yy).astype(np.float32),
                cv2.INTER_LINEAR,
            )
            impulses = np.zeros_like(field)
            # Subpixel impulse placement keeps the labelled site at its original position.
            x, y = subset.T
            ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
            gain = rng.uniform(0.75, 1.25, len(x)) * contrast * mult
            for dx, wx in ((0, 1 - (x - ix)), (1, x - ix)):
                for dy, wy in ((0, 1 - (y - iy)), (1, y - iy)):
                    j, i = ix + dx, iy + dy
                    valid = (j >= 0) & (i >= 0) & (j < w) & (i < h)
                    np.add.at(impulses, (i[valid], j[valid]), (gain * wx * wy)[valid])
            field += cv2.filter2D(impulses, -1, kernel[::-1, ::-1], borderType=cv2.BORDER_CONSTANT)
    noise = rng.normal(0, rng.uniform(0.5, 2.8), field.shape).astype(np.float32)
    return np.clip(blurred + (field + noise)[:, :, None], 0, 255).astype(np.uint8)

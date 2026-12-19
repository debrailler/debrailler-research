"""Light-direction arms for the cell detector.

An arm shows the detector a mirrored, turned or relief-inverted view of a page,
maps every detection back into the original frame and assembles the page there.
Nothing here reads labels. Pattern relabelling follows the physical symmetry:
a left-right mirror swaps dot columns, a top-bottom mirror swaps rows 1 and 3,
a half turn does both. Coordinates are continuous xyxy pixel edges, so a mirror
of a width-W page maps x to W - x.
"""
from __future__ import annotations

import numpy as np

from debrailler_data import braille

ARMS = ('identity', 'hflip', 'vflip', 'rot180', 'invert')
DIHEDRAL = ('hflip', 'vflip', 'rot180')


def remap_pattern(pattern: int, arm: str) -> int:
    """Pattern seen in an arm's view -> pattern in the original frame (an involution)."""
    if not 1 <= pattern <= 63:
        raise ValueError('pattern must be a nonblank six-bit integer')
    if arm in ('identity', 'invert'):
        return pattern
    if arm == 'hflip':
        return braille.mirror(pattern)
    if arm == 'vflip':
        return braille.mirror(braille.rotate180(pattern))
    if arm == 'rot180':
        return braille.rotate180(pattern)
    raise ValueError(f'unknown arm: {arm}')


def flip_pixels(pixels: np.ndarray, arm: str) -> np.ndarray:
    if arm == 'hflip':
        return np.ascontiguousarray(pixels[:, ::-1])
    if arm == 'vflip':
        return np.ascontiguousarray(pixels[::-1])
    if arm == 'rot180':
        return np.ascontiguousarray(pixels[::-1, ::-1])
    raise ValueError(f'not a dihedral arm: {arm}')


def flip_boxes(boxes, arm: str, size) -> np.ndarray:
    """Mirror xyxy boxes inside a (width, height) frame; self-inverse."""
    if arm not in DIHEDRAL:
        raise ValueError(f'not a dihedral arm: {arm}')
    width, height = size
    source = np.asarray(boxes, np.float64).reshape(-1, 4)
    out = source.copy()
    if arm in ('hflip', 'rot180'):
        out[:, 0], out[:, 2] = width - source[:, 2], width - source[:, 0]
    if arm in ('vflip', 'rot180'):
        out[:, 1], out[:, 3] = height - source[:, 3], height - source[:, 1]
    return out


def invert_relief_rgb(pixels: np.ndarray, dot_pitch: float) -> np.ndarray:
    """Reflect each pixel about its local mean: bumps look like dents, paper stays.

    The local mean is a Gaussian of 1.5 dot pitches, computed on a reduced copy.
    """
    from PIL import Image, ImageFilter
    if not np.isfinite(dot_pitch) or dot_pitch <= 0:
        raise ValueError('positive dot pitch required')
    height, width = pixels.shape[:2]
    factor = max(1., dot_pitch / 4.)
    small = Image.fromarray(pixels).resize(
        (max(1, round(width / factor)), max(1, round(height / factor))), Image.Resampling.BILINEAR)
    small = small.filter(ImageFilter.GaussianBlur(1.5 * dot_pitch / factor))
    mean = np.asarray(small.resize((width, height), Image.Resampling.BILINEAR), np.float32)
    return np.clip(2 * mean - pixels.astype(np.float32) + .5, 0, 255).astype(np.uint8)


def detect(model, pixels: np.ndarray, *, size: int = 1024, overlap: int = 256):
    """Tile, run and keep owned detections exactly as ``predict_file`` does.

    Returns page-frame detections before page-level NMS, plus the tile counters.
    """
    import torch
    from debrailler_data.cell_detector import tile_origins
    from torchvision.ops import nms

    def filter_output(output, confidence=0.25, iou=0.5):
        if output.ndim != 2 or output.shape[0] != 67 or not torch.isfinite(output).all():
            raise ValueError("invalid detector output")
        score, cls = output[4:].max(0)
        keep = (score >= confidence) & (output[2] > 0) & (output[3] > 0)
        xywh = output[:4, keep].T.float()
        boxes = torch.cat((xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), 1)
        scores = score[keep].float()
        selected = nms(boxes, scores, iou)
        return torch.cat((boxes[selected], scores[selected, None], (cls[keep][selected, None] + 1).float()), 1)
    from debrailler_train.cell_page import Detection, remap_detections
    height, width = pixels.shape[:2]
    origins = tile_origins(width, height, size, overlap)
    xs, ys = sorted({x for x, _ in origins}), sorted({y for _, y in origins})

    def owned(center, origin, positions, extent):
        index = positions.index(origin)
        lo = 0 if index == 0 else (positions[index-1] + origin + size) / 2
        hi = extent if index + 1 == len(positions) else (origin + positions[index+1] + size) / 2
        return lo <= center < hi

    device = next(model.parameters()).device
    model.eval()
    detections, raw_count, threshold_count, ownership_count = [], 0, 0, 0
    with torch.no_grad():
        for x, y in origins:
            tile = np.full((size, size, 3), 114, np.uint8)
            h, w = min(size, height-y), min(size, width-x)
            tile[:h, :w] = pixels[y:y+h, x:x+w]
            tensor = torch.from_numpy(tile.transpose(2, 0, 1).copy())[None].to(device).float() / 255
            output = model(tensor)[0][0].float()
            raw_count += output.shape[1]
            candidates = filter_output(output).cpu().tolist()
            threshold_count += len(candidates)
            local = []
            for left, top, right, bottom, score, pattern in candidates:
                cx, cy = (left + right) / 2 + x, (top + bottom) / 2 + y
                if owned(cx, x, xs, width) and owned(cy, y, ys, height):
                    local.append(Detection((left, top, right, bottom), int(pattern), score))
            ownership_count += len(local)
            detections.extend(remap_detections(local, origin=(x, y)))
    return detections, {'tiles': len(origins), 'tile_size': size, 'overlap': overlap,
                        'raw_candidates': raw_count, 'after_tile_nms': threshold_count,
                        'after_tile_ownership': ownership_count}


def map_back(detections, arm: str, size):
    """Detections in an arm's view -> the unflipped frame of the same (width, height)."""
    from debrailler_train.cell_page import Detection
    if arm in ('identity', 'invert'):
        return list(detections)
    boxes = flip_boxes([d.box for d in detections], arm, size)
    return [Detection((float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                      remap_pattern(d.pattern, arm), d.score)
            for d, box in zip(detections, boxes)]


def predict_arm(model, pixels: np.ndarray, arm: str, *, image: str, id: str,
                dot_pitch: float | None = None, resize=None):
    """One arm on one page -> assembled prediction in the ORIGINAL frame.

    ``resize`` is an optional (width, height) applied before the arm (Pillow
    BILINEAR); detections are scaled back by the actual width/height ratios.
    ``dot_pitch`` is in original pixels and only used by ``invert``.
    """
    import time
    from PIL import Image
    from debrailler_train.cell_page import assemble_page, remap_detections
    if arm not in ARMS:
        raise ValueError(f'unknown arm: {arm}')
    start = time.monotonic()
    height, width = pixels.shape[:2]
    base, ratio = pixels, (1., 1.)
    if resize is not None:
        new_w, new_h = int(resize[0]), int(resize[1])
        if new_w < 1 or new_h < 1:
            raise ValueError('positive resize dimensions required')
        base = np.asarray(Image.fromarray(pixels).resize((new_w, new_h), Image.Resampling.BILINEAR))
        ratio = (new_w / width, new_h / height)
    if arm == 'identity':
        view = base
    elif arm == 'invert':
        if dot_pitch is None:
            raise ValueError('invert needs a dot pitch')
        view = invert_relief_rgb(base, dot_pitch * ratio[0])
    else:
        view = flip_pixels(base, arm)
    detections, counters = detect(model, view)
    mapped = map_back(detections, arm, (base.shape[1], base.shape[0]))
    if resize is not None:
        mapped = remap_detections(mapped, origin=(0., 0.), scale=ratio)
    pred = assemble_page(image, id, (width, height), mapped)
    pred.meta.update({'predictor': 'clean-rtmdet-cell', **counters, 'after_page_nms': len(pred.cells),
                      'output_cap': None, 'seconds': time.monotonic() - start})
    return pred

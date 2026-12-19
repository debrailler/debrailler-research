"""Detector boxes to canonical pages, using predicted geometry only.

Coordinates are continuous xyxy in the EXIF-displayed image frame. Boxes must
represent complete cell footprints centred on the lattice site, not tight
visible-dot bounds. The target adapter owns that distinction.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable
from math import isfinite
from numbers import Integral, Real

import numpy as np

from debrailler_data.annotation import Annotation, Cell, lines_from_slots
from debrailler_data.angelina import link_lines


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    pattern: int  # raw six-bit pattern, NOT a zero-based detector class
    score: float

    def __post_init__(self):
        if len(self.box) != 4 or any(not isinstance(v, Real) or isinstance(v, bool)
                                     or not isfinite(v) for v in self.box):
            raise ValueError("box must contain four finite coordinates")
        l, t, r, b = self.box
        area = (r - l) * (b - t)
        if r <= l or b <= t or not isfinite(area) or area <= 0:
            raise ValueError("box must have finite positive width, height and area")
        if isinstance(self.pattern, bool) or not isinstance(self.pattern, Integral) \
                or not 1 <= self.pattern <= 63:
            raise ValueError("pattern must be a nonblank six-bit integer (1..63)")
        if isinstance(self.score, bool) or not isinstance(self.score, Real) \
                or not isfinite(self.score) or not 0 <= self.score <= 1:
            raise ValueError("score must be finite and in [0, 1]")


def _iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1]))
    return overlap / ((a[2] - a[0]) * (a[3] - a[1])
                      + (b[2] - b[0]) * (b[3] - b[1]) - overlap)


def merge_detections(detections: Iterable[Detection], iou: float = .5) -> list[Detection]:
    """Class-agnostic greedy NMS; suppress IoU > threshold, with no output cap.

    Higher score wins; ties use box coordinates then raw pattern. Neither input
    order, text similarity nor class equality affects duplicate suppression.
    """
    if isinstance(iou, bool) or not isinstance(iou, Real) or not isfinite(iou) or not 0 <= iou <= 1:
        raise ValueError("iou must be finite and in [0, 1]")
    ordered = sorted(detections, key=lambda d: (-d.score, tuple(d.box), d.pattern))
    kept = []
    for detection in ordered:
        if not any(_iou(detection.box, other.box) > iou for other in kept):
            kept.append(detection)
    return kept


def remap_detections(detections: Iterable[Detection], *, origin: tuple[float, float],
                     scale: tuple[float, float] = (1., 1.),
                     padding: tuple[float, float] = (0., 0.)) -> list[Detection]:
    """Undo tile letterboxing/resize, then translate into the original page.

    ``page_xy = (network_xy - padding_xy) / scale_xy + origin_xy``.
    Scale is resized/original along each axis (including rounding of resize
    dimensions). Origin is in original page pixels; padding in network pixels.
    Do not call this on a library's already inverse-resized ``orig_shape`` boxes.
    No clipping/rounding: clipping a cell footprint shifts its lattice centre.
    """
    for name, pair in (("origin", origin), ("scale", scale), ("padding", padding)):
        if len(pair) != 2 or any(not isinstance(v, Real) or isinstance(v, bool)
                                 or not isfinite(v) for v in pair):
            raise ValueError(f"{name} must contain two finite numbers")
    if any(v <= 0 for v in scale):
        raise ValueError("scale must be positive")
    ox, oy = origin
    sx, sy = scale
    px, py = padding
    return [Detection(((d.box[0] - px) / sx + ox, (d.box[1] - py) / sy + oy,
                       (d.box[2] - px) / sx + ox, (d.box[3] - py) / sy + oy),
                      d.pattern, d.score) for d in detections]


def assemble_page(image: str, id: str, image_size: tuple[int, int],
                  detections: list[Detection]) -> Annotation:
    """NMS then geometry-only line/space assembly, with midpoint cell centres.

    Only predicted box extents and centres enter the existing line linker. No
    annotation, reference pitch, regions, scale or old model is accepted. All
    output cells are recto, ordered by (line, col); dots are not fabricated.
    """
    if len(image_size) != 2 or any(isinstance(v, bool) or not isinstance(v, Integral)
                                  or v <= 0 for v in image_size):
        raise ValueError("image_size must contain positive integer width and height")
    kept = sorted(merge_detections(detections), key=lambda d: (d.box, d.pattern))
    cells = [Cell(center=((d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2),
                  dots=d.pattern, box=d.box, score=d.score) for d in kept]
    widths = [d.box[2] - d.box[0] for d in kept]
    heights = [d.box[3] - d.box[1] for d in kept]
    line_of, slot_of, info = link_lines(np.array([c.center for c in cells]),
                                      float(np.median(widths)) if widths else 1.,
                                      float(np.median(heights)) if heights else 1.)
    lines = lines_from_slots(cells, slot_of, line_of)
    cells.sort(key=lambda c: (c.line, c.col))
    return Annotation(id=id, image=image, image_size=image_size, source="prediction",
                      cells=cells, lines=lines,
                      meta={"layout": "predicted-boxes-link-lines", **info})

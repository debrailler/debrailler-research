"""Public cell detector supervision, in EXIF-oriented pixel coordinates.

One nonblank recto cell is one of 63 classes. Boxes describe full footprints
centred on the canonical lattice centre, not the bounding box of visible dots.
Verso is not a target. Explicit unknown boxes and clipped footprints are ignored;
known empty recto pages remain valid background examples. There is no resizing or
geometric augmentation here. Consumers must honor ``ignore`` in their actual loss.

Every target dictionary contains ``boxes`` float32[N,4], ``classes`` int64[N] and
``ignore`` float32[M,4]. Boxes use xyxy pixel edges (positive-area intersection;
edge contact alone does not intersect). Tile output is local pixels, not normalized.
"""

from __future__ import annotations

from numbers import Integral

import numpy as np

from .annotation import Annotation, load_image
from .dsbi import deskew_matrix, to_original


def _integer(value, name: str, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} out of range: {value}")
    return int(value)


def pattern_to_class(pattern: int) -> int:
    """Map the 63 nonblank six-dot patterns to contiguous detector classes."""
    return _integer(pattern, "pattern", 1, 63) - 1


def class_to_pattern(class_id: int) -> int:
    """Inverse of :func:`pattern_to_class`."""
    return _integer(class_id, "class", 0, 62) + 1


def _targets(boxes=(), classes=(), ignore=()) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {"classes": np.asarray(classes, dtype=np.int64)}
    for key, values in (("boxes", boxes), ("ignore", ignore)):
        array = np.asarray(values, dtype=np.float64).reshape(-1, 4)
        if not np.isfinite(array).all() or np.any(np.abs(array) > np.finfo(np.float32).max):
            raise ValueError(f"{key} exceed finite float32 coordinates")
        array = array.astype(np.float32)
        if np.any(array[:, 2:] <= array[:, :2]):
            raise ValueError(f"{key} lose positive area in float32 coordinates")
        result[key] = array
    return result


def _vector(value, length: int, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != (length,) or array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain {length} numeric coordinates")
    array = array.astype(np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _box(value) -> np.ndarray:
    box = _vector(value, 4, "box")
    if np.any(box[2:] <= box[:2]):
        raise ValueError("box must have positive width and height")
    return box


def _image_size(value) -> tuple[int, int]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError("image_size must be (width, height)")
    return (_integer(value[0], "width", 1), _integer(value[1], "height", 1))


def build_targets(ann: Annotation) -> dict[str, np.ndarray]:
    """Build absolute xyxy footprints without clipping or mutating annotations.

    Angelina uses the existing width/height at ``Cell.center``. DSBI requires
    the original sibling ``<image-stem>+recto.txt`` grid; it verifies source-order
    pattern/centre correspondence and transforms all four footprint corners.
    Local x pitch is the paired-column difference; y pitch is half the outer-row
    difference. The footprint is 1.82 x 2.76 pitches centred on the middle row.

    Unsupported sources, unlabelled geometry and region-restricted transcription
    annotations fail closed. Partial/unknown supervision must use ``ann.ignore``.
    Image-boundary clipping is handled by ``tile_targets(..., image_size=...)``.
    """
    if ann.source not in ("angelina", "dsbi"):
        raise ValueError("only public Angelina/DSBI geometry is supported")
    if not ann.geometry_labelled:
        raise ValueError("unlabelled geometry cannot supply negative supervision")
    if ann.regions is not None:
        raise ValueError("region-restricted annotations are unsupported; encode unknown boxes in ignore")
    _image_size(ann.image_size)
    dsbi_extents = iter(_dsbi_extents(ann)) if ann.source == "dsbi" else None
    boxes, classes = [], []
    for cell in ann.cells:
        pattern_to_class(cell.dots)
        if cell.side not in ("recto", "verso"):
            raise ValueError("cell side must be recto or verso")
        cx, cy = _vector(cell.center, 2, "center")
        if cell.side == "verso":
            continue
        if dsbi_extents is not None:
            hw, hh = next(dsbi_extents) / 2
        else:
            left, top, right, bottom = _box(cell.box)
            hw, hh = (right - left) / 2, (bottom - top) / 2
        boxes.append((cx - hw, cy - hh, cx + hw, cy + hh))
        classes.append(pattern_to_class(cell.dots))
    ignore = [_box(box) for box in (ann.ignore if ann.ignore is not None else [])]
    return _exclude_ignored(boxes, classes, ignore)


def _dsbi_extents(ann: Annotation) -> list[np.ndarray]:
    image = ann.image_path()
    path = image.with_name(image.stem + "+recto.txt")
    try:
        text = path.read_text().strip()
    except OSError as exc:
        raise ValueError(f"DSBI original recto grid unavailable: {path}") from exc
    recto = ann.recto_cells()
    if not text:
        if recto:
            raise ValueError("DSBI empty recto grid disagrees with annotation")
        return []
    lines = text.splitlines()
    if len(lines) < 3:
        raise ValueError("DSBI grid needs angle, x coordinates and y coordinates")
    angle = float(lines[0])
    xs, ys = [float(v) for v in lines[1].split()], [float(v) for v in lines[2].split()]
    if not np.isfinite(angle) or not xs or not ys or len(xs) % 2 or len(ys) % 3:
        raise ValueError("invalid DSBI angle/grid dimensions")
    if (not np.isfinite(xs + ys).all() or np.any(np.diff(xs) <= 0)
            or np.any(np.diff(ys) <= 0)):
        raise ValueError("DSBI grid coordinates must be finite and increasing")
    grid_cells, seen = [], set()
    for line in lines[3:]:
        if not line.strip():
            continue
        values = [int(v) for v in line.split()]
        if len(values) != 8 or any(v not in (0, 1) for v in values[2:]):
            raise ValueError("DSBI cell needs row, col and six binary dots")
        row, col = values[0] - 1, values[1] - 1
        if not (0 <= row < len(ys)//3 and 0 <= col < len(xs)//2) or (row, col) in seen:
            raise ValueError("DSBI cell index out of range or duplicated")
        seen.add((row, col))
        pattern = sum(bit << k for k, bit in enumerate(values[2:]))
        if pattern:
            grid_cells.append((row, col, pattern))
    if len(grid_cells) != len(recto):
        raise ValueError("DSBI grid/annotation recto cell count differs")
    matrix = deskew_matrix(*ann.image_size, angle)
    extents = []
    for cell, (row, col, pattern) in zip(recto, grid_cells):
        x0, x1 = xs[2 * col:2 * col + 2]
        y0, y1, y2 = ys[3 * row:3 * row + 3]
        cx, cy = (x0 + x1) / 2, y1
        original_center = to_original(np.array([[cx, cy]]), matrix)[0]
        # Existing source conversion rounds each centre coordinate to 0.01 px.
        if (pattern != cell.dots or not np.allclose(
                _vector(cell.center, 2, "center"), original_center, atol=0.0051, rtol=0)):
            raise ValueError("DSBI grid/annotation pattern or centre disagrees")
        hw, hh = 0.91 * (x1 - x0), 1.38 * (y2 - y0) / 2
        corners = np.array([[cx-hw, cy-hh], [cx+hw, cy-hh],
                            [cx+hw, cy+hh], [cx-hw, cy+hh]])
        transformed = to_original(corners, matrix)
        extents.append(np.ptp(transformed, axis=0))
    return extents


def _exclude_ignored(boxes, classes, ignore) -> dict[str, np.ndarray]:
    """Expand unknown coverage to full overlapping targets, to a fixed point."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    classes = np.asarray(classes, dtype=np.int64)
    ignore = list(ignore)
    keep = np.ones(len(boxes), dtype=bool)
    pending = 0
    while pending < len(ignore):
        region = np.asarray(ignore[pending])
        hit = keep & np.all(boxes[:, 2:] > region[:2], axis=1) & np.all(
            boxes[:, :2] < region[2:], axis=1)
        ignore.extend(boxes[hit])
        keep[hit] = False
        pending += 1
    return _targets(boxes[keep], classes[keep], ignore)


def tile_origins(width: int, height: int, size: int = 1024,
                 overlap: int = 256) -> list[tuple[int, int]]:
    """Row-major fixed-size windows with final origins anchored to page edges."""
    width, height = _image_size((width, height))
    size = _integer(size, "size", 1)
    overlap = _integer(overlap, "overlap", 0, size - 1)

    def axis(length):
        edge = max(0, length - size)
        starts = list(range(0, edge + 1, size - overlap))
        if starts[-1] != edge:
            starts.append(edge)
        return starts

    return [(x, y) for y in axis(height) for x in axis(width)]


def _origin(origin) -> tuple[int, int]:
    if not isinstance(origin, (tuple, list)) or len(origin) != 2:
        raise ValueError("origin must be an (x, y) integer pair")
    return _integer(origin[0], "origin x", 0), _integer(origin[1], "origin y", 0)


def _validated_targets(targets) -> dict[str, np.ndarray]:
    if not isinstance(targets, dict) or set(targets) != {"boxes", "classes", "ignore"}:
        raise ValueError("targets must have boxes, classes and ignore")
    arrays = {}
    for key in ("boxes", "ignore"):
        value = np.asarray(targets[key])
        if value.ndim != 2 or value.shape[1] != 4 or value.dtype.kind not in "fiu":
            raise ValueError(f"{key} must have numeric shape (N, 4)")
        value = value.astype(np.float64)
        if not np.isfinite(value).all() or np.any(value[:, 2:] <= value[:, :2]):
            raise ValueError(f"{key} must be finite positive-area xyxy boxes")
        arrays[key] = value
    classes = np.asarray(targets["classes"])
    if classes.shape != (len(arrays["boxes"]),) or classes.dtype.kind not in "iu":
        raise ValueError("classes must be an integer vector matching boxes")
    if np.any(classes < 0) or np.any(classes > 62):
        raise ValueError("classes must be in 0..62")
    arrays["classes"] = classes.astype(np.int64)
    return arrays


def tile_targets(targets: dict[str, np.ndarray], origin: tuple[int, int],
                 size: int = 1024, image_size: tuple[int, int] | None = None
                 ) -> dict[str, np.ndarray]:
    """Translate to tile-local pixels; partial footprints are ignore, not targets."""
    size = _integer(size, "size", 1)
    x, y = _origin(origin)
    targets = _validated_targets(targets)
    offset = np.array([x, y, x, y])
    boxes, classes, ignore = [], [], []
    valid_w = valid_h = size
    if image_size is not None:
        width, height = _image_size(image_size)
        valid_w, valid_h = min(size, max(0, width-x)), min(size, max(0, height-y))
        if valid_w < size:
            ignore.append(np.array([valid_w, 0, size, size]))
        if valid_h < size and valid_w > 0:
            ignore.append(np.array([0, valid_h, valid_w, size]))
    limit = np.array([valid_w, valid_h, valid_w, valid_h])
    for region in targets["ignore"]:
        clipped = np.clip(region - offset, 0, size)
        if np.all(clipped[2:] > clipped[:2]):
            ignore.append(clipped)
    for box, class_id in zip(targets["boxes"], targets["classes"]):
        local = box - offset
        clipped = np.clip(local, 0, limit)
        if not np.all(clipped[2:] > clipped[:2]):
            continue
        if np.array_equal(clipped, local):
            boxes.append(local)
            classes.append(class_id)
        else:
            ignore.append(clipped)
    return _exclude_ignored(boxes, classes, ignore)


def prepare_tile(ann: Annotation, origin: tuple[int, int], size: int = 1024
                 ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load canonical RGB pixels, crop without augmentation, and pad with 114.

    Output is uint8 HWC. Coordinates remain in pixels, never YOLO-normalized.
    Source images and annotations are never changed.
    """
    size = _integer(size, "size", 1)
    x, y = _origin(origin)
    targets = tile_targets(build_targets(ann), origin, size, ann.image_size)
    with load_image(ann.image_path(), mode="RGB") as image:
        if image.size != tuple(ann.image_size):
            raise ValueError("annotation image_size disagrees with EXIF-oriented image")
        pixels = np.asarray(image)
    height, width = pixels.shape[:2]
    tile = np.full((size, size, 3), 114, dtype=np.uint8)
    valid_w, valid_h = min(size, max(0, width-x)), min(size, max(0, height-y))
    tile[:valid_h, :valid_w] = pixels[y:y+valid_h, x:x+valid_w]
    return tile, targets

"""DSBI loader (github.com/yeluo1994/DSBI).

Each page `<name>.jpg` is a skewed 200 dpi scan. `<name>+recto.txt` and
`<name>+verso.txt` give, per side: the skew angle, the x positions of the
vertical grid lines (two per cell column), the y positions of the horizontal
grid lines (three per cell row), then `row col d1..d6` per cell, 1-based.

Verified on 2026-10-26 (see RESULTS.md):
- Grid coordinates are in that side's deskewed image `<name>+<side>.jpg`, which
  is the original rotated by the README's `imageRotate(src, dst, -angle)`.
  We map them back into the original scan, so both sides share one frame.
- Dots 1-3 lie on the image-left line of their column pair on both sides, so
  verso cells are numbered as seen in the image, not as read from the back.
- 4 pages have an empty verso file (M+1, FM+13, SVNGCB1+1, SVNGCB2+1) and the
  next scan of each has an empty recto: it is the back of the same sheet, and
  its verso cells are the first page's recto cells mirrored, all of them. So
  "empty" means "no dots on that side", and both sides count as labelled.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .annotation import ROOT, Annotation, Cell, Dot, image_size, lines_from_slots
from .braille import DOT_OFFSETS

DSBI = ROOT / "data" / "DSBI"

# Train pages held out for validation: every 5th of each book's sorted train pages.
VAL_EVERY = 5

# The 30 official test pages that Angelina Reader's paper also kept for testing
# (its test_li2 list, github.com/IlyaOvodov/DSBI). Its model trained on 48 of the
# other 58 official test pages and validated on 10, so compare with it here only.
LI2_TEST = Path(__file__).with_name("dsbi_test_li2.txt")


def parse_side(path: Path):
    """-> (angle, xs, ys, cells) or None if the file is empty. cells: (row, col, dots) 0-based."""
    text = path.read_text().strip()
    if not text:
        return None
    lines = text.split("\n")
    angle = float(lines[0])
    xs = [float(v) for v in lines[1].split()]
    ys = [float(v) for v in lines[2].split()]
    if len(xs) % 2 or len(ys) % 3:
        raise ValueError(f"{path}: grid line counts {len(xs)}, {len(ys)}")
    cells = []
    for ln in lines[3:]:
        if ln.strip():
            r, c, *d = map(int, ln.split())
            cells.append((r - 1, c - 1, sum(1 << k for k in range(6) if d[k])))
    return angle, xs, ys, cells


def deskew_matrix(w: int, h: int, angle: float) -> np.ndarray:
    """2x3 affine taking original-scan pixels to the deskewed image (DSBI README's imageRotate)."""
    a = math.radians(angle)
    al, be = math.cos(a), math.sin(a)
    cx, cy = w / 2.0, h / 2.0
    m = np.array([[al, be, (1 - al) * cx - be * cy], [-be, al, be * cx + (1 - al) * cy]])
    s, c = abs(math.sin(a)), abs(math.cos(a))
    out_w, out_h = h * s + w * c, w * s + h * c
    # cvRound rounds half away from zero; these are never negative.
    m[0, 2] += math.floor((out_w - w) / 2 + 0.5)
    m[1, 2] += math.floor((out_h - h) / 2 + 0.5)
    return m


def to_original(points: np.ndarray, m: np.ndarray) -> np.ndarray:
    return (points - m[:, 2]) @ np.linalg.inv(m[:, :2]).T


def split_lists(root: Path = DSBI) -> dict[str, str]:
    """name (path relative to DSBI/data without .jpg) -> train | val | test."""
    out = {}
    for split in ("train", "test"):
        names = [ln.strip().replace("\\", "/")[: -len(".jpg")]
                 for ln in (root / f"{split}.txt").read_text().splitlines() if ln.strip()]
        if split == "train":
            by_book: dict[str, list[str]] = {}
            for n in names:
                by_book.setdefault(n.split("/")[0], []).append(n)
            for book in by_book.values():
                for i, n in enumerate(sorted(book, key=_natural)):
                    out[n] = "val" if i % VAL_EVERY == VAL_EVERY - 1 else "train"
        else:
            out.update((n, "test") for n in names)
    return out


def _natural(s: str):
    import re
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def load(name: str, split: str, *, root: Path = DSBI) -> Annotation:
    img = root / "data" / f"{name}.jpg"
    w, h = image_size(img)
    cells: list[Cell] = []
    dots: list[Dot] = []
    recto_slots, recto_lines, recto_idx = [], [], []
    scale = None
    for side in ("recto", "verso"):
        parsed = parse_side(root / "data" / f"{name}+{side}.txt")
        if parsed is None or not parsed[3]:
            continue
        angle, xs, ys, grid_cells = parsed
        m = deskew_matrix(w, h, angle)
        for r, c, d in grid_cells:
            if d == 0:  # 98 labelled cells have no dots: a blank slot, not a cell
                continue
            x0, x1 = xs[2 * c], xs[2 * c + 1]
            y0, y2 = ys[3 * r], ys[3 * r + 2]
            ci = len(cells)
            centre = to_original(np.array([[(x0 + x1) / 2, ys[3 * r + 1]]]), m)[0]
            corners = to_original(np.array([[x0, y0], [x1, y2]]), m)
            cells.append(Cell(center=(round(centre[0], 2), round(centre[1], 2)), dots=d, side=side,
                              box=tuple(round(v, 2) for v in (*corners[0], *corners[1]))))
            for k in range(1, 7):
                if d >> (k - 1) & 1:
                    gx = x0 if DOT_OFFSETS[k][0] < 0 else x1
                    gy = ys[3 * r + int(DOT_OFFSETS[k][1]) + 1]
                    p = to_original(np.array([[gx, gy]]), m)[0]
                    dots.append(Dot(xy=(round(p[0], 2), round(p[1], 2)), side=side, cell=ci, pos=k))
            if side == "recto":
                recto_idx.append(ci)
                recto_slots.append(c)
                recto_lines.append(r)
        if side == "recto" or scale is None:
            xs_a, ys_a = np.array(xs), np.array(ys)
            scale = {
                "dot_pitch": round(float(np.median(np.concatenate(
                    [xs_a[1::2] - xs_a[0::2], np.diff(ys_a.reshape(-1, 3), axis=1).ravel()]))), 2),
                "cell_pitch": round(float(np.median(np.diff(xs_a[0::2]))), 2) if len(xs) > 2 else None,
                "line_pitch": round(float(np.median(np.diff(ys_a[0::3]))), 2) if len(ys) > 3 else None,
            }
    recto = [cells[i] for i in recto_idx]
    lines = lines_from_slots(recto, recto_slots, recto_lines)
    return Annotation(
        id=f"dsbi/{name}", image=str(img.relative_to(ROOT) if img.is_relative_to(ROOT) else img.resolve()), image_size=(w, h), source="dsbi",
        split=split, lang="zh", kind="scan", writing="printed", geometry_labelled=True,
        verso_labelled=True, cells=cells, dots=dots, lines=lines, scale=scale,
        meta={"has_recto": bool(recto)},
    )


def load_all(root: Path = DSBI):
    for name, split in sorted(split_lists(root).items(), key=lambda kv: _natural(kv[0])):
        yield load(name, split, root=root)

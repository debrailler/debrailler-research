"""Angelina Braille Images Dataset loader (github.com/IlyaOvodov/AngelinaDataset, v1.1).

Labels are one box per front-side cell: `left;top;right;bottom;label`,
normalized to [0, 1], label = 6-bit dots. There are no dot positions and no
lines, so both are derived here:

- Dots: fixed positions inside the box, fitted per group on 2026-10-26 by
  averaging local image contrast in box coordinates over cells with and
  without each dot (see RESULTS.md). The `uploaded` test set was boxed more
  tightly than the rest (box h/w ≈ 2.0 vs ≈ 1.5), hence its own constants.
- Lines: cells are linked to their right-hand neighbour after removing the
  page's skew; chains become lines, ordered top to bottom. Word gaps come from
  neighbour distances in cell pitches.

Back-side dents are visible in the photos but never labelled.
"""

from __future__ import annotations

import json
import math
import unicodedata
from pathlib import Path

import numpy as np

from .annotation import ROOT, Annotation, Cell, Dot, image_size, lines_from_slots
from .braille import DOT_OFFSETS

ANGELINA = ROOT / "data" / "AngelinaDataset"

# Longest gap linked within one line, in box widths (about 6 cell pitches);
# wider gaps start a new line, e.g. across the gutter of a two-page spread.
MAX_GAP = 10

# group -> (u of left and right dot columns, v of the three dot rows), as a
# fraction of box width / height measured from the box's left / top edge.
DOT_LAYOUT = {
    "books": ((0.225, 0.775), (0.176, 0.549, 0.900)),
    "handwritten": ((0.267, 0.800), (0.199, 0.550, 0.877)),
    "uploaded": ((0.133, 0.900), (0.100, 0.477, 0.875)),
}

LISTS = {
    "books": {"train": "train.txt", "val": "val.txt"},
    "handwritten": {"train": "train.txt", "val": "val.txt"},
    "not_braille": {"train": "train.txt"},
    "uploaded": {"test": "test.txt"},
}


def read_csv(path: Path) -> np.ndarray:
    rows = [ln.split(";") for ln in path.read_text().splitlines() if ln.strip()]
    return np.array([[float(v) for v in r] for r in rows]).reshape(-1, 5)


def image_lang(json_path: Path) -> str:
    """'ru' unless the LabelMe letters are mostly Latin."""
    if not json_path.exists():
        return "ru"
    labels = [s["label"] for s in json.loads(json_path.read_text())["shapes"]]
    def count(script):
        return sum(any(script in unicodedata.name(ch, "") for ch in lab) for lab in labels)
    return "unknown" if count("LATIN") > count("CYRILLIC") else "ru"


def link_lines(centers: np.ndarray, box_w: float, box_h: float):
    """Group cell centres into text lines.

    Returns (line_of, slot_of, info): line index per cell in reading order,
    slot (position along the line in cell pitches) per cell, and the skew and
    cell pitch that were used.
    """
    n = len(centers)
    if n == 0:
        return [], [], {"skew_deg": 0.0, "cell_pitch": None}
    # Skew: angle to the nearest neighbour on the right, as a page median and
    # as a local median over nearby cells (curled pages bend their lines).
    angle = np.full(n, np.nan)
    for i in range(n):
        d = centers - centers[i]
        ok = (d[:, 0] > 0.3 * box_w) & (d[:, 0] < 2.5 * box_w) & (np.abs(d[:, 1]) < 0.5 * box_h)
        if ok.any():
            j = np.flatnonzero(ok)[np.argmin(d[ok, 0])]
            angle[i] = math.atan2(d[j, 1], d[j, 0])
    has = ~np.isnan(angle)
    skew = float(np.median(angle[has])) if has.any() else 0.0
    local = np.full(n, skew)
    for i in range(n):
        near = has & (np.hypot(*(centers - centers[i]).T) < 8 * box_w)
        if near.sum() >= 5:
            local[i] = np.median(angle[near])

    # Link each cell to its best right-hand neighbour on the same line,
    # measured along that cell's local line direction.
    right = np.full(n, -1)
    cost = np.full(n, np.inf)
    for i in range(n):
        d = centers - centers[i]
        c, s = math.cos(local[i]), math.sin(local[i])
        along, across = d[:, 0] * c + d[:, 1] * s, d[:, 1] * c - d[:, 0] * s
        ok = (along > 0.3 * box_w) & (along < MAX_GAP * box_w) & \
             (np.abs(across) < 0.4 * box_h + 0.03 * along)
        if ok.any():
            js = np.flatnonzero(ok)
            k = along[js] + 4 * np.abs(across[js])
            right[i], cost[i] = js[np.argmin(k)], k.min()
    # A cell can have only one left-hand neighbour: keep the cheapest link.
    left = np.full(n, -1)
    for i in np.argsort(cost):
        j = right[i]
        if j >= 0 and left[j] < 0:
            left[j] = i
        else:
            right[i] = -1

    dist = lambda a, b: float(np.hypot(*(centers[b] - centers[a])))
    gaps = [dist(i, right[i]) for i in range(n) if right[i] >= 0]
    pitch = _cell_pitch(np.array(gaps), box_w)
    # y after rotating the page by -skew, to order lines top to bottom
    y_deskewed = centers[:, 1] * math.cos(skew) - centers[:, 0] * math.sin(skew)
    chains = []
    for start in np.flatnonzero(left < 0):
        chain, i = [], start
        while i >= 0:
            chain.append(i)
            i = right[i]
        chains.append(chain)
    chains.sort(key=lambda ch: np.median(y_deskewed[ch]))
    line_of, slot_of = [0] * n, [0] * n
    for ln, chain in enumerate(chains):
        slot = 0
        for a, b in zip([None] + chain[:-1], chain):
            if a is not None:
                slot += max(1, round(dist(a, b) / pitch))
            line_of[b], slot_of[b] = ln, slot
    return line_of, slot_of, {"skew_deg": round(math.degrees(skew), 2), "cell_pitch": round(pitch, 2)}


def _cell_pitch(gaps: np.ndarray, box_w: float) -> float:
    """Cell pitch from right-neighbour distances: the typical gap between adjacent cells."""
    if len(gaps) == 0:
        return 1.6 * box_w
    near = gaps[gaps < 1.5 * np.percentile(gaps, 25)]
    return float(np.median(near if len(near) else gaps))


def load(group: str, rel: str, split: str, *, root: Path = ANGELINA) -> Annotation:
    img = root / group / rel
    w, h = image_size(img)
    rows = read_csv(img.with_suffix(".csv"))
    cells: list[Cell] = []
    dots: list[Dot] = []
    scale = None
    lines: list[str] = []
    meta: dict = {"group": group}
    if len(rows):
        (ul, ur), vrows = DOT_LAYOUT[group]
        boxes = rows[:, :4] * [w, h, w, h]
        bw = float(np.median(boxes[:, 2] - boxes[:, 0]))
        bh = float(np.median(boxes[:, 3] - boxes[:, 1]))
        for (l, t, r, b), lab in zip(boxes, rows[:, 4].astype(int)):
            ci = len(cells)
            cx = l + (ul + ur) / 2 * (r - l)
            cy = t + vrows[1] * (b - t)
            cells.append(Cell(center=(round(cx, 2), round(cy, 2)), dots=int(lab),
                              box=(round(l, 2), round(t, 2), round(r, 2), round(b, 2))))
            for k in range(1, 7):
                if lab >> (k - 1) & 1:
                    u = ul if DOT_OFFSETS[k][0] < 0 else ur
                    v = vrows[int(DOT_OFFSETS[k][1]) + 1]
                    dots.append(Dot(xy=(round(l + u * (r - l), 2), round(t + v * (b - t), 2)), cell=ci, pos=k))
        line_of, slot_of, info = link_lines(np.array([c.center for c in cells]), bw, bh)
        lines = lines_from_slots(cells, slot_of, line_of)
        meta.update(info)
        dot_pitch = ((ur - ul) * bw + (vrows[2] - vrows[0]) / 2 * bh) / 2
        rows_y = {}
        for c in cells:
            rows_y.setdefault(c.line, []).append(c.center[1])
        line_y = sorted(float(np.median(v)) for v in rows_y.values())
        scale = {"dot_pitch": round(dot_pitch, 2), "cell_pitch": info["cell_pitch"],
                 "line_pitch": round(float(np.median(np.diff(line_y))), 2) if len(line_y) > 1 else None}
    writing = {"books": "printed", "not_braille": "printed"}.get(group, "unknown")
    return Annotation(
        id=f"angelina/{group}/{rel[: -len('.jpg')]}", image=str(img.relative_to(ROOT) if img.is_relative_to(ROOT) else img.resolve()), image_size=(w, h),
        source="angelina", split=split, lang="none" if group == "not_braille" else image_lang(img.with_suffix(".json")),
        kind="photo", writing=writing, geometry_labelled=True, verso_labelled=False,
        cells=cells, dots=dots, lines=lines, scale=scale,
        tags=["negative"] if group == "not_braille" else [], meta=meta,
    )


def entries(root: Path = ANGELINA):
    """(group, path relative to the group dir, split) for every listed image."""
    for group, lists in LISTS.items():
        for split, fname in lists.items():
            for ln in (root / group / fname).read_text().splitlines():
                if ln.strip():
                    yield group, ln.strip().replace("\\", "/"), split


def load_all(root: Path = ANGELINA):
    for group, rel, split in entries(root):
        yield load(group, rel, split, root=root)

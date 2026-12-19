"""Braille 6-bit cell geometry, canonical 1..63 class mapping, and line assembly."""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np

from . import braille


def _build_class_maps() -> tuple[dict[str, tuple[int, ...]], dict[str, int], dict[int, str]]:
    id_to_dots: dict[str, tuple[int, ...]] = {}
    id_to_mask: dict[str, int] = {}
    mask_to_id: dict[int, str] = {}
    idx = 1
    for k in range(1, 7):
        for dots in itertools.combinations((1, 2, 3, 4, 5, 6), k):
            cid = str(idx)
            mask = braille.from_dot_list(dots)
            id_to_dots[cid] = dots
            id_to_mask[cid] = mask
            mask_to_id[mask] = cid
            idx += 1
    assert len(id_to_mask) == 63
    return id_to_dots, id_to_mask, mask_to_id


CLASS_ID_TO_DOTS, CLASS_ID_TO_MASK, MASK_TO_CLASS_ID = _build_class_maps()
CLASS_ID_TO_CHAR: dict[str, str] = {cid: braille.to_char(mask) for cid, mask in CLASS_ID_TO_MASK.items()}


def class_id_to_mask(cid: str | int) -> int:
    key = str(cid).strip()
    if key not in CLASS_ID_TO_MASK:
        raise ValueError(f"invalid Braille class id: {cid!r}")
    return CLASS_ID_TO_MASK[key]


def mask_to_class_id(mask: int) -> str:
    if mask not in MASK_TO_CLASS_ID:
        raise ValueError(f"invalid non-empty 6-bit Braille mask: {mask}")
    return MASK_TO_CLASS_ID[mask]


def horizontal_flip(mask: int) -> int:
    """Horizontal image reflection swaps left/right columns: 1↔4, 2↔5, 3↔6."""
    return braille.mirror(mask)


def vertical_flip(mask: int) -> int:
    """Vertical image reflection swaps top/bottom rows: 1↔3, 4↔6 (2, 5 unchanged)."""
    return braille.mirror(braille.rotate180(mask))


@dataclass(frozen=True)
class CellBox:
    x0: float
    y0: float
    x1: float
    y1: float
    class_id: str
    mask: int

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def char(self) -> str:
        return braille.to_char(self.mask)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["char"] = self.char
        return d


def _effective_x_span(cell: CellBox, nom_w: float) -> tuple[float, float]:
    """Expand 1-column Braille cells to their full 2-column horizontal footprint."""
    has_left = bool(cell.mask & 0b000111)
    has_right = bool(cell.mask & 0b111000)
    if has_left and has_right:
        return cell.x0, cell.x1
    w = max(cell.width, nom_w)
    if has_left and not has_right:
        return cell.x0, max(cell.x1, cell.x0 + w)
    if has_right and not has_left:
        return min(cell.x0, cell.x1 - w), cell.x1
    return cell.x0, cell.x1


def cells_to_lines(cells: list[CellBox], space_gap_factor: float = 0.85) -> list[str]:
    """Convert cell boxes within a region into reading-order Unicode Braille lines."""
    if not cells:
        return []
    hs = [c.height for c in cells if c.height > 0]
    h_med = float(np.median(hs)) if hs else 1.0
    two_col_ws = [c.width for c in cells if (c.mask & 0b000111) and (c.mask & 0b111000) and c.width > 0]
    nom_w = float(np.median(two_col_ws)) if two_col_ws else 0.65 * h_med

    sorted_y = sorted(cells, key=lambda c: c.cy)
    rows: list[list[CellBox]] = []
    row_ys: list[float] = []
    for c in sorted_y:
        placed = False
        for i, ry in enumerate(row_ys):
            if abs(c.cy - ry) <= 0.55 * h_med:
                rows[i].append(c)
                row_ys[i] = float(np.mean([x.cy for x in rows[i]]))
                placed = True
                break
        if not placed:
            rows.append([c])
            row_ys.append(c.cy)

    order = sorted(range(len(rows)), key=lambda i: row_ys[i])
    lines: list[str] = []
    for idx in order:
        row = sorted(rows[idx], key=lambda c: c.cx)
        chars: list[str] = [row[0].char]
        prev_l, prev_r = _effective_x_span(row[0], nom_w)
        for cur in row[1:]:
            cur_l, cur_r = _effective_x_span(cur, nom_w)
            gap = cur_l - prev_r
            if gap > space_gap_factor * nom_w:
                chars.append(" ")
            chars.append(cur.char)
            prev_l, prev_r = cur_l, cur_r
        lines.append("".join(chars))
    return lines


def connected_components(ids: list[str], edges: Iterable[tuple[str, str]]) -> dict[str, int]:
    """Deterministic union-find connected component IDs for leakage-free splitting."""
    parent = {x: x for x in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    roots = sorted({find(x) for x in ids})
    root_to_idx = {r: i for i, r in enumerate(roots)}
    return {x: root_to_idx[find(x)] for x in ids}

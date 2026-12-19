"""Common Braille page annotation format for ground truth and predictions."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PIL import Image, ImageOps

from . import braille

ROOT = Path(os.environ.get("DEBRAILLER_DATA_ROOT", Path(__file__).resolve().parents[1]))

SIDES = ("recto", "verso")


@dataclass
class Cell:
    center: tuple[float, float]
    dots: int
    side: str = "recto"
    line: int | None = None
    col: int | None = None
    box: tuple[float, float, float, float] | None = None  # left, top, right, bottom
    score: float | None = None  # predictions only


@dataclass
class Dot:
    xy: tuple[float, float]
    side: str = "recto"
    cell: int | None = None  # index into Annotation.cells
    pos: int | None = None  # 1..6 within that cell


@dataclass
class Region:
    quad: list[tuple[float, float]] | None
    lines: list[str]
    page: str | None = None


@dataclass
class Annotation:
    id: str
    image: str  # relative to ROOT (or absolute)
    image_size: tuple[int, int]  # width, height after EXIF orientation
    source: str  # dsbi | angelina | commons | synthetic | prediction
    split: str = "test"  # train | val | test
    lang: str = "unknown"  # zh | ru | en | de | unknown
    kind: str = "photo"  # scan | photo
    writing: str = "unknown"  # printed | slate | perkins | unknown
    geometry_labelled: bool = False
    verso_labelled: bool = False
    cells: list[Cell] = field(default_factory=list)
    dots: list[Dot] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    regions: list[Region] | None = None
    scale: dict | None = None  # dot_pitch, cell_pitch, line_pitch in px
    tags: list[str] = field(default_factory=list)
    ignore: list[tuple[float, float, float, float]] | None = None
    meta: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        d = asdict(self)
        for c in d["cells"]:
            for k in ("box", "score", "line", "col"):
                if c[k] is None:
                    del c[k]
        for p in d["dots"]:
            for k in ("cell", "pos"):
                if p[k] is None:
                    del p[k]
        if d["regions"] is None:
            del d["regions"]
        if d["ignore"] is None:
            del d["ignore"]
        return d

    @classmethod
    def from_json(cls, d: dict) -> Annotation:
        d = dict(d)
        d["image_size"] = tuple(d["image_size"])
        d["cells"] = [
            Cell(**{**c, "center": tuple(c["center"]), **({"box": tuple(c["box"])} if c.get("box") else {})})
            for c in d.get("cells", [])
        ]
        d["dots"] = [Dot(**{**p, "xy": tuple(p["xy"])}) for p in d.get("dots", [])]
        if d.get("regions") is not None:
            d["regions"] = [
                Region(**{**r, "quad": [tuple(q) for q in r["quad"]] if r.get("quad") else None})
                for r in d["regions"]
            ]
        if d.get("ignore") is not None:
            d["ignore"] = [tuple(b) for b in d["ignore"]]
        return cls(**d)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), ensure_ascii=False, separators=(",", ":")) + "\n")

    @classmethod
    def load(cls, path: Path) -> Annotation:
        return cls.from_json(json.loads(Path(path).read_text()))

    def image_path(self) -> Path:
        p = Path(self.image)
        return p if p.is_absolute() else ROOT / p

    def recto_cells(self) -> list[Cell]:
        return [c for c in self.cells if c.side == "recto"]

    def check(self) -> None:
        """Raise if `cells` and `lines` disagree."""
        by_line: dict[int, list[Cell]] = {}
        for c in self.cells:
            if c.side not in SIDES:
                raise ValueError(f"{self.id}: bad side {c.side!r}")
            if c.line is not None:
                by_line.setdefault(c.line, []).append(c)
        for i, cells in by_line.items():
            if i >= len(self.lines):
                raise ValueError(f"{self.id}: cell on line {i}, only {len(self.lines)} lines")
            chars = self.lines[i].replace(" ", "")
            cells.sort(key=lambda c: c.col)
            if [c.col for c in cells] != list(range(len(chars))) or "".join(
                braille.to_char(c.dots) for c in cells
            ) != chars:
                raise ValueError(f"{self.id}: line {i} does not match its cells")
        for p in self.dots:
            if p.cell is not None and p.pos is not None:
                if not self.cells[p.cell].dots >> (p.pos - 1) & 1:
                    raise ValueError(f"{self.id}: dot {p} not set in its cell")


def read_set(name: str) -> list[Path]:
    """Annotation paths of a named set (`data/sets/<name>.txt`)."""
    p = ROOT / "data" / "sets" / f"{name}.txt"
    if p.exists():
        return [ROOT / ln for ln in p.read_text().splitlines() if ln.strip()]
    raise FileNotFoundError(f"no set named {name!r}; run scripts/prepare_public_annotations.py")


def load_image(path: Path, mode: str = "RGB") -> Image.Image:
    """Open an image as displayed (EXIF orientation applied)."""
    im = ImageOps.exif_transpose(Image.open(path))
    return im.convert(mode)


def image_size(path: Path) -> tuple[int, int]:
    im = Image.open(path)
    w, h = im.size
    if im.getexif().get(0x0112) in (5, 6, 7, 8):
        w, h = h, w
    return w, h


def lines_from_slots(cells: list[Cell], slot_of: list[int], line_of: list[int]) -> list[str]:
    """Set cell.line/cell.col and build the transcription."""
    rows: dict[int, list[int]] = {}
    for i, ln in enumerate(line_of):
        rows.setdefault(ln, []).append(i)
    lines = []
    for new_ln, ln in enumerate(sorted(rows)):
        idx = sorted(rows[ln], key=lambda i: slot_of[i])
        s, prev = [], None
        for col, i in enumerate(idx):
            if prev is not None and slot_of[i] - prev > 1:
                s.append(" ")
            s.append(braille.to_char(cells[i].dots))
            prev = slot_of[i]
            cells[i].line, cells[i].col = new_ln, col
        lines.append("".join(s))
    return lines

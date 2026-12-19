"""Manifest loading and RGB crops for the nine dense hybrid targets."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from dataclasses import dataclass

import cv2
import numpy as np
from torch.utils.data import Dataset

from debrailler_data.annotation import ROOT, Annotation, load_image
from debrailler_data.braille import mirror, rotate180
from debrailler_train.data import (
    AugConfig,
    DataConfig,
    _apply_h,
    _homography,
    label_mask,
    render_bits,
    render_heat,
)

BOOK_SOURCE = "synth_book_v5"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest_roster(manifest_path, split="train"):
    """Load public page rows (`id`, `source`, `image`, `annotation`) from a JSON manifest."""
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    rows = data.get("splits", {}).get(split) if isinstance(data, dict) else data
    if rows is None and isinstance(data, dict):
        rows = data.get(split)
        if rows is None and split == "train":
            rows = data.get("training") or data.get("rows")
    if not rows:
        raise ValueError(f"No rows found for split={split!r} in {manifest_path}")
    for row in rows:
        for key in ("image", "annotation"):
            expected = row.get(key + "_sha256")
            if expected and sha(ROOT / row[key]) != expected:
                raise ValueError(f"Changed {key} for {row['id']}")
    return rows, Counter(r.get("source", "unknown") for r in rows)


def points(coords):
    return np.asarray(coords, dtype=np.float64).reshape(-1, 2)


@dataclass
class Page:
    rgb: np.ndarray
    pitch: float
    dots: tuple
    cells: tuple
    patterns: np.ndarray
    quads: list
    ignore: np.ndarray
    negative: bool
    verso_labelled: bool
    single: bool
    source: str
    handwritten: bool = False
    verso_patterns: np.ndarray | None = None
    dot_owners: tuple | None = None

    @classmethod
    def load(cls, row):
        a = Annotation.load((Path(row["annotation"]) if Path(row["annotation"]).is_absolute() else ROOT / row["annotation"]))
        if (a.id, a.source, a.image) != (row["id"], row.get("source", a.source), row.get("image", a.image)):
            raise ValueError(f"unpaired training annotation {a.id}")
        rgb = np.asarray(load_image(a.image_path(), "RGB"))
        if rgb.shape[:2] != a.image_size[::-1]:
            raise ValueError(f"unpaired image dimensions {a.id}")
        recto = [c for c in a.cells if c.side == "recto" and c.dots]
        verso = [c for c in a.cells if c.side == "verso" and c.dots]
        dots = tuple(points([d.xy for d in a.dots if d.side == s]) for s in ("recto", "verso"))
        neg = "negative" in a.tags
        if not a.geometry_labelled or (neg and (a.cells or a.dots)) or (not neg and not a.scale):
            raise ValueError(f"invalid dense training page {a.id}")
        cell_ids = {id(c): i for i, c in enumerate(a.cells)}
        owners = []
        for side, group in (("recto", recto), ("verso", verso)):
            index = {cell_ids[id(c)]: j for j, c in enumerate(group)}
            side_dots = [d for d in a.dots if d.side == side]
            if any(d.cell not in index for d in side_dots):
                break
            owners.append(np.array([index[d.cell] for d in side_dots], dtype=np.int64))
        return cls(
            rgb,
            12.0 if neg else a.scale["dot_pitch"],
            dots,
            (points([c.center for c in recto]), points([c.center for c in verso])),
            np.array([c.dots for c in recto], dtype=np.int64),
            [np.array(r.quad) for r in a.regions or [] if r.quad],
            np.array(a.ignore or []).reshape(-1, 4),
            neg,
            a.verso_labelled,
            a.verso_labelled and bool(recto) and not verso and not len(dots[1]),
            a.source,
            a.meta.get("group") == "handwritten",
            np.array([c.dots for c in verso], dtype=np.int64),
            tuple(owners) if len(owners) == 2 else None,
        )


LUT = {
    op: np.array([fn(i) for i in range(64)])
    for op, fn in (
        ("id", int),
        ("hflip", mirror),
        ("vflip", lambda i: mirror(rotate180(i))),
        ("rot180", rotate180),
    )
}


def augment_relief(rgb, recto, verso, reflected, page, rng):
    """Transform real relief, sharing the local shading direction across both physical sides."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bg = cv2.GaussianBlur(gray, (0, 0), 8)
    residual = gray - bg
    # A reflected interpoint photograph has unlabelled dents. Invert local contrast
    # along with the spatial reflection to preserve the book's front-light convention.
    # On some book crops isolate photographed recto relief for single-face training.
    single_crop = page.handwritten or page.single
    if reflected and page.source == "angelina" and not page.handwritten:
        if rng.random() < 0.5:
            residual = -residual
        else:
            weight = render_heat(recto * 4, *gray.shape, 5.5)
            residual *= np.minimum(weight * 2, 1.0)
            single_crop = True
    # Rotate measured shading about dot centers on fully labelled sheets. This
    # generates oblique-light scans with consistent bump/dent targets on both grids.
    if page.verso_labelled and rng.random() < 0.65:
        dots = np.concatenate((recto, verso)) * 4
        angle = rng.uniform(-np.pi, np.pi) if single_crop else rng.uniform(-1.5, 1.5)
        residual = rotate_dots(residual, dots, angle)
    gain = np.exp(rng.uniform(np.log(0.24), np.log(1.8))) if rng.random() < 0.6 else 1.0
    out = rgb.astype(np.float32) + (bg + gain * residual - gray)[:, :, None]
    if rng.random() < 0.2:
        out += rng.normal(0, rng.uniform(0.5, 3.0), gray.shape).astype(np.float32)[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def rotate_dots(detail, points, angle):
    h, w = detail.shape
    ids = np.full((h, w), 255, np.uint8)
    pts = np.rint(points).astype(int)
    pts = pts[(pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)]
    if not len(pts):
        return detail
    ids[pts[:, 1], pts[:, 0]] = 0
    d, labels = cv2.distanceTransformWithLabels(ids, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    yy, xx = np.indices(ids.shape, dtype=np.float32)
    sites = np.zeros((labels.max() + 1, 2), np.float32)
    sites[labels[ids == 0]] = np.stack((xx[ids == 0], yy[ids == 0]), axis=1)
    cx, cy = sites[labels].transpose(2, 0, 1)
    dx, dy = xx - cx, yy - cy
    c, s = np.cos(angle), np.sin(angle)
    rot = cv2.remap(
        detail,
        (cx + c * dx + s * dy).astype(np.float32),
        (cy - s * dx + c * dy).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    blend = np.clip((8.0 - d) / 3.0, 0, 1)
    return detail + blend * (rot - detail)


class HybridCrops(Dataset):
    """Keep the real training budget and one negative per batch across mixtures."""

    def __init__(
        self,
        pages,
        epochs,
        batch,
        seed,
        crop=320,
        revised=True,
        texture=False,
        sparse=False,
        *,
        p_synth=0.0,
        cooldown=0,
        return_index=False,
    ):
        self.pages, self.crop, self.seed = pages, crop, seed
        self.return_index = return_index
        self.revised = revised
        self.sparse = sparse
        from debrailler_train.hybrid_texture import photographed_stamps

        if any(p.source not in ("angelina", "dsbi", BOOK_SOURCE) for p in pages):
            raise ValueError("unrecognized hybrid training source")
        synth = [
            [i for i, p in enumerate(pages) if p.source == BOOK_SOURCE and p.negative == neg]
            for neg in (False, True)
        ]
        if not (0 <= p_synth < 1 and 0 <= cooldown < epochs):
            raise ValueError("invalid mixture or cooldown")
        if p_synth and (not revised or texture or not all(synth)):
            raise ValueError(
                "synthetic training requires positive and negative books and the revised sampler"
            )
        if not p_synth and any(synth):
            raise ValueError("synthetic pages supplied with zero dose")
        self.stamps = photographed_stamps(pages) if texture else []
        self.cfg = DataConfig(pitch=16, crop=crop)
        self.aug = AugConfig(scale_jitter=1.42, rotate_deg=7, perspective=0.035)
        strata = [
            [
                i
                for i, p in enumerate(pages)
                if p.source != BOOK_SOURCE and k == ("neg" if p.negative else p.source)
            ]
            for k in ("angelina", "dsbi", "neg")
        ]
        sizes = (batch - 1 - batch // 4, batch // 4, 1)
        if revised:
            strata = [strata[0] + strata[1], strata[2]]
            sizes = (batch - 1, 1)
        if not all(strata):
            raise ValueError("missing real training stratum")
        self.steps = max(int(np.ceil(len(ids) / n)) for ids, n in zip(strata, sizes))
        self.schedule = []
        for epoch in range(epochs):
            rng = np.random.default_rng([seed, epoch])
            blocks = []
            for ids, n in zip(strata, sizes):
                count = self.steps * n
                seq = np.concatenate([rng.permutation(ids) for _ in range(int(np.ceil(count / len(ids))))])
                blocks.append(seq[:count].reshape(self.steps, n))
            self.schedule.extend(np.column_stack(blocks).ravel())
        if p_synth:
            self._mix_books(synth, epochs - cooldown, batch, p_synth)

    def _mix_books(self, pools, epochs, batch, dose):
        # Replace slots in the original schedule. Independent streams keep the
        # untouched real crops and the entire cooldown identical across arms.
        schedule = np.asarray(self.schedule).reshape(-1, self.steps, batch)
        for neg, pool in enumerate(pools):
            slots = self.steps * (1 if neg else batch - 1)
            quota = round(slots * epochs * dose)
            if not quota:
                raise ValueError("dose too small to draw both synthetic strata")
            rng = np.random.default_rng([self.seed, 512, neg])
            draws = np.concatenate([rng.permutation(pool) for _ in range(-(-quota // len(pool)))])
            for epoch in range(epochs):
                start = round(slots * epoch * dose)
                end = round(slots * (epoch + 1) * dose)
                order = np.random.default_rng([self.seed, 513, neg, epoch]).permutation(slots)
                block = schedule[epoch, :, -1:] if neg else schedule[epoch, :, :-1]
                if not neg:
                    # Preserve one draw of every real positive, including rare DSBI pages.
                    _, first = np.unique(block.flat[order], return_index=True)
                    order = np.delete(order, first)
                if end - start > len(order):
                    raise ValueError("too few replaceable real slots for the requested dose")
                block.flat[order[: end - start]] = draws[start:end]
        self.schedule = schedule.ravel().tolist()

    def __len__(self):
        return len(self.schedule)

    def sample_window(self, i):
        p = self.pages[self.schedule[i]]
        rng = np.random.default_rng([self.seed, i, 408])
        h, w = p.rgb.shape[:2]
        centers = p.cells[0] if len(p.cells[0]) else p.cells[1]
        if len(centers) and rng.random() < 0.91:
            center = centers[rng.integers(len(centers))] + rng.normal(0, 1.3 * p.pitch, 2)
        else:
            center = rng.uniform([0, 0], [w, h])
        reflect = (self.revised or p.single) and p.source != BOOK_SOURCE
        op = rng.choice(["id", "hflip", "vflip", "rot180"] if reflect else ["id", "hflip"])
        return p, rng, center, op

    def __getitem__(self, i):
        p, rng, center, op = self.sample_window(i)
        h, w = p.rgb.shape[:2]
        reflected = op in ("vflip", "rot180")
        swap = (
            self.revised
            and reflected
            and p.verso_labelled
            and len(p.cells[1]) > 0
            and not p.single
            and not p.negative
        )
        H = _homography(rng, p, self.cfg, self.aug, center, op, 0)
        S = self.crop
        rgb = cv2.warpPerspective(
            p.rgb, H, (S, S), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
        )
        inv = np.linalg.inv(H)
        recto, verso, cells, dents = [_apply_h(inv, q) / 4 for q in (*p.dots, *p.cells)]
        patterns = p.patterns
        if swap:
            recto, verso, cells, dents = verso, recto, dents, cells
            patterns = p.verso_patterns
        if p.source == BOOK_SOURCE:
            # Keep rendered relief and both physical faces, even in the sparse recipe.
            if not p.verso_labelled:
                raise ValueError("missing synthetic verso supervision")
        elif (
            self.sparse and p.dot_owners is not None and not p.negative and len(cells) and rng.random() < 0.38
        ):
            # Thin photographed cells as units so isolated letters and short lines
            # carry exactly the same bit and position targets as their dense originals.
            owners = p.dot_owners[int(swap)]
            retained = rng.random(len(cells)) < rng.uniform(0.26, 0.74)
            cells, patterns = cells[retained], patterns[retained]
            recto = recto[retained[owners]]
            verso, dents = verso[:0], dents[:0]
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            smooth = cv2.GaussianBlur(rgb, (0, 0), 13).astype(np.float32)
            relief = gray - cv2.cvtColor(smooth, cv2.COLOR_RGB2GRAY)
            # Keep the measured relief and its true coordinates, allowing a shadow
            # to attenuate the contrast gradually across a single training crop.
            weight = np.minimum(1.0, 2 * render_heat(recto * 4, S, S, 5.0))
            if rng.random() < 0.6:
                relief = rotate_dots(relief, recto * 4, rng.uniform(-np.pi, np.pi))
            x, y = np.meshgrid(
                np.linspace(-1, 1, S, dtype=np.float32), np.linspace(-1, 1, S, dtype=np.float32)
            )
            slope = x * rng.uniform(-1.2, 1.2) + y * rng.uniform(-1.2, 1.2)
            gain = np.clip(rng.uniform(0.45, 1.4) + slope, 0.10, 2.0)
            rgb = np.clip(smooth + (weight * relief * gain)[:, :, None], 0, 255).astype(np.uint8)
        elif self.stamps and not p.negative and rng.random() < (0.65 if p.verso_labelled else 0.18):
            from debrailler_train.hybrid_texture import expose

            basis = _apply_h(inv, np.array([center, center + [p.pitch, 0], center + [0, p.pitch]]))
            pitch = np.mean(np.linalg.norm(basis[1:] - basis[0], axis=1)).clip(7.0, 28.0)
            rgb = expose(rgb, recto, verso, pitch, self.stamps, p.verso_labelled and not p.single, rng)
        elif self.revised and not p.negative:
            rgb = augment_relief(rgb, recto, verso, reflected, p, rng)
        # Photometry leaves geometry and physical sides intact.
        gain = rng.uniform(0.75, 1.35)
        gamma = rng.uniform(0.78, 1.32)
        ramp = ((np.arange(256) / 255) ** gamma * 255 - 128) * gain + 128 + rng.uniform(-28, 28)
        lut = np.clip(ramp[:, None] * rng.uniform(0.89, 1.11, 3), 0, 255).astype(np.uint8)
        rgb = cv2.LUT(rgb, lut[:, None, :])
        if rng.random() < 0.25:
            rgb = cv2.GaussianBlur(rgb, (5, 5), rng.uniform(0.3, 1.2))
        if rng.random() < 0.25:
            encoded = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 95))])[1]
            rgb = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        side = S // 4
        yy, xx = np.mgrid[:side, :side]
        source = _apply_h(H, np.stack([xx * 4, yy * 4], axis=-1).reshape(-1, 2)).reshape(side, side, 2)
        x, y = source.transpose(2, 0, 1)
        mask = ((x >= 0) & (x < w) & (y >= 0) & (y < h)).astype(np.float32)
        if p.quads or len(p.ignore):
            mask *= label_mask(x, y, p.quads, p.ignore)
        heat = np.stack([render_heat(q, side, side, 0.90) for q in (recto, verso, cells)])
        masks = np.stack([mask, mask * (p.verso_labelled or p.negative), mask])
        bits, _, bm = render_bits(cells, LUT[op][patterns], side, side, 1.45)
        # Only known background can carry this additional negative-center weight.
        hard = np.ones_like(mask) if p.negative else render_heat(dents, side, side, 1.0)
        masks[2] *= 1 + 3 * hard * (heat[2] == 0)
        sample = rgb.transpose(2, 0, 1).copy(), heat, masks, bits, bm * mask
        return (*sample, self.schedule[i]) if self.return_index else sample

"""Training data: canonical scale, augmentation and dense targets (PLAN 1.1, 1.2, 1.5).

Images are cached once as grayscale at `cache_pitch` (= 1.2 × the canonical
pitch, so the ±20% scale jitter only ever downsamples). A training crop is one
inverse warp of a cached image: output pixel → homography (centre, scale
jitter, rotation, dihedral flip, perspective) ∘ mild elastic field → cached
pixel. Targets are rendered in the crop from the labelled points pushed
through the same warp, so they line up exactly with the warped image.

Targets per crop, at the model's output stride s (all float32):
    heat[3]      Gaussians (σ = SIGMA × dot pitch) at recto dots, verso dots and
                 recto cell centres, exactly 1 at each point's nearest pixel
    heat_mask[3] 1 where the heatmap loss counts: inside the source image (and
                 inside its region quads, if it has any), outside its ignore
                 boxes, and for verso only on verso-labelled images
    bits[6]      dots as seen, in a disc of BITS_RADIUS × dot pitch around each
                 recto cell centre; `cls` is the same as a 0..63 class index
    bits_mask    1 inside those discs
Cells are labelled as seen in the crop: a mirror flip turns ⠁ into ⠈
(braille.mirror), a 180° turn into ⠠ (braille.rotate180).

Explicit `reviewed_cell_only` items instead certify only cell bits and the exact
positive centre pixel of a nonblank answer. Dot heads and all other centre pixels
are ignored; bit discs still intersect the warped target quad and image mask.
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from debrailler_data import braille
from debrailler_data.annotation import ROOT, Annotation, load_image, read_set

CACHE = ROOT / "data" / "cache"
SIGMA = 0.25  # heatmap Gaussian σ, × dot pitch (≈ the dot radius)
BITS_RADIUS = 0.35  # × dot pitch
NEGATIVE_PITCH = 12.0  # assumed dot pitch of not_braille photos (Angelina's median is 12.0)

# dihedral ops that keep cells upright: (x sign, y sign, relabel)
DIHEDRAL = {
    "id": (1, 1, lambda d: d),
    "hflip": (-1, 1, braille.mirror),
    "vflip": (1, -1, lambda d: braille.mirror(braille.rotate180(d))),
    "rot180": (-1, -1, braille.rotate180),
}


@dataclass
class AugConfig:
    rotate_deg: float = 10.0
    scale_jitter: float = 1.2  # log-uniform in [1/j, j]
    perspective: float = 0.08  # max corner shift, fraction of the crop side
    elastic: float = 0.25  # max displacement, × dot pitch
    p_dihedral: float = 0.5  # probability of a flip / 180° turn (uniform among the three)
    p_rot90: float = 0.0  # 90° turns; the cell heads are ignored on those crops
    photometric: float = 1.0  # strength multiplier
    dsbi_photometric: float = 1.6  # DSBI scans get this multiplier on top (PLAN 1.5)
    p_synth_verso: float = 0.0  # E5: relief-inverted crops whose recto dots become verso dents
    p_flat_light: float = 0.0  # E8: attenuate relief before noise/JPEG, with mild defocus


@dataclass
class DataConfig:
    sets: tuple[str, ...] = ("angelina-train", "dsbi-train")
    source_weight: dict = field(default_factory=lambda: {"angelina": 3.0, "dsbi": 1.0, "negative": 0.5})
    pitch: float = 8.0  # canonical dot pitch, px
    crop: int = 256  # crop side at canonical scale, px
    p_centre_on_cell: float = 0.8


@dataclass
class Item:
    """One cached image at `pitch` px per dot (cache coordinates)."""
    id: str
    source: str
    img: np.ndarray  # uint8 (H, W)
    pitch: float
    recto: np.ndarray  # (n, 2) dot centres
    verso: np.ndarray  # (n, 2)
    cells: np.ndarray  # (n, 2) recto cell centres
    cell_dots: np.ndarray  # (n,) int
    verso_labelled: bool
    negative: bool
    quads: list = field(default_factory=list)  # (4, 2) labelled areas; empty = the whole image
    ignore: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))  # [l, t, r, b] unlabelled boxes
    reviewed_cell_only: bool = False  # explicit bits-only review; no certified physical dots/background


def cache_path(ann_id: str, pitch: float) -> Path:
    return CACHE / f"pitch{pitch:g}" / f"{ann_id}.npz"


def build_item(ann: Annotation, cache_pitch: float) -> Item:
    """Load (from cache if present) one annotation at `cache_pitch`."""
    p = cache_path(ann.id, cache_pitch)
    negative = not ann.scale
    native = ann.scale["dot_pitch"] if ann.scale else NEGATIVE_PITCH
    s = min(1.0, cache_pitch / native)  # never upsample in the cache
    if p.exists():
        img = np.load(p)["img"]
    else:
        im = load_image(ann.image_path(), "L")
        if s < 1:
            im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
        img = np.array(im, np.uint8)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, img=img)
    # PIL maps pixel centres: x' + 0.5 = (x + 0.5) * s'
    sx, sy = img.shape[1] / ann.image_size[0], img.shape[0] / ann.image_size[1]

    def tr(pts):
        a = np.array(pts, np.float64).reshape(-1, 2)
        return np.stack([(a[:, 0] + 0.5) * sx - 0.5, (a[:, 1] + 0.5) * sy - 0.5], 1)

    recto = [d.xy for d in ann.dots if d.side == "recto"]
    verso = [d.xy for d in ann.dots if d.side == "verso"]
    cells = [c for c in ann.cells if c.side == "recto"]
    quads = [tr(r.quad) for r in ann.regions or [] if r.quad] if ann.geometry_labelled else []
    ignore = np.array([[*tr([b[:2]])[0], *tr([b[2:]])[0]] for b in ann.ignore or []]).reshape(-1, 4)
    return Item(id=ann.id, source="negative" if negative else ann.source, img=img, pitch=native * (sx + sy) / 2, recto=tr(recto),
                verso=tr(verso), cells=tr([c.center for c in cells]),
                cell_dots=np.array([c.dots for c in cells], np.int64), verso_labelled=ann.verso_labelled,
                negative=negative, quads=quads, ignore=ignore,
                reviewed_cell_only=(isinstance(ann.meta.get("cell_review"), dict)
                                    and ann.meta["cell_review"].get("type") == "r2-cell-bits-only-v1"))


def load_items(sets, cache_pitch: float) -> list[Item]:
    out = []
    for s in sets:
        for path in read_set(s):
            out.append(build_item(Annotation.load(path), cache_pitch))
    return out


# ---- geometry ------------------------------------------------------------------

def _homography(rng, item: Item, cfg: DataConfig, aug: AugConfig, centre, dihedral: str, rot90: int):
    """3×3 H mapping crop pixel (u, v, 1) → cached image pixel."""
    S = cfg.crop
    jit = math.exp(rng.uniform(-math.log(aug.scale_jitter), math.log(aug.scale_jitter)))
    z = item.pitch / (cfg.pitch * jit)  # cached px per crop px
    th = math.radians(rng.uniform(-aug.rotate_deg, aug.rotate_deg)) + rot90 * math.pi / 2
    fx, fy, _ = DIHEDRAL[dihedral]
    c, s = math.cos(th), math.sin(th)
    A = np.array([[c * z * fx, -s * z * fy, 0], [s * z * fx, c * z * fy, 0], [0, 0, 1.0]])
    T = np.array([[1, 0, centre[0]], [0, 1, centre[1]], [0, 0, 1.0]])
    C = np.array([[1, 0, -(S - 1) / 2], [0, 1, -(S - 1) / 2], [0, 0, 1.0]])
    # perspective: move the crop's corners, fit the homography of the square to them
    src = np.array([[0, 0], [S - 1, 0], [S - 1, S - 1], [0, S - 1]], float)
    dst = src + rng.uniform(-1, 1, (4, 2)) * aug.perspective * S
    P = _fit_homography(src, dst)
    return T @ A @ C @ P


def _fit_homography(src, dst):
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.array(rows))
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def _apply_h(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def _elastic(rng, S: int, amp: float, grid: int = 5) -> np.ndarray:
    """Smooth displacement field (2, S, S) in crop px, |d| ≤ amp."""
    if amp <= 0:
        return np.zeros((2, S, S), np.float32)
    g = torch.from_numpy(rng.uniform(-1, 1, (1, 2, grid, grid)).astype(np.float32))
    d = F.interpolate(g, size=(S, S), mode="bilinear", align_corners=True)[0]
    return (d * amp).numpy()


def _push_points(pts, Hinv, disp, S):
    """Cached-image points → crop coords: q = H⁻¹(p) solves u + d(u) = q by fixed-point."""
    if len(pts) == 0:
        return np.zeros((0, 2))
    q = _apply_h(Hinv, pts)
    u = q.copy()
    for _ in range(3):
        ix = np.clip(np.round(u[:, 0]).astype(int), 0, S - 1)
        iy = np.clip(np.round(u[:, 1]).astype(int), 0, S - 1)
        u = q - np.stack([disp[0, iy, ix], disp[1, iy, ix]], 1)
    return u


# ---- photometric -------------------------------------------------------------------

def _photometric(rng, x: np.ndarray, k: float) -> np.ndarray:
    """x float32 (S, S) in [0, 1]. k scales probabilities and ranges."""
    S = x.shape[0]
    pk = lambda p: min(1.0, p * k)  # noqa: E731
    if rng.random() < pk(0.7):  # uneven illumination: tilted plane × smooth blobs
        yy, xx = np.mgrid[0:S, 0:S] / S - 0.5
        a = rng.normal(0, 0.5 * k, 2)
        field = 1 + a[0] * xx + a[1] * yy
        g = torch.from_numpy(rng.normal(0, 0.15 * k, (1, 1, 3, 3)).astype(np.float32))
        field = field + F.interpolate(g, size=(S, S), mode="bilinear", align_corners=True)[0, 0].numpy()
        x = x * np.clip(field, 0.3, 2.0)
    if rng.random() < pk(0.6):  # contrast and brightness
        m = x.mean()
        x = (x - m) * math.exp(rng.normal(0, 0.3 * k)) + m + rng.normal(0, 0.08 * k)
    if rng.random() < pk(0.5):  # gamma
        x = np.clip(x, 0, 1) ** math.exp(rng.normal(0, 0.3 * k))
    if rng.random() < pk(0.35):  # blur (defocus / motion-free)
        x = _blur(x, rng.uniform(0.3, 0.6 + 0.6 * k))
    if rng.random() < pk(0.5):  # sensor noise
        x = x + rng.normal(0, rng.uniform(0.005, 0.03 * k), x.shape)
    x = np.clip(x, 0, 1).astype(np.float32)
    if rng.random() < pk(0.3):  # JPEG artefacts
        buf = io.BytesIO()
        Image.fromarray((x * 255 + 0.5).astype(np.uint8)).save(buf, "JPEG", quality=int(rng.integers(25, 90)))
        x = np.asarray(Image.open(buf), np.float32) / 255
    return x


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    r = max(1, int(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k = torch.from_numpy((k / k.sum()).astype(np.float32))
    t = torch.from_numpy(np.ascontiguousarray(x, np.float32))[None, None]
    t = F.conv2d(F.pad(t, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    t = F.conv2d(F.pad(t, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return t[0, 0].numpy()


def flatten_relief(x: np.ndarray, pitch: float, amplitude: float, soft_sigma: float) -> np.ndarray:
    """E8: weaken dot shading without dimming the slowly varying paper illumination.

    Apply before sensor noise/JPEG, so this reduces signal-to-noise rather than
    simply scaling the already noisy image. Optional defocus softens the relief.
    """
    background = _blur(x, 1.5 * pitch)
    out = background + amplitude * (x - background)
    if soft_sigma > 0:
        out = _blur(out, soft_sigma)
    return np.clip(out, 0, 1).astype(np.float32)


def invert_relief(x: np.ndarray, pitch: float) -> np.ndarray:
    """Bumps → dents: reflect the image about its local mean (2·blur(x) − x),
    which flips the shading of the relief but keeps the paper's brightness."""
    return np.clip(2 * _blur(x, 1.5 * pitch) - x, 0, 1).astype(np.float32)


# ---- targets -----------------------------------------------------------------------

def label_mask(gx: np.ndarray, gy: np.ndarray, quads: list, ignore: np.ndarray) -> np.ndarray:
    """1 where the sampled source pixel (gx, gy) is labelled: inside some quad (if
    any are given) and outside every ignore box."""
    m = np.ones(gx.shape, bool)
    if quads:
        inq = np.zeros(gx.shape, bool)
        for q in quads:  # ray casting, vectorized over pixels
            k = np.zeros(gx.shape, bool)
            for (x1, y1), (x2, y2) in zip(q, np.roll(q, -1, 0)):
                if y1 == y2:
                    continue
                k ^= ((y1 > gy) != (y2 > gy)) & (gx < x1 + (gy - y1) * (x2 - x1) / (y2 - y1))
            inq |= k
        m &= inq
    if len(ignore):
        x0, x1, y0, y1 = gx.min(), gx.max(), gy.min(), gy.max()
        for l, t, r, b in ignore[(ignore[:, 0] <= x1) & (ignore[:, 2] >= x0) & (ignore[:, 1] <= y1) & (ignore[:, 3] >= y0)]:
            m &= ~((gx >= l) & (gx <= r) & (gy >= t) & (gy <= b))
    return m.astype(np.float32)


def render_heat(pts: np.ndarray, H: int, W: int, sigma: float) -> np.ndarray:
    """Max of Gaussians at `pts` (out px); exactly 1 at each point's nearest pixel."""
    out = np.zeros((H, W), np.float32)
    r = int(math.ceil(3 * sigma))
    if len(pts) == 0:
        return out
    pts = pts[(pts[:, 0] > -r - 1) & (pts[:, 1] > -r - 1) & (pts[:, 0] < W + r) & (pts[:, 1] < H + r)]
    if len(pts) == 0:
        return out
    c = np.round(pts).astype(np.int64)
    off = np.arange(-r, r + 1)
    xs = c[:, 0:1] + off[None]  # (n, k)
    ys = c[:, 1:2] + off[None]
    gx = np.exp(-((xs - pts[:, 0:1]) ** 2) / (2 * sigma ** 2))
    gy = np.exp(-((ys - pts[:, 1:2]) ** 2) / (2 * sigma ** 2))
    g = (gy[:, :, None] * gx[:, None, :]).astype(np.float32)  # (n, k, k)
    yy = np.broadcast_to(ys[:, :, None], g.shape)
    xx = np.broadcast_to(xs[:, None, :], g.shape)
    ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
    np.maximum.at(out.ravel(), (yy[ok] * W + xx[ok]), g[ok])
    inside = (c[:, 0] >= 0) & (c[:, 0] < W) & (c[:, 1] >= 0) & (c[:, 1] < H)
    out[c[inside, 1], c[inside, 0]] = 1.0
    return out


def render_bits(pts: np.ndarray, dots: np.ndarray, H: int, W: int, radius: float):
    bits = np.zeros((6, H, W), np.float32)
    cls = np.zeros((H, W), np.int64)
    mask = np.zeros((H, W), np.float32)
    if len(pts) == 0:
        return bits, cls, mask
    r = int(math.ceil(radius))
    oy, ox = np.mgrid[-r:r + 1, -r:r + 1]
    keep = oy ** 2 + ox ** 2 <= radius ** 2 + 1e-6
    oy, ox = oy[keep], ox[keep]
    c = np.round(pts).astype(np.int64)
    yy, xx = (c[:, 1:2] + oy[None]).ravel(), (c[:, 0:1] + ox[None]).ravel()
    dd = np.repeat(dots, len(oy))
    ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
    yy, xx, dd = yy[ok], xx[ok], dd[ok]
    mask[yy, xx] = 1
    cls[yy, xx] = dd
    for k in range(6):
        bits[k, yy, xx] = dd >> k & 1
    return bits, cls, mask


class CropDataset(torch.utils.data.IterableDataset):
    """Endless stream of augmented crops with targets. Seeded per worker."""

    def __init__(self, items: list[Item], cfg: DataConfig, aug: AugConfig, out_stride: int, seed: int = 0):
        self.items, self.cfg, self.aug, self.s, self.seed = items, cfg, aug, out_stride, seed
        w = np.array([cfg.source_weight.get(it.source, 1.0) for it in items], float)
        # weight per image ∝ source weight / number of images of that source
        for src in {it.source for it in items}:
            m = np.array([it.source == src for it in items])
            w[m] /= m.sum()
        self.p = w / w.sum()

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        rng = np.random.default_rng([self.seed, wid, int(torch.initial_seed() % 2**31)])
        while True:
            yield self.sample(rng, self.items[rng.choice(len(self.items), p=self.p)])

    def sample(self, rng, it: Item) -> dict:
        cfg, aug, S, s = self.cfg, self.aug, self.cfg.crop, self.s
        if len(it.cells) and rng.random() < cfg.p_centre_on_cell:
            centre = it.cells[rng.integers(len(it.cells))] + rng.normal(0, 2 * it.pitch, 2)
        else:
            centre = rng.uniform([0, 0], [it.img.shape[1], it.img.shape[0]])
        dihedral = "id"
        if rng.random() < aug.p_dihedral:
            dihedral = ("hflip", "vflip", "rot180")[rng.integers(3)]
        rot90 = int(rng.random() < aug.p_rot90) * (1 if rng.random() < 0.5 else 3)
        H = _homography(rng, it, cfg, aug, centre, dihedral, rot90)
        disp = _elastic(rng, S, aug.elastic * cfg.pitch)
        # sampling grid: crop pixel u → u + d(u) → H → cached pixel
        vv, uu = np.mgrid[0:S, 0:S].astype(np.float32)
        u = uu + disp[0]
        v = vv + disp[1]
        H32 = H.astype(np.float32)
        den = H32[2, 0] * u + H32[2, 1] * v + H32[2, 2]
        gx = (H32[0, 0] * u + H32[0, 1] * v + H32[0, 2]) / den
        gy = (H32[1, 0] * u + H32[1, 1] * v + H32[1, 2]) / den
        h, w = it.img.shape
        # sample from the source window only (converting the whole page to float is the slow part)
        x0 = int(np.clip(np.floor(gx.min()) - 1, 0, w - 1))
        x1 = int(np.clip(np.ceil(gx.max()) + 2, x0 + 1, w))
        y0 = int(np.clip(np.floor(gy.min()) - 1, 0, h - 1))
        y1 = int(np.clip(np.ceil(gy.max()) + 2, y0 + 1, h))
        win = torch.from_numpy(it.img[y0:y1, x0:x1]).float().div_(255)[None, None]
        ww, wh = x1 - x0, y1 - y0
        grid = torch.from_numpy(np.stack([(2 * (gx - x0) + 1) / ww - 1, (2 * (gy - y0) + 1) / wh - 1], -1))[None]
        x = F.grid_sample(win, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, 0].numpy()
        inside = ((gx >= -0.5) & (gx <= w - 0.5) & (gy >= -0.5) & (gy <= h - 0.5)).astype(np.float32)
        if it.quads or len(it.ignore):
            inside *= label_mask(gx, gy, it.quads, it.ignore)

        k = aug.photometric * (aug.dsbi_photometric if it.source == "dsbi" else 1.0)
        synth_verso = rng.random() < aug.p_synth_verso and not it.negative
        if synth_verso:
            x = invert_relief(x, cfg.pitch)
        # The disabled branch consumes no RNG: legacy augmentation stays exact.
        if aug.p_flat_light > 0 and rng.random() < aug.p_flat_light:
            x = flatten_relief(x, cfg.pitch, rng.uniform(0.2, 0.7), rng.uniform(0.3, 1.2))
        x = _photometric(rng, x, k)

        Hinv = np.linalg.inv(H)
        Ho = S // s
        # a stride-s output pixel i is centred on crop pixel s·i (3×3 convs, padding 1)
        to_out = lambda p: _push_points(p, Hinv, disp, S) / s  # noqa: E731
        pitch_out = cfg.pitch / s
        recto, verso, cells = to_out(it.recto), to_out(it.verso), to_out(it.cells)
        relabel = DIHEDRAL[dihedral][2]
        cell_dots = np.array([relabel(int(d)) for d in it.cell_dots], np.int64)
        sig = SIGMA * pitch_out
        mask = inside if s == 1 else inside.reshape(Ho, s, Ho, s).min((1, 3))
        heat_mask = np.stack([mask, mask * it.verso_labelled, mask])
        cell_heads = rot90 == 0
        if synth_verso:  # former recto dots are now dents; former dents are bumps
            heat = np.stack([render_heat(verso, Ho, Ho, sig), render_heat(recto, Ho, Ho, sig),
                             np.zeros((Ho, Ho), np.float32)])
            heat_mask = np.stack([mask * it.verso_labelled, mask, mask * 0])
            cell_heads = False
        else:
            # An all-false answer does not establish that an occupied cell exists.
            occupied = cells[cell_dots != 0] if it.reviewed_cell_only else cells
            heat = np.stack([render_heat(recto, Ho, Ho, sig), render_heat(verso, Ho, Ho, sig),
                             render_heat(occupied, Ho, Ho, sig)])
        if not cell_heads:
            heat_mask[2] = 0
            cells = cells[:0]
        _, cls, bits_mask = render_bits(cells, cell_dots, Ho, Ho, BITS_RADIUS * pitch_out)
        bits_mask *= mask
        if it.reviewed_cell_only:
            # Six site answers certify cell bits, NOT dot centres or neighbouring
            # background. Focal heat loss treats every Gaussian tail as a negative:
            # only the exact positive centre pixel is certified by this review.
            heat_mask[:2] = 0
            heat_mask[2] *= heat[2] == 1
            if not cell_heads:
                heat[:] = 0
        # Compact dtypes: batches cross process boundaries through shared memory.
        # `expand_batch` restores float targets (and the bits from `cls`) on the GPU.
        return {"image": torch.from_numpy(x).half()[None], "heat": torch.from_numpy(heat).half(),
                "heat_mask": torch.from_numpy(heat_mask.astype(np.uint8)),
                "cls": torch.from_numpy(cls.astype(np.uint8)), "bits_mask": torch.from_numpy(bits_mask.astype(np.uint8))}


def expand_batch(b: dict, device) -> dict:
    """Collated compact batch → float tensors on `device`, plus `bits` (N, 6, H, W)."""
    b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
    cls = b["cls"].long()
    return {"image": b["image"].float(), "heat": b["heat"].float(), "heat_mask": b["heat_mask"].float(),
            "cls": cls, "bits_mask": b["bits_mask"].float(),
            "bits": ((cls[:, None] >> torch.arange(6, device=cls.device)[None, :, None, None]) & 1).float()}


def config_json(*cfgs) -> str:
    return json.dumps([asdict(c) for c in cfgs])

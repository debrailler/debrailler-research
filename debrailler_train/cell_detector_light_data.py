"""Light-tolerant augmentation layered on the frozen scale stream.

Scale-v1 producers are imported and never edited. With ``light=False`` this
stream returns exactly ``ScaleTileStream``'s tiles and sample records. With
``light=True`` each draw additionally gets, from an independent generator
addressed by (seed, step, sample, 'LITE'):

1. geometric, p=.5: rotation within +-10 degrees and a perspective corner shift
   up to 5% of the tile side, sampled from the resized page around the tile centre;
2. dihedral, p=.5: left-right mirror, top-bottom mirror or half turn, with the
   pattern classes relabelled to what the flipped cell physically shows;
3. photometric: the FCN recipe on RGB (illumination field, contrast/brightness,
   gamma, blur, noise, JPEG), strength 1.0 for Angelina and 1.6 for DSBI.

Boxes keep their centre and footprint size under the geometric warp; footprints
crossing the tile edge become ignore, as in the legacy tiler.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageFilter

from debrailler_data.cell_detector import _targets, tile_origins, tile_targets
from debrailler_eval.cell_detector_light import DIHEDRAL, flip_boxes, flip_pixels, remap_pattern
from .cell_detector_scale_data import ScaleTileStream, resize_page

BATCH_SIZE = 4
SEED = 20261110


def _encoded(value) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


TILE = 1024
AUGMENTATION = {'geometric_probability': .5, 'rotate_degrees': 10., 'perspective': .05,
                'dihedral_probability': .5, 'photometric': {'angelina': 1., 'dsbi': 1.6},
                'generator_tag': 'LITE'}
_TAG = 0x4C495445


def _homography(src, dst):
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.array(rows, float))
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def _apply(matrix, points):
    p = np.c_[points, np.ones(len(points))] @ matrix.T
    return p[:, :2] / p[:, 2:3]


def light_matrix(origin, theta_degrees, corner_shift):
    """Tile continuous (u, v) -> resized-page continuous (x, y).

    Zero angle and zero shift give the plain translation by ``origin``.
    """
    half = TILE / 2
    src = np.array([[0, 0], [TILE, 0], [TILE, TILE], [0, TILE]], float)
    perspective = _homography(src, src + np.asarray(corner_shift, float).reshape(4, 2))
    c, s = math.cos(math.radians(theta_degrees)), math.sin(math.radians(theta_degrees))
    rotate = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    centre = np.array([[1, 0, -half], [0, 1, -half], [0, 0, 1.]])
    place = np.array([[1, 0, origin[0] + half], [0, 1, origin[1] + half], [0, 0, 1.]])
    return place @ rotate @ centre @ perspective


def warp_tile(pixels, targets, matrix):
    """Sample one tile through ``matrix`` (Pillow BILINEAR) and move targets with it."""
    m = np.asarray(matrix, float)
    m = m / m[2, 2]
    coefficients = (m[0, 0], m[0, 1], m[0, 2], m[1, 0], m[1, 1], m[1, 2], m[2, 0], m[2, 1])
    image = np.asarray(Image.fromarray(pixels).transform(
        (TILE, TILE), Image.Transform.PERSPECTIVE, coefficients,
        resample=Image.Resampling.BILINEAR, fillcolor=(114, 114, 114)))
    inverse = np.linalg.inv(m)
    middle = _apply(m, np.array([[TILE / 2, TILE / 2]]))[0]
    reach = 1.2 * TILE  # beyond the half diagonal plus any footprint
    boxes = np.asarray(targets['boxes'], np.float64).reshape(-1, 4)
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    near = np.all(np.abs(centres - middle) < reach, axis=1)
    b, c = boxes[near], centres[near]
    half_w, half_h, zero = (b[:, 2] - b[:, 0]) / 2, (b[:, 3] - b[:, 1]) / 2, np.zeros(len(b))
    moved = _apply(inverse, c)
    across = _apply(inverse, c + np.c_[half_w, zero]) - _apply(inverse, c - np.c_[half_w, zero])
    down = _apply(inverse, c + np.c_[zero, half_h]) - _apply(inverse, c - np.c_[zero, half_h])
    hw, hh = np.linalg.norm(across, axis=1) / 2, np.linalg.norm(down, axis=1) / 2
    new_boxes = np.c_[moved[:, 0] - hw, moved[:, 1] - hh, moved[:, 0] + hw, moved[:, 1] + hh]
    ignore = []
    low, high = middle - reach, middle + reach
    for region in np.asarray(targets['ignore'], np.float64).reshape(-1, 4):
        left, top = np.maximum(region[:2], low)
        right, bottom = np.minimum(region[2:], high)
        if right <= left or bottom <= top:
            continue
        corners = _apply(inverse, np.array([[left, top], [right, top], [right, bottom], [left, bottom]]))
        ignore.append(np.r_[corners.min(0), corners.max(0)])
    transformed = _targets(new_boxes, np.asarray(targets['classes'])[near], ignore)
    return image, tile_targets(transformed, (0, 0), size=TILE)


def flip_tile(image, target, kind):
    """Exact pixel flip; boxes and ignore mirrored; classes relabelled."""
    if kind not in DIHEDRAL:
        raise ValueError('unknown dihedral flip')
    boxes = flip_boxes(target['boxes'], kind, (TILE, TILE))
    ignore = flip_boxes(target['ignore'], kind, (TILE, TILE))
    classes = [remap_pattern(int(c) + 1, kind) - 1 for c in target['classes']]
    return flip_pixels(image, kind), _targets(boxes, classes, ignore)


def _upsample3(grid, size):
    t = np.linspace(0, 2, size, dtype=np.float32)
    i = np.minimum(t.astype(int), 1)
    f = t - i
    rows = grid[i] * (1 - f)[:, None] + grid[i + 1] * f[:, None]
    return rows[:, i] * (1 - f)[None, :] + rows[:, i + 1] * f[None, :]


def photometric_rgb(rng, image, strength, dot_pitch):
    """FCN photometric recipe on uint8 RGB. Blur is in units of an 8 px dot pitch."""
    x = image.astype(np.float32) / 255
    size = x.shape[0]
    pk = lambda p: min(1., p * strength)  # noqa: E731
    if rng.random() < pk(.7):  # uneven illumination: tilted plane plus smooth blobs
        ramp = np.linspace(-.5, .5, size, endpoint=False, dtype=np.float32)
        a = rng.normal(0, .5 * strength, 2)
        field = 1 + a[0] * ramp[None, :] + a[1] * ramp[:, None]
        field = field + _upsample3(rng.normal(0, .15 * strength, (3, 3)).astype(np.float32), size)
        x = x * np.clip(field, .3, 2.)[..., None]
    if rng.random() < pk(.6):  # contrast and brightness
        mean = float(x.mean())
        x = (x - mean) * math.exp(rng.normal(0, .3 * strength)) + mean + rng.normal(0, .08 * strength)
    if rng.random() < pk(.5):  # gamma
        x = np.clip(x, 0, 1) ** math.exp(rng.normal(0, .3 * strength))
    if rng.random() < pk(.35):  # defocus
        sigma = rng.uniform(.3, .6 + .6 * strength) * dot_pitch / 8
        blurred = Image.fromarray((np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(sigma))
        x = np.asarray(blurred, np.float32) / 255
    if rng.random() < pk(.5):  # sensor noise
        x = x + rng.normal(0, rng.uniform(.005, .03 * strength), x.shape).astype(np.float32)
    out = (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)
    if rng.random() < pk(.3):  # JPEG artefacts
        buffer = io.BytesIO()
        Image.fromarray(out).save(buffer, 'JPEG', quality=int(rng.integers(25, 90)))
        out = np.asarray(Image.open(buffer).convert('RGB'))
    return out


class LightTileStream(ScaleTileStream):
    """Scale stream plus light-tolerant augmentation; addressable by step."""
    def __init__(self, pages, ids, sources, seed=SEED, batch_size=BATCH_SIZE, enabled=True, light=True):
        super().__init__(pages, ids, sources, seed, batch_size, enabled)
        if type(light) is not bool:
            raise ValueError('light must be boolean')
        self.light = light
        widths = [float(np.median(p['targets']['boxes'][:, 2] - p['targets']['boxes'][:, 0]))
                  if len(p['targets']['boxes']) else None for p in pages]
        fallback = {s: float(np.median([w for w, t in zip(widths, sources) if w is not None and t == s] or [22.]))
                    for s in set(sources)}
        # A cell footprint is about 1.8 dot pitches wide.
        self.pitch = [(w if w is not None else fallback[s]) / 1.8 for w, s in zip(widths, sources)]

    def tiles(self, step):
        """Numpy tiles and JSON sample records for one update; a pure function of step."""
        tiles, samples = [], []
        for sample, (page, source, native_tile, brightness, contrast) in enumerate(self._parent_draws(step)):
            pixels, targets = self.pages[page]['pixels'], self.pages[page]['targets']
            scale = 1.
            origin = self.origins[page][native_tile]
            if self.enabled:
                rng = np.random.default_rng(np.random.SeedSequence([self.seed, step, sample, 0x5343414C]))
                scale = 1. if rng.random() < .25 else float(np.exp(rng.uniform(np.log(.8), np.log(2.5))))
                pixels, targets = resize_page(pixels, targets, scale)
                origins = tile_origins(pixels.shape[1], pixels.shape[0])
                origin = origins[int(rng.integers(len(origins)))]
            height, width = pixels.shape[:2]
            x, y = origin
            plan = None
            if self.light:
                lite = np.random.default_rng(np.random.SeedSequence([self.seed, step, sample, _TAG]))
                geometric = bool(lite.random() < AUGMENTATION['geometric_probability'])
                theta = float(lite.uniform(-AUGMENTATION['rotate_degrees'], AUGMENTATION['rotate_degrees']))
                shift = lite.uniform(-1, 1, (4, 2)) * AUGMENTATION['perspective'] * TILE
                flip = bool(lite.random() < AUGMENTATION['dihedral_probability'])
                kind = DIHEDRAL[int(lite.integers(3))]
                plan = {'geometric': geometric, 'theta': theta if geometric else 0.,
                        'dihedral': kind if flip else 'identity',
                        'strength': AUGMENTATION['photometric'][source]}
            if plan and plan['geometric']:
                image, target = warp_tile(pixels, targets, light_matrix(origin, theta, shift))
            else:
                image = np.full((TILE, TILE, 3), 114, np.uint8)
                crop = pixels[y:y+TILE, x:x+TILE]
                image[:crop.shape[0], :crop.shape[1]] = crop
                target = tile_targets(targets, origin, size=TILE, image_size=(width, height))
            if plan and plan['dihedral'] != 'identity':
                image, target = flip_tile(image, target, plan['dihedral'])
            image = np.clip(((image.astype(np.float32) - 127.5) * contrast + 127.5) * brightness,
                            0, 255).astype(np.uint8)
            if plan:
                image = photometric_rgb(lite, image, plan['strength'], self.pitch[page] * scale)
            tiles.append((image, target))
            record = {'id': self.ids[page], 'source': source, 'native_tile': native_tile,
                      'scale': scale, 'actual_size': [width, height], 'origin': list(origin),
                      'pixel_sha256': hashlib.sha256(image.tobytes()).hexdigest(),
                      'targets_sha256': hashlib.sha256(_encoded({k: v.tolist() for k, v in target.items()})).hexdigest(),
                      'targets': len(target['classes']), 'ignore': len(target['ignore']),
                      'negative_page': len(self.pages[page]['targets']['classes']) == 0,
                      'zero_target_tile': len(target['classes']) == 0,
                      'pattern_counts': dict(sorted(Counter(int(k)+1 for k in target['classes']).items())),
                      'brightness': float(brightness), 'contrast': float(contrast)}
            if plan:
                record['light'] = plan
            samples.append(json.dumps(record, sort_keys=True, allow_nan=False, separators=(',', ':')))
        return tiles, samples

    def batch(self, step, device):
        from .cell_detector_scale_data import collate_tiles
        tiles, samples = self.tiles(step)
        return collate_tiles(tiles, device), samples


class Prefetcher:
    """Compute upcoming steps in threads. Results equal direct ``stream.tiles`` calls."""
    def __init__(self, stream, last_step, workers=10, ahead=20):
        self.stream, self.last_step, self.ahead = stream, last_step, ahead
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.pending = {}

    def tiles(self, step):
        for upcoming in range(step, min(step + self.ahead, self.last_step)):
            if upcoming not in self.pending:
                self.pending[upcoming] = self.pool.submit(self.stream.tiles, upcoming)
        for stale in [k for k in self.pending if k < step]:
            self.pending.pop(stale).cancel()
        if step not in self.pending:
            return self.stream.tiles(step)
        return self.pending.pop(step).result()

    def batch(self, step, device):
        from .cell_detector_scale_data import collate_tiles
        tiles, samples = self.tiles(step)
        return collate_tiles(tiles, device), samples

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

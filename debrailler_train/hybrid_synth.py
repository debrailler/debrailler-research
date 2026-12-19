"""Reviewed doc-v5 book inputs and checks on the actual hybrid crop schedule."""

import json
from collections import Counter

import numpy as np

from debrailler_data.annotation import ROOT, Annotation
from debrailler_train.hybrid_data import BOOK_SOURCE, sha

# Each manifest binds every image, native annotation and layout by SHA-256.
# Only these two reviewed renders are eligible. The first pilot shares layouts.
BOOKS = ROOT / "data/doc-v5" / BOOK_SOURCE
MANIFESTS = {
    "pilot-v2": "2ffbe3964ddc3fcc236b903e80fd2c16c5a35bc8a5865fb5b3d0eb95327eab50",
    "gutter": "32eb0270b14c005c1d7773c3726e0a67d33628ec5f3a4fcf94709500079f1613",
}
WARM_SHA = "1f3775c5c2845edab3d5218583356f84fb7784c974f73777299945c05cf12d7f"


def validate_book(row, directory):
    for field in ("image", "annotation", "layout"):
        path = ROOT / row[field]
        if not path.resolve().is_relative_to(directory.resolve()) or sha(path) != row[field + "_sha256"]:
            raise ValueError(f"{row['id']}: unverified {field}")
    ann = Annotation.load(ROOT / row["annotation"])
    if (
        (ann.id, ann.image, ann.source, ann.split) != (row["id"], row["image"], BOOK_SOURCE, "train")
        or not ann.geometry_labelled
        or not ann.verso_labelled
        or ann.ignore
        or ann.regions
        or ann.meta["seed"] != row["seed"]
    ):
        raise ValueError(f"{row['id']}: invalid book identity, split or supervision")
    ann.check()
    negative = row["kind"] in {"blank", "lined", "grid", "print", "desk"}
    if (
        negative != ("negative" in ann.tags)
        or negative != (not ann.cells and not ann.dots and not ann.lines)
        or (not negative and not ann.recto_cells())
        or (row["kind"] == "interpoint" and not any(c.side == "verso" for c in ann.cells))
        or any(not 1 <= c.dots <= 63 for c in ann.cells)
    ):
        raise ValueError(f"{ann.id}: invalid book targets")
    expected = {(i, c.side, k + 1) for i, c in enumerate(ann.cells) for k in range(6) if c.dots >> k & 1}
    if len(ann.dots) != len(expected) or {(d.cell, d.side, d.pos) for d in ann.dots} != expected:
        raise ValueError(f"{ann.id}: missing or misassigned dots")


def preflight_hybrid_synth():
    rows = []
    for name, digest in MANIFESTS.items():
        directory = BOOKS / name
        path = directory / "manifest.json"
        if sha(path) != digest:
            raise ValueError(f"unreviewed book manifest: {path}")
        manifest = json.loads(path.read_text())
        if manifest["version"] != 1 or manifest["split"] != BOOK_SOURCE or not manifest["rows"]:
            raise ValueError(f"invalid book manifest: {path}")
        for row in manifest["rows"]:
            validate_book(row, directory)
            rows.append(
                dict(row, source=BOOK_SOURCE, role="training", group=f"book-{row['seed']}", batch=name)
            )
    for key in ("id", "image_sha256"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"duplicate synthetic {key}")
    return rows


def draw_kind(page):
    return ("synth" if page.source == BOOK_SOURCE else "real") + ("_neg" if page.negative else "_pos")


def check_schedule(data, batch, epochs, cooldown, dose):
    """Independently check the requested quotas and render each scheduled book crop."""
    kinds = [draw_kind(p) for p in data.pages]
    mixed_steps = data.steps * (epochs - cooldown)
    expected = {"synth_pos": round(mixed_steps * (batch - 1) * dose), "synth_neg": round(mixed_steps * dose)}
    counts = Counter(kinds[i] for i in data.schedule)
    if any(counts[k] != n or (dose and not n) for k, n in expected.items()):
        raise ValueError("synthetic crop quota mismatch")
    if len(data) != epochs * data.steps * batch:
        raise ValueError("wrong number of crops")
    for start in range(0, len(data), batch):
        if sum(data.pages[j].negative for j in data.schedule[start : start + batch]) != 1:
            raise ValueError("expected one negative per batch")
    supervised = Counter()
    for i, j in enumerate(data.schedule):
        p = data.pages[j]
        if p.source != BOOK_SOURCE:
            continue
        if i >= mixed_steps * batch:
            raise ValueError("synthetic crop in real-only cooldown")
        _, heat, mask, bits, bm, *_ = data[i]
        if (
            not mask[0].any()
            or not np.array_equal(mask[0], mask[1])
            or not np.array_equal(mask[0], mask[2] > 0)
        ):
            raise ValueError("missing synthetic heatmap mask")
        if p.negative and (heat.any() or bm.any() or bits.any()):
            raise ValueError("positive targets in a synthetic negative")
        for key, target, weight in zip(("front", "back", "center"), heat, mask, strict=True):
            supervised[key] += int(np.any((target == 1) & (weight > 0)))
        supervised["bits"] += int(np.any(bits * bm))
    if dose and not all(supervised[k] for k in ("front", "back", "center", "bits")):
        raise ValueError("scheduled crops lack positive nine-channel supervision")
    return {"scheduled_counts": dict(counts), "synth_crops_with_targets": dict(supervised)}

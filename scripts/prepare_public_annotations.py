#!/usr/bin/env python3
"""Convert public AngelinaDataset and/or DSBI checkouts into Debrailler JSON annotations and manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from debrailler_data import angelina, dsbi
from debrailler_data.annotation import ROOT


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_v4_pages(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Restore the saved page order from hashes of public training images."""
    roster = json.loads(Path(__file__).with_name("v4_public_roster.json").read_text())
    pages = {row["image_sha256"]: row for row in rows}
    if len(pages) != len(rows):
        raise ValueError("Duplicate training images make the v4 roster ambiguous")
    try:
        angelina_pages = [pages[key] for key in roster["angelina"]]
        base = [pages[key] for key in roster["dsbi_base"]]
        revised = [pages[key] for key in roster["dsbi_revised"]]
    except KeyError as exc:
        raise ValueError(f"Missing v4 training image with SHA-256 {exc.args[0]}") from exc
    return angelina_pages + base, angelina_pages + revised


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--angelina-dir", type=Path, default=None, help="Path to cloned AngelinaDataset")
    ap.add_argument("--dsbi-dir", type=Path, default=None, help="Path to cloned DSBI")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data/public-pages",
        help="Output directory for JSON annotations and manifest.json",
    )
    ap.add_argument("--v4-roster", action="store_true", help="Select v4 train and train_revised pages by image hash")
    args = ap.parse_args()
    if args.angelina_dir is None and args.dsbi_dir is None:
        ap.error("Supply at least one of --angelina-dir or --dsbi-dir")

    ann_root = args.out / "annotations"
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}

    def record(ann) -> None:
        out_path = ann_root / f"{ann.id}.json"
        if not out_path.resolve().is_relative_to(ann_root.resolve()):
            raise ValueError(f"Invalid annotation ID {ann.id!r}")
        img_path = ann.image_path().resolve()
        ann.image = str(img_path)
        ann.save(out_path)
        bucket = "train" if ann.split == "train" else ("val" if ann.split == "val" else "test")
        splits[bucket].append(
            {
                "id": ann.id,
                "source": ann.source,
                "split": ann.split,
                "image": ann.image,
                "image_sha256": sha256_file(img_path),
                "annotation": str(out_path.resolve()),
                "annotation_sha256": sha256_file(out_path),
            }
        )

    if args.angelina_dir is not None:
        for ann in angelina.load_all(args.angelina_dir.resolve()):
            record(ann)

    if args.dsbi_dir is not None:
        for ann in dsbi.load_all(args.dsbi_dir.resolve()):
            record(ann)

    if args.v4_roster:
        splits["train"], splits["train_revised"] = select_v4_pages(splits["train"])

    manifest_path = args.out / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"schema_version": 1, "splits": splits}, indent=2) + "\n", encoding="utf-8")
    counts = {k: len(v) for k, v in splits.items()}
    print(f"Wrote {manifest_path} with split counts: {counts}")


if __name__ == "__main__":
    main()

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
    args = ap.parse_args()
    if args.angelina_dir is None and args.dsbi_dir is None:
        ap.error("Supply at least one of --angelina-dir or --dsbi-dir")

    ann_root = args.out / "annotations"
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}

    def record(ann, source: str) -> None:
        out_path = ann_root / source / f"{ann.id}.json"
        ann.save(out_path)
        img_path = Path(ann.image) if Path(ann.image).is_absolute() else ROOT / ann.image
        bucket = "train" if ann.split == "train" else ("val" if ann.split == "val" else "test")
        splits[bucket].append(
            {
                "id": ann.id,
                "source": source,
                "split": ann.split,
                "image": str(img_path.resolve()),
                "image_sha256": sha256_file(img_path),
                "annotation": str(out_path.resolve()),
                "annotation_sha256": sha256_file(out_path),
            }
        )

    if args.angelina_dir is not None:
        for ann in angelina.convert(args.angelina_dir):
            record(ann, "angelina")

    if args.dsbi_dir is not None:
        for ann in dsbi.convert(args.dsbi_dir):
            record(ann, "dsbi")

    manifest_path = args.out / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"schema_version": 1, "splits": splits}, indent=2) + "\n", encoding="utf-8")
    counts = {k: len(v) for k, v in splits.items()}
    print(f"Wrote {manifest_path} with split counts: {counts}")


if __name__ == "__main__":
    main()

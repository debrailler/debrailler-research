"""Generate and replay a tiny synthetic fixture. This is not OCR."""

import argparse
from base64 import b64decode
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from debrailler_eval.document import PROTOCOL, digest, hash_bytes, parse_json, serialized

A, B, C = "⠁⠃⠉"
FIXTURES = (
    ("clean", "group-1", A + "⠀" + B + "\n" + C, "UklGRhoAAABXRUJQVlA4TA4AAAAvAAAAAAcQEf0PRET/Aw=="),
    ("typo", "group-1", A + B, "UklGRh4AAABXRUJQVlA4TBEAAAAvAAAAAAfQ//73v/+BiOh/AAA="),
    ("failed", "group-2", A + C, "UklGRh4AAABXRUJQVlA4TBEAAAAvAAAAAAdQlI60pf+BiOh/AAA="),
    ("negative", "group-3", "", "UklGRh4AAABXRUJQVlA4TBEAAAAvAAAAAAdQnt40qP+BiOh/AAA="),
    ("negative-empty", "group-4", "", "UklGRh4AAABXRUJQVlA4TBEAAAAvAAAAAAdQqC61qv+BiOh/AAA="),
)
MOCK_OUTPUTS = {
    "clean": ("recognized", "⠁ ⠃\n⠉"), "typo": ("recognized", "⠁⠉"),
    "failed": ("prediction_failure", ""), "negative": ("recognized", "⠃"),
    "negative-empty": ("empty", ""),
}
DEMO_MODEL = {key: "0" * 64 for key in ("checkpoint_sha256", "artifact_sha256", "rights_receipt_sha256")}
DEMO_RUNTIME = {
    "core_commit": "0" * 40, "entry_point": "synthetic canned output", "toolchain": "Python",
    "settings_sha256": "0" * 64, "input_stage": "upright_rectified_rgba",
    "preprocessor_sha256": "0" * 64, "rectified_inputs_sha256": "0" * 64,
    "orientation_policy": "synthetic fixture only", "side_policy": "synthetic fixture only",
}


def create(folder: Path):
    folder.mkdir()
    bundle = folder / "bundle"
    (bundle / "images").mkdir(parents=True)
    metadata = []
    for rid, group, transcript, encoded in FIXTURES:
        image = f"images/{rid}.webp"
        data = b64decode(encoded)
        (bundle / image).write_bytes(data)
        split = "train" if rid in {"failed", "negative"} else "test" if transcript else "validation"
        history = split if transcript else {"train": "neg_train_wikimedia", "validation": "neg_val_wikimedia"}[split]
        role = "guided_repeat" if rid == "typo" else "page" if transcript else "scene"
        metadata.append({
            "id": rid, "image": image, "sha256": hash_bytes(data), "width": 1, "height": 1,
            "collection": "pages" if transcript else "commons", "group": group,
            "label_type": "transcript" if transcript else "negative", "transcript": transcript,
            "regions": [], "outline_clipped": False,
            "split": split, "historical_split": history, "capture_role": role,
        })
    cat = bundle / "metadata.jsonl"
    cat.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in metadata), encoding="utf-8")
    zip_path = folder / "synthetic.zip"
    with ZipFile(zip_path, "x") as archive:
        for path in sorted(p for p in bundle.rglob("*") if p.is_file()):
            archive.writestr(ZipInfo(path.relative_to(bundle).as_posix()), path.read_bytes())
    (folder / "manifest.json").write_bytes(serialized({
        "protocol": PROTOCOL, "name": "Synthetic scorer smoke test", "population": "synthetic",
        "dataset": {"version": "synthetic-v1", "archive_sha256": digest(zip_path), "metadata_sha256": digest(cat)},
        "items": [{"id": row["id"], "group": row["group"]} for row in metadata],
        "model": DEMO_MODEL, "runtime": DEMO_RUNTIME, "evaluator_commit": "0" * 40,
    }))


def predict(inputs: Path, output: Path):
    # No dataset or manifest access. Only the image list is passed to the mock.
    raw = inputs.read_bytes()
    assert parse_json(raw)["protocol"] == PROTOCOL
    rows = []
    for image in parse_json(raw)["items"]:
        status, text = MOCK_OUTPUTS[image["id"]]
        rows.append({"id": image["id"], "status": status, "text": text})
    with output.open("xb") as f:
        f.write(serialized({"protocol": PROTOCOL, "inputs_sha256": hash_bytes(raw),
                            "model": DEMO_MODEL, "runtime": DEMO_RUNTIME, "items": rows}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create_parser = sub.add_parser("create")
    create_parser.add_argument("folder", type=Path)
    predict_parser = sub.add_parser("predict")
    predict_parser.add_argument("inputs", type=Path)
    predict_parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "create":
        create(args.folder)
    else:
        predict(args.inputs, args.output)


if __name__ == "__main__":
    main()

"""Prepare label-free inputs and score a pinned whole-page Document replay."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from zipfile import BadZipFile, ZipFile

from .metrics import edits, normalize, quantile

PROTOCOL = "debrailler-document-replay-v1"
ID = r"[a-z0-9][a-z0-9_-]*"
SHA = r"[0-9a-f]{64}"
COMMIT = r"[0-9a-f]{40}"
STATUSES = ("recognized", "empty", "prediction_failure", "invalid_input", "retake")
SPLITS = {"train", "validation", "test"}
COMMONS_HISTORY = {
    "clean_train_wikimedia": "train", "neg_train_wikimedia": "train",
    "clean_train_wikimedia_regonly": "train", "clean_val_wikimedia": "validation",
    "neg_val_wikimedia": "validation",
}
MODEL = {"checkpoint_sha256", "artifact_sha256", "rights_receipt_sha256"}
RUNTIME_DIGESTS = {"settings_sha256", "preprocessor_sha256", "rectified_inputs_sha256"}
RUNTIME = {"core_commit", "entry_point", "toolchain", "input_stage", "orientation_policy", "side_policy"} | RUNTIME_DIGESTS


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return file_sha256(f)


def file_sha256(f) -> str:
    out = sha256()
    while chunk := f.read(1024 * 1024):
        out.update(chunk)
    return out.hexdigest()


def hash_bytes(buf: bytes) -> str:
    return sha256(buf).hexdigest()


def serialized(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def distinct_fields(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON field: {key}")
        obj[key] = value
    return obj


def parse_json(raw: bytes | str):
    return json.loads(raw, object_pairs_hook=distinct_fields)


def fields(obj, keys: set[str], context: str):
    if not isinstance(obj, dict) or set(obj) != keys:
        raise ValueError(f"{context}: expected fields {', '.join(sorted(keys))}")


def matching(value, pattern: str, context: str):
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError(f"{context}: invalid value")
    return value


def label(value, context: str):
    if not isinstance(value, str) or not value.strip() or "\n" in value:
        raise ValueError(f"{context}: expected a nonempty one-line string")
    return value


def load_manifest(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    run = parse_json(raw)
    fields(run, {"protocol", "name", "population", "dataset", "model", "runtime", "evaluator_commit", "items"}, "run manifest")
    if run["protocol"] != PROTOCOL or run["population"] not in ("synthetic", "development_replay"):
        raise ValueError("unexpected protocol or population")
    label(run["name"], "run name")
    matching(run["evaluator_commit"], COMMIT, "evaluator commit")
    fields(run["dataset"], {"version", "archive_sha256", "metadata_sha256"}, "dataset")
    label(run["dataset"]["version"], "dataset version")
    for key in ("archive_sha256", "metadata_sha256"):
        matching(run["dataset"][key], SHA, key)
    fields(run["model"], MODEL, "model")
    for key in MODEL:
        matching(run["model"][key], SHA, key)
    fields(run["runtime"], RUNTIME, "runtime")
    for key in RUNTIME - RUNTIME_DIGESTS - {"core_commit"}:
        label(run["runtime"][key], key)
    matching(run["runtime"]["core_commit"], COMMIT, "core commit")
    for key in RUNTIME_DIGESTS:
        matching(run["runtime"][key], SHA, key)
    if run["population"] != "synthetic":
        pins = [run["evaluator_commit"], *run["model"].values(), run["runtime"]["core_commit"],
                *(run["runtime"][key] for key in RUNTIME_DIGESTS), run["dataset"]["archive_sha256"],
                run["dataset"]["metadata_sha256"]]
        if any(set(value) == {"0"} for value in pins):
            raise ValueError("a real replay cannot contain zero placeholder pins")
    if run["runtime"]["input_stage"] != "upright_rectified_rgba":
        raise ValueError("expected upright_rectified_rgba at the current native reader boundary")
    if not isinstance(run["items"], list) or not run["items"]:
        raise ValueError("manifest must freeze a nonempty item list")
    seen = set()
    for item in run["items"]:
        fields(item, {"id", "group"}, "manifest item")
        rid = matching(item["id"], ID, "item id")
        matching(item["group"], ID, "group id")
        if rid in seen:
            raise ValueError(f"duplicate manifest item: {rid}")
        seen.add(rid)
    return run, hash_bytes(raw)


def selected_items(path: Path, run: dict) -> list[dict]:
    raw = path.read_bytes()
    if hash_bytes(raw) != run["dataset"]["metadata_sha256"]:
        raise ValueError("metadata does not match the manifest SHA-256")
    rows, group_splits = {}, {}
    for line in raw.splitlines():
        row = parse_json(line)
        if not isinstance(row, dict):
            raise ValueError("expected one metadata object per line")
        rid = matching(row.get("id"), ID, "metadata item id")
        if rid in rows:
            raise ValueError(f"duplicate metadata item: {rid}")
        group = matching(row.get("group"), ID, f"{rid}: metadata group")
        split = row.get("split")
        if not isinstance(split, str) or split not in SPLITS:
            raise ValueError(f"{rid}: unknown dataset split")
        if group_splits.setdefault(group, split) != split:
            raise ValueError(f"{group}: group crosses release splits")
        history, collection, role = row.get("historical_split"), row.get("collection"), row.get("capture_role")
        if (collection == "pages" and role in ("page", "guided_repeat") and history == split):
            pass
        elif (collection == "commons" and role == "scene" and isinstance(history, str)
              and COMMONS_HISTORY.get(history) == split):
            pass
        else:
            raise ValueError(f"{rid}: unexpected collection, capture role or historical split")
        if type(row.get("outline_clipped")) is not bool:
            raise ValueError(f"{rid}: outline_clipped must be a boolean")
        rows[rid] = row
    selected = []
    for item in run["items"]:
        rid = item["id"]
        row = rows.get(rid)
        if row is None or row.get("group") != item["group"]:
            raise ValueError(f"{rid}: missing metadata item or group mismatch")
        if row.get("image") != f"images/{rid}.webp":
            raise ValueError(f"{rid}: noncanonical image path")
        matching(row.get("sha256"), SHA, f"{rid}: image hash")
        if any(type(row.get(key)) is not int or row[key] <= 0 for key in ("width", "height")):
            raise ValueError(f"{rid}: invalid image size")
        ref = normalize(row.get("transcript"))
        regions = row.get("regions")
        if not isinstance(regions, list):
            raise ValueError(f"{rid}: invalid regions")
        if row["outline_clipped"]:
            raise ValueError(f"{rid}: clipped outline needs a separate scoring protocol")
        if row.get("label_type") == "negative":
            if ref or regions:
                raise ValueError(f"{rid}: negative has text or regions")
        else:
            if row.get("label_type") != "transcript" or row.get("collection") != "pages" or not ref:
                raise ValueError(f"{rid}: need a complete Document transcript or confirmed negative")
            if len(regions) > 1 or (regions and (
                not isinstance(regions[0], dict) or normalize(regions[0].get("transcript")) != ref
            )):
                raise ValueError(f"{rid}: region-limited/differing reference is not supported")
        selected.append({**row, "reference": ref})
    return selected


def inference_inputs(manifest_hash: str, items: list[dict]) -> dict:
    return {
        "protocol": PROTOCOL,
        "manifest_sha256": manifest_hash,
        "items": [{key: row[key] for key in ("id", "image", "sha256", "width", "height")} for row in items],
    }


def prepare(args) -> dict:
    run, manifest_hash = load_manifest(args.manifest)
    labels = args.dataset_folder.resolve(strict=True)
    materialized = args.materialized.resolve(strict=True) if args.materialized else None
    if materialized and (materialized.is_relative_to(labels) or labels.is_relative_to(materialized)):
        raise ValueError("materialized images must be in a separate directory from the labels")
    if digest(args.archive) != run["dataset"]["archive_sha256"]:
        raise ValueError("archive does not match the manifest SHA-256")
    items = selected_items(labels / "metadata.jsonl", run)
    # The ZIP itself is either flat or has one enclosing release directory.
    with ZipFile(args.archive) as archive:
        names = Counter(info.filename for info in archive.infolist())
        starts = [name for name in names if re.fullmatch(r"(?:[^/]+/)?metadata\.jsonl", name)]
        if len(starts) != 1:
            raise ValueError("archive must contain one root metadata.jsonl")
        prefix = starts[0].removesuffix("metadata.jsonl")

        def check_member(name, expected):
            if names[prefix + name] != 1:
                raise ValueError(f"archive missing or has duplicate member: {name}")
            with archive.open(prefix + name) as member:
                if file_sha256(member) != expected:
                    raise ValueError(f"archive member hash does not match: {name}")

        check_member("metadata.jsonl", run["dataset"]["metadata_sha256"])
        has_sources = bool(names[prefix + "sources.jsonl"])
        if has_sources != bool(materialized):
            raise ValueError("supply --materialized exactly for a Commons labels archive with sources.jsonl")
        if materialized:
            if any(name.startswith((prefix + "images/", prefix + "thumbs/")) for name in names):
                raise ValueError("expected a photo-free Commons labels archive")
            if any(row["collection"] != "commons" for row in items):
                raise ValueError("only Commons items can use materialized derivatives")
            sources_raw = (labels / "sources.jsonl").read_bytes()
            check_member("sources.jsonl", hash_bytes(sources_raw))
            sources = {}
            for line in sources_raw.splitlines():
                row = parse_json(line)
                if not isinstance(row, dict):
                    raise ValueError("expected one source object per line")
                rid = matching(row.get("id"), ID, "source id")
                if rid in sources:
                    raise ValueError(f"duplicate source id: {rid}")
                sources[rid] = row
            for row in items:
                source = sources.get(row["id"])
                if (source is None or source.get("image") != row["image"]
                        or source.get("output_sha256") != row["sha256"]):
                    raise ValueError(f"{row['id']}: source and label derivative pins disagree")
                matching(source.get("sha1"), COMMIT, "Commons original SHA-1")
                if "sha256" in source:
                    matching(source["sha256"], SHA, "Commons original SHA-256")
        image_root = materialized or labels
        for row in items:
            path = image_root / row["image"]
            if path.resolve(strict=True) != path or not path.is_file() or digest(path) != row["sha256"]:
                raise ValueError(f"{row['id']}: image is not the expected version")
            if not materialized:
                check_member(row["image"], row["sha256"])
    return inference_inputs(manifest_hash, items)


def score(args) -> dict:
    run, manifest_hash = load_manifest(args.manifest)
    items = selected_items(args.metadata, run)
    expected = serialized(inference_inputs(manifest_hash, items))
    raw = args.inputs.read_bytes()
    if raw != expected:
        raise ValueError("input manifest does not match prepared bytes for this run")
    predictions_raw = args.predictions.read_bytes()
    preds = parse_json(predictions_raw)
    fields(preds, {"protocol", "inputs_sha256", "model", "runtime", "items"}, "predictions")
    if preds["protocol"] != PROTOCOL or preds["inputs_sha256"] != hash_bytes(raw):
        raise ValueError("predictions not bound to these inputs")
    if preds["model"] != run["model"] or preds["runtime"] != run["runtime"]:
        raise ValueError("prediction provenance differs from the frozen run")
    if not isinstance(preds["items"], list):
        raise ValueError("expected an item list in predictions")
    by_id = {}
    for row in preds["items"]:
        fields(row, {"id", "status", "text"}, "prediction item")
        rid = matching(row["id"], ID, "prediction id")
        if rid in by_id:
            raise ValueError(f"duplicate prediction: {rid}")
        text = normalize(row["text"])
        status = row["status"]
        if status not in STATUSES or (status == "recognized") != bool(text):
            raise ValueError(f"{rid}: status and text disagree")
        by_id[rid] = (text, status)
    if set(by_id) != {row["id"] for row in items}:
        raise ValueError("predictions must cover every frozen ID exactly once, including failures")

    report_rows = []
    for row in items:
        hyp, status = by_id[row["id"]]
        ref = row["reference"]
        s, d, i = edits(ref, hyp)
        report_rows.append({"id": row["id"], "group": row["group"], "status": status,
                            "split": row["split"], "capture_role": row["capture_role"],
                            "reference_cells_and_gaps": len(ref), "substitutions": s,
                            "deletions": d, "insertions": i,
                            "cer": (s + d + i) / len(ref) if ref else None})
    positive = [row for row in report_rows if row["cer"] is not None]
    negative = [row for row in report_rows if row["cer"] is None]
    grouped = {}
    for row in report_rows:
        key = f"{row['split']}/{row['capture_role']}"
        grouped.setdefault(key, []).append(row)
    total_sdi = {key: sum(row[key] for row in report_rows) for key in ("substitutions", "deletions", "insertions")}
    references = sum(row["reference_cells_and_gaps"] for row in positive)
    return {
        "protocol": PROTOCOL,
        "name": run["name"], "population": run["population"],
        "manifest_sha256": manifest_hash, "inputs_sha256": hash_bytes(raw),
        "predictions_sha256": hash_bytes(predictions_raw),
        "cohorts": {key: {
            "positive": positive_summary([row for row in cohort if row["cer"] is not None]),
            "negative": negative_summary([row for row in cohort if row["cer"] is None]),
        } for key, cohort in grouped.items()},
        "positive": positive_summary(positive),
        "negative": negative_summary(negative),
        "pooled": {**total_sdi, "reference_cells_and_gaps": references,
                   "cer_including_negative_insertions": sum(total_sdi.values()) / references if references else None},
        "items": report_rows,
    }


def positive_summary(rows: list[dict]) -> dict:
    cer = [row["cer"] for row in rows]
    recognized = [row["cer"] for row in rows if row["status"] == "recognized"]
    groups = len({row["group"] for row in rows})
    usable = sum(x <= .02 for x in recognized)
    return {
        "items": len(rows), "groups": groups, "median_cer": quantile(cer, .5),
        "p90_cer": quantile(cer, .9), "p90_very_small_sample": 0 < groups < 10,
        "mean_cer": sum(cer) / len(cer) if cer else None,
        "recognized_median_cer": quantile(recognized, .5), "recognized_p90_cer": quantile(recognized, .9),
        "usable_at_most_2pct": usable,
        "usable_fraction_at_most_2pct": usable / len(cer) if cer else None,
        "status_counts": status_counts(rows),
    }


def negative_summary(rows: list[dict]) -> dict:
    return {
        "items": len(rows), "groups": len({row["group"] for row in rows}),
        "nonempty": sum(row["status"] == "recognized" for row in rows),
        "insertions": sum(row["insertions"] for row in rows),
        "status_counts": status_counts(rows),
    }


def status_counts(rows: list[dict]) -> dict[str, int]:
    counts = Counter(row["status"] for row in rows)
    return {status: counts[status] for status in STATUSES}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare", help="verify the selected dataset files and write label-free inputs")
    p.add_argument("manifest", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("dataset_folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--materialized", type=Path, help="separate downloader output for a Commons labels archive")
    p = sub.add_parser("score", help="score a complete replay without writing predicted/reference text")
    p.add_argument("manifest", type=Path)
    p.add_argument("metadata", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        result = prepare(args) if args.action == "prepare" else score(args)
        with args.output.open("xb") as f:
            f.write(serialized(result))
    except (OSError, ValueError, BadZipFile, RuntimeError) as exc:
        print(f"{args.action}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

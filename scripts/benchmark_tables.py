"""Validate paired results and render the measured slices in the aggregate."""

import json
from pathlib import Path


def table(data, key):
    indexed = {s["id"]: s for s in data["slices"]}
    s = indexed[key]
    if s["status"] != "measured" or not s["rows"]:
        raise ValueError(f"No measurements for {key}")
    n, chars = s["n"], s["reference_characters"]
    if type(n) is not int or type(chars) is not int or n <= 0 or chars < n:
        raise ValueError(f"Expected nonempty references for {key}")
    readers = {row["reader"] for row in s["rows"]}
    if len(readers) < 2 or len(readers) != len(s["rows"]) or not readers <= data["readers"].keys():
        raise ValueError(f"Expected distinct paired readers for {key}")
    exposed = s.get("seen_by") or s.get("development_set_for")
    if exposed and s["independent_holdout"]:
        raise ValueError(f"Known exposure precludes an independent holdout for {key}")

    metric = {"english": "Pooled text CER", "braille": "Pooled CER"}[s["normalization"]]
    lines = [
        f"| Reader | {metric} ↓ | Edits / chars | Exact | No read |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    counts = ("edits", "exact", "failed", "no_read")
    if any(type(row[k]) is not int for row in s["rows"] for k in counts):
        raise ValueError(f"Expected integer counts for {key}")
    best = min(row["edits"] for row in s["rows"])
    for row in s["rows"]:
        edits = row["edits"]
        misses = n - row["exact"]
        if edits < misses or (misses == 0 and edits != 0):
            raise ValueError(f"Inconsistent edit count for {key}")
        if row["cer_pct"] != round(100 * edits / chars, 2):
            raise ValueError(f"Inconsistent pooled CER for {key}")
        if not (0 <= row["failed"] <= row["no_read"] <= misses <= n):
            raise ValueError(f"Inconsistent read counts for {key}")
        label = data["readers"][row["reader"]]["label"]
        rate = f"{row['cer_pct']:.2f}%"
        if edits == best and not exposed and not s.get("supplementary"):
            rate = f"**{rate}**"
        lines.append(f"| {label} | {rate} | {edits:,} / {chars:,} | "
                     f"{row['exact']} / {n} | {row['no_read']} / {n} |")
    return "\n".join(lines)


def tables(data):
    result = []
    seen = set()
    for s in data["slices"]:
        key = s["id"]
        if key in seen:
            raise ValueError(f"Duplicate slice {key}")
        seen.add(key)
        if s["status"] == "not_tested":
            if s["n"] != 0 or s["rows"] != []:
                raise ValueError(f"Unexpected measurements for {key}")
            continue
        result.append(table(data, key))
    return result


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "docs/benchmarks.json"
    print("\n\n".join(tables(json.loads(path.read_text(encoding="utf-8")))))

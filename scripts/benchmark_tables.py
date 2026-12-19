"""Render the README tables from the aggregate for the website."""

import json
from pathlib import Path


def table(data, key):
    indexed = {s["id"]: s for s in data["slices"]}
    s = indexed[key]
    metric = "Pooled text CER" if s["normalization"] == "english" else "Pooled CER"
    lines = [
        f"| Reader | {metric} ↓ | Edits / chars | Exact | No read |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    if s["status"] != "measured" or not s["rows"]:
        raise ValueError(f"No measurements for {key}")
    best = min(row["edits"] for row in s["rows"])
    for row in s["rows"]:
        n, edits, chars = s["n"], row["edits"], s["reference_characters"]
        if row["cer_pct"] != round(100 * edits / chars, 2):
            raise ValueError(f"Inconsistent pooled CER for {key}")
        if not (0 <= row["failed"] <= row["no_read"] <= n - row["exact"] <= n):
            raise ValueError(f"Inconsistent read counts for {key}")
        label = data["readers"][row["reader"]]["label"]
        rate = f"{row['cer_pct']:.2f}%"
        if edits == best and not s.get("seen_by") and not s.get("supplementary"):
            rate = f"**{rate}**"
        lines.append(f"| {label} | {rate} | {edits:,} / {chars:,} | "
                     f"{row['exact']} / {n} | {row['no_read']} / {n} |")
    return "\n".join(lines)


def tables(data):
    return [table(data, key) for key in ("documents", "signs", "english_scenes", "english_g1")]


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "docs/benchmarks.json"
    print("\n\n".join(tables(json.loads(path.read_text(encoding="utf-8")))))

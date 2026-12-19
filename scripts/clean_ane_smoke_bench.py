"""Benchmark exported Core ML packages on Apple Silicon with CPU_AND_NE."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _benchmark_package(
    path: Path,
    shapes: list[tuple[int, int, int, int]],
    *,
    warmup: int = 5,
    runs: int = 25,
) -> list[dict[str, Any]]:
    import coremltools as ct

    model = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    out_name = model.get_spec().description.output[0].name
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(42)
    for shape in shapes:
        rgb = rng.random(shape, dtype=np.float32)
        for _ in range(warmup):
            pred = model.predict({"rgb": rgb})[out_name]
        times_ms: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            pred = model.predict({"rgb": rgb})[out_name]
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        if not np.isfinite(pred).all():
            raise ValueError(f"Non-finite Core ML output from {path} at shape {shape}")
        rows.append(
            {
                "package": path.name,
                "shape": list(shape),
                "out_shape": list(pred.shape),
                "median_ms": round(float(np.median(times_ms)), 2),
                "p90_ms": round(float(np.quantile(times_ms, 0.90)), 2),
                "min_ms": round(float(np.min(times_ms)), 2),
            }
        )
    return rows


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke-dir", type=Path, default=Path("data/clean-retrain/smoke-coreml"))
    cli.add_argument("--baseline-dir", type=Path, default=None)
    cli.add_argument("--printed-baseline", type=Path, default=None)
    cli.add_argument("--warmup", type=int, default=5)
    cli.add_argument("--runs", type=int, default=25)
    cli.add_argument("--json-out", type=Path, default=None)
    args = cli.parse_args()

    loaded = [m for m in sys.modules if m == "ultralytics" or m.startswith("ultralytics.")]
    if loaded:
        raise RuntimeError(f"Unexpected Ultralytics import: {loaded}")

    targets: list[tuple[str, Path, list[tuple[int, int, int, int]], Path | None]] = [
        (
            "printed_h1_cspdarknet_s",
            args.smoke_dir / "HybridBraille_cspdarknet_s.mlpackage",
            [(1, 3, 1024, 1024)],
            args.printed_baseline,
        ),
        (
            "printed_h2_mobilenetv4",
            args.smoke_dir / "HybridBraille_mobilenetv4.mlpackage",
            [(1, 3, 1024, 1024)],
            args.printed_baseline,
        ),
        (
            "stage1_clean_yolox_s",
            args.smoke_dir / "NaturalStage1_yolox_s.mlpackage",
            [(1, 3, 960, 960), (1, 3, 1280, 1280)],
            (args.baseline_dir / "NaturalStage1.mlpackage") if args.baseline_dir else None,
        ),
        (
            "factorized_clean_yolox_s",
            args.smoke_dir / "NaturalStage2Factorized_yolox_s.mlpackage",
            [(1, 3, 256, 640)],
            (args.baseline_dir / "NaturalStage2Factorized.mlpackage") if args.baseline_dir else None,
        ),
        (
            "hybrid_h1_cspdarknet_s",
            args.smoke_dir / "NaturalStage2Hybrid_cspdarknet_s.mlpackage",
            [(1, 3, 160, 512)],
            (args.baseline_dir / "NaturalStage2Hybrid.mlpackage") if args.baseline_dir else None,
        ),
        (
            "hybrid_h2_mobilenetv4",
            args.smoke_dir / "NaturalStage2Hybrid_mobilenetv4.mlpackage",
            [(1, 3, 160, 512)],
            (args.baseline_dir / "NaturalStage2Hybrid.mlpackage") if args.baseline_dir else None,
        ),
    ]

    # The export guide writes unsuffixed names. Keep the experimental packages above usable too.
    for role, name, shapes in (
        ("printed", "HybridBraille.mlpackage", [(1, 3, 1024, 1024)]),
        ("stage1", "NaturalStage1.mlpackage", [(1, 3, 960, 960), (1, 3, 1280, 1280)]),
        ("factorized", "NaturalStage2Factorized.mlpackage", [(1, 3, 256, 640)]),
        ("hybrid", "NaturalStage2Hybrid.mlpackage", [(1, 3, 160, 512)]),
    ):
        baseline = args.printed_baseline if role == "printed" else (args.baseline_dir / name if args.baseline_dir else None)
        targets.append((role, args.smoke_dir / name, shapes, baseline))

    baseline_cache: dict[tuple[Path, tuple[int, ...]], dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    for label, pkg, shapes, base_pkg in targets:
        if not pkg.exists():
            continue
        rows = _benchmark_package(pkg, shapes, warmup=args.warmup, runs=args.runs)
        for row in rows:
            row["label"] = label
            if base_pkg is not None and base_pkg.exists():
                key = (base_pkg, tuple(row["shape"]))
                if key not in baseline_cache:
                    baseline_cache[key] = _benchmark_package(
                        base_pkg, [tuple(row["shape"])], warmup=args.warmup, runs=args.runs
                    )[0]
                base_ms = baseline_cache[key]["median_ms"]
                row["baseline_ms"] = base_ms
                row["ratio_vs_baseline"] = round(row["median_ms"] / max(1e-6, base_ms), 3)
                row["within_1_25x"] = row["ratio_vs_baseline"] <= 1.25
            results.append(row)
            print(json.dumps(row), flush=True)

    if not results:
        cli.error(f"No matching Core ML packages in {args.smoke_dir}")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

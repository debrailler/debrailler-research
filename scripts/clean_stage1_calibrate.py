"""Phase 2 clean-val calibration for clean-room Stage 1 (`CleanYOLOX-s`, nc=1).

Zero Ultralytics imports, strictly zero peeking at NSCR or BrailleBench.
Sweeps `(conf_thr, fallback_conf_thr)` with protected `ms1280` fallback on
`data/natural-scene-clean/manifest_v2.json` and writes `s1_selected.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from debrailler_data.annotation import ROOT
from debrailler_eval.natural_region import (
    complete_dense_paragraph_boxes,
    evaluate_stage1,
    make_region_model,
    merge_fragment_boxes,
    predict_regions_multiscale,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean_val_ablation import CleanValBundle  # noqa: E402


def _assert_zero_ultralytics() -> None:
    loaded = [m for m in sys.modules if m == "ultralytics" or m.startswith("ultralytics.")]
    if loaded:
        raise RuntimeError(f"Forbidden Ultralytics modules imported: {loaded}")


def calibrate_stage1(
    checkpoint: Path,
    *,
    manifest_path: Path,
    out_json: Path,
    device: str = "cuda",
) -> dict[str, Any]:
    _assert_zero_ultralytics()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    bundle = CleanValBundle(manifest_path)
    model = make_region_model(device=device, checkpoint=checkpoint).eval()
    _assert_zero_ultralytics()

    # Run primary 960 and fallback 1280 raw passes once at low threshold (0.15) to make sweep fast & exact
    # Actually call predict_regions_multiscale directly for exact parity on the small 35-scene clean_val set
    grid = [
        (c, fb)
        for c in (0.20, 0.25, 0.30, 0.35, 0.40)
        for fb in (0.35, 0.40, 0.45, 0.50)
        if fb >= c
    ]
    rows: list[dict[str, Any]] = []
    for conf_thr, fb_conf in grid:
        t0 = time.perf_counter()
        s1_raw = {}
        for sid in bundle.val_ids:
            boxes = predict_regions_multiscale(
                model,
                bundle.val_images[sid],
                imgsz=960,
                conf_thr=conf_thr,
                iou_thr=0.45,
                fallback_mode="ms1280",
                fallback_imgsz=1280,
                fallback_conf_thr=fb_conf,
            )
            boxes = complete_dense_paragraph_boxes(merge_fragment_boxes(boxes))
            s1_raw[sid] = boxes
        ms = 1000.0 * (time.perf_counter() - t0) / max(1, len(bundle.val_ids))

        neg_counts = {}
        for key, pool in (
            ("rf18", bundle.neg_rf),
            ("wkH15", bundle.neg_wk_h),
            ("wkN4", bundle.neg_wk_n),
            ("doc6", bundle.neg_doc),
        ):
            fp = 0
            for rgb in pool.values():
                b = predict_regions_multiscale(
                    model,
                    rgb,
                    imgsz=960,
                    conf_thr=conf_thr,
                    iou_thr=0.45,
                    fallback_mode="ms1280",
                    fallback_imgsz=1280,
                    fallback_conf_thr=fb_conf,
                )
                if b:
                    fp += 1
            neg_counts[key] = fp

        m = bundle.manifest
        m_34 = evaluate_stage1(m, "_val_34signs", s1_raw, merge=False)
        m_rf = evaluate_stage1(m, "_val_rf18", s1_raw, merge=False)
        m_wk = evaluate_stage1(m, "clean_val_wikimedia", s1_raw, merge=False)
        row = {
            "conf_thr": conf_thr,
            "fallback_conf_thr": fb_conf,
            "s34_cov": m_34["cell_coverage_recall_pct"],
            "s34_f1": m_34["region_f1_pct"],
            "rf18_cov": m_rf["cell_coverage_recall_pct"],
            "wk16_cov": m_wk["cell_coverage_recall_pct"],
            "wk16_zero": m_wk["scenes_zero_det"],
            "neg": neg_counts,
            "neg_total": sum(neg_counts.values()),
            "ms": round(ms, 2),
        }
        rows.append(row)
        print(
            f"  thr=({conf_thr:.2f}, fb={fb_conf:.2f}) | s34_cov={row['s34_cov']:.2f}% F1={row['s34_f1']:.2f}% "
            f"| rf18={row['rf18_cov']:.2f}% wk16={row['wk16_cov']:.2f}% (zero={row['wk16_zero']}) "
            f"| neg={neg_counts} | {row['ms']:.1f}ms",
            flush=True,
        )

    # Strict doc6 == 0 priority (Stage-2 rejects residual sign-header crops), then maximize coverage + F1
    winner = max(
        rows,
        key=lambda r: (
            -r["neg"]["doc6"],
            r["s34_cov"] >= 90.0,
            0.75 * r["s34_cov"] + 0.25 * r["s34_f1"] - 0.5 * r["neg_total"],
            r["conf_thr"],
        ),
    )

    rel_ckpt = str(checkpoint.resolve().relative_to(ROOT.resolve())) if checkpoint.resolve().is_relative_to(ROOT.resolve()) else str(checkpoint)
    ckpt_meta = torch.load(checkpoint, map_location="cpu", weights_only=True)
    arch_name = ckpt_meta.get("arch", "clean_yolox_s") if isinstance(ckpt_meta, dict) else "clean_yolox_s"
    selected = {
        "version": "clean_v4_s1",
        "arch": arch_name,
        "checkpoint": rel_ckpt,
        "imgsz": 960,
        "conf_thr": winner["conf_thr"],
        "iou_thr": 0.45,
        "fallback_mode": "ms1280",
        "fallback_imgsz": 1280,
        "fallback_conf_thr": winner["fallback_conf_thr"],
        "complete_paragraphs": True,
        "clean_val_metrics": winner,
        "gate2": {
            "s34_cov_ge_90": winner["s34_cov"] >= 90.0,
            "neg_doc6_zero": winner["neg"]["doc6"] == 0,
        },
        "gate2_passed": winner["s34_cov"] >= 90.0 and winner["neg"]["doc6"] == 0,
        "sweep": rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(selected, indent=2) + "\n")
    _assert_zero_ultralytics()
    return selected


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--manifest", type=Path, default=ROOT / "data/natural-scene-clean/manifest_v2.json")
    cli.add_argument("--out", type=Path, default=ROOT / "data/clean-retrain/stage1/s1_selected.json")
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    sel = calibrate_stage1(args.checkpoint, manifest_path=args.manifest, out_json=args.out, device=args.device)
    print("\n=== SELECTED STAGE 1 ===")
    print(json.dumps({k: sel[k] for k in ("conf_thr", "fallback_conf_thr", "clean_val_metrics", "gate2", "gate2_passed")}, indent=2))


if __name__ == "__main__":
    main()

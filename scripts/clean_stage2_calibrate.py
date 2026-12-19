"""Phase 3 Step 3C clean-val calibration for clean-room Stage-2 ensemble (`v4_clean`).

Zero Ultralytics imports, strictly zero peeking at NSCR or BrailleBench.
Keeps all `v3.5` geometric decoder constants frozen (`refine_columns`, `derotate`,
`merge_adjacent_regions`, `complete_paragraphs`, `hyb_solo_thr=1.0`) and sweeps
only the 5 Stage-2 probability/ensemble thresholds on `clean_val` (`manifest_v2.json`).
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
from debrailler_eval.natural_decode import (
    PredCell,
    decode_crop_cells,
    decode_scene_crops,
    ground_truth_scene_transcript,
    score_transcript,
    summarize_cer_records,
)
from debrailler_eval.natural_ensemble import fuse_two_arch_cells
from debrailler_eval.natural_region import (
    complete_dense_paragraph_boxes,
    make_region_model,
    merge_fragment_boxes,
    pad_region_box,
    predict_regions_multiscale,
)
from debrailler_train.natural_stage2_train import (
    make_stage2_model,
    predict_crop_cells_enhanced,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean_val_ablation import CleanValBundle  # noqa: E402


def _assert_zero_ultralytics() -> None:
    loaded = [m for m in sys.modules if m == "ultralytics" or m.startswith("ultralytics.")]
    if loaded:
        raise RuntimeError(f"Forbidden Ultralytics modules imported: {loaded}")


def _pred_raw(model, arm: str, rgb, cand_thr: float) -> list[PredCell]:
    return predict_crop_cells_enhanced(
        model,
        arm,
        rgb,
        conf_thr=cand_thr,
        tta_views=("orig", "hflip", "vflip"),
        view_conf_margin=0.15,
        tile_wide=True,
        tile_aspect_thr=10.0 if arm == "factorized" else 5.5,
        tile_window_aspect=7.0 if arm == "factorized" else 4.0,
        tile_overlap=0.35,
    )


def calibrate_stage2(
    s1_cfg_path: Path,
    fact_ckpt: Path,
    hyb_ckpt: Path,
    *,
    manifest_path: Path,
    out_json: Path,
    device: str = "cuda",
) -> dict[str, Any]:
    _assert_zero_ultralytics()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    t0 = time.perf_counter()
    bundle = CleanValBundle(manifest_path)
    s1_cfg = json.loads(s1_cfg_path.read_text())
    s1_model = make_region_model(device=device, checkpoint=ROOT / s1_cfg["checkpoint"]).eval()

    # 1. Run frozen Stage 1 on clean_val + negatives once
    s1_crops: dict[str, list[tuple[int, int, int, int]]] = {}
    for sid in bundle.val_ids:
        rgb = bundle.val_images[sid]
        rbs = predict_regions_multiscale(
            s1_model,
            rgb,
            imgsz=int(s1_cfg["imgsz"]),
            conf_thr=float(s1_cfg["conf_thr"]),
            iou_thr=float(s1_cfg.get("iou_thr", 0.45)),
            fallback_mode=s1_cfg.get("fallback_mode", "ms1280"),
            fallback_imgsz=int(s1_cfg.get("fallback_imgsz", 1280)),
            fallback_conf_thr=float(s1_cfg.get("fallback_conf_thr", 0.45)),
        )
        rbs = complete_dense_paragraph_boxes(merge_fragment_boxes(rbs))
        s1_crops[sid] = [pad_region_box(b, rgb.shape[1], rgb.shape[0]) for b in rbs]

    neg_s1_crops: dict[str, dict[str, list[tuple[int, int, int, int]]]] = {}
    for key, pool in (
        ("rf18", bundle.neg_rf),
        ("wkH15", bundle.neg_wk_h),
        ("wkN4", bundle.neg_wk_n),
        ("doc6", bundle.neg_doc),
    ):
        neg_s1_crops[key] = {}
        for nid, rgb in pool.items():
            rbs = predict_regions_multiscale(
                s1_model,
                rgb,
                imgsz=int(s1_cfg["imgsz"]),
                conf_thr=float(s1_cfg["conf_thr"]),
                iou_thr=float(s1_cfg.get("iou_thr", 0.45)),
                fallback_mode=s1_cfg.get("fallback_mode", "ms1280"),
                fallback_imgsz=int(s1_cfg.get("fallback_imgsz", 1280)),
                fallback_conf_thr=float(s1_cfg.get("fallback_conf_thr", 0.45)),
            )
            rbs = complete_dense_paragraph_boxes(merge_fragment_boxes(rbs))
            neg_s1_crops[key][nid] = [pad_region_box(b, rgb.shape[1], rgb.shape[0]) for b in rbs]
    del s1_model
    torch.cuda.empty_cache()

    # 2. Precompute raw Stage-2 candidate cells at min_cand_thr=0.20 once (fast exact threshold sweep!)
    min_cand = 0.20
    fact_model = make_stage2_model("factorized", device=device, checkpoint=fact_ckpt).eval()
    hyb_model = make_stage2_model("hybrid", device=device, checkpoint=hyb_ckpt).eval()
    _assert_zero_ultralytics()

    print("[cal-s2] Caching raw factorized + hybrid candidates on clean_val...", flush=True)
    e2e_cache: dict[str, list[tuple[tuple[int, int, int, int], list[PredCell], list[PredCell]]]] = {}
    for sid in bundle.val_ids:
        rgb = bundle.val_images[sid]
        e2e_cache[sid] = []
        for crop_box in s1_crops[sid]:
            x0, y0, x1, y1 = crop_box
            crop = rgb[y0:y1, x0:x1]
            e2e_cache[sid].append((crop_box, _pred_raw(fact_model, "factorized", crop, min_cand), _pred_raw(hyb_model, "hybrid", crop, min_cand)))

    wk_ora_cache: list[tuple[str, list[PredCell], list[PredCell]]] = []
    for sid in bundle.manifest["splits"]["clean_val_wikimedia"]:
        sc = bundle.manifest["scenes"][sid]
        rgb = bundle.val_images[sid]
        for seg in sc["segments"]:
            if not seg.get("cells_native") or not seg.get("transcript"):
                continue
            x0, y0, x1, y1 = pad_region_box(tuple(seg["box_native"]), rgb.shape[1], rgb.shape[0])
            crop = rgb[y0:y1, x0:x1]
            wk_ora_cache.append((seg["transcript"], _pred_raw(fact_model, "factorized", crop, min_cand), _pred_raw(hyb_model, "hybrid", crop, min_cand)))

    cu_cache: list[tuple[str, list[PredCell], list[PredCell]]] = []
    for _sid, crop, _cells, gt_text in bundle.closeup_strips:
        cu_cache.append((gt_text, _pred_raw(fact_model, "factorized", crop, min_cand), _pred_raw(hyb_model, "hybrid", crop, min_cand)))

    long_cache: list[tuple[str, list[PredCell], list[PredCell]]] = []
    for _sid, crop, _cells, gt_text in bundle.long_strips:
        long_cache.append((gt_text, _pred_raw(fact_model, "factorized", crop, min_cand), _pred_raw(hyb_model, "hybrid", crop, min_cand)))

    neg_cache: dict[str, dict[str, list[tuple[tuple[int, int, int, int], list[PredCell], list[PredCell]]]]] = {}
    for key, pool in (
        ("rf18", bundle.neg_rf),
        ("wkH15", bundle.neg_wk_h),
        ("wkN4", bundle.neg_wk_n),
        ("doc6", bundle.neg_doc),
    ):
        neg_cache[key] = {}
        for nid, rgb in pool.items():
            neg_cache[key][nid] = []
            for crop_box in neg_s1_crops[key][nid]:
                x0, y0, x1, y1 = crop_box
                crop = rgb[y0:y1, x0:x1]
                neg_cache[key][nid].append((crop_box, _pred_raw(fact_model, "factorized", crop, min_cand), _pred_raw(hyb_model, "hybrid", crop, min_cand)))

    print(f"[cal-s2] Cached all candidates in {time.perf_counter() - t0:.1f}s. Sweeping thresholds...", flush=True)

    def eval_cfg(
        fact_cand: float,
        hyb_cand: float,
        w_fact: float,
        matched_thr: float,
        fact_solo: float,
    ) -> dict[str, Any]:
        def fuse(fc: list[PredCell], hc: list[PredCell]) -> list[PredCell]:
            f_keep = [c for c in fc if c.score >= fact_cand]
            h_keep = [c for c in hc if c.score >= hyb_cand]
            return fuse_two_arch_cells(
                f_keep,
                h_keep,
                w_fact=w_fact,
                matched_thr=matched_thr,
                fact_solo_thr=fact_solo,
                hyb_solo_thr=1.0,
                use_log_odds=True,
            )

        def _shift_cells(cb: tuple[int, int, int, int], pcs: list[PredCell]) -> list[PredCell]:
            cx0, cy0, _, _ = cb
            return [
                PredCell(c.x0 + cx0, c.y0 + cy0, c.x1 + cx0, c.y1 + cy0, c.mask, c.score, c.bit_probs, c.border_dist)
                for c in pcs
            ]

        # E2E 34 signs (rf18 + wk16)
        e2e_recs_34 = []
        for sid in bundle.manifest["splits"]["_val_34signs"]:
            sc = bundle.manifest["scenes"][sid]
            gt_txt = ground_truth_scene_transcript(sc)
            crop_cells = [(cb, _shift_cells(cb, fuse(fc, hc))) for cb, fc, hc in e2e_cache[sid]]
            pred_txt, _ = decode_scene_crops(
                crop_cells,
                singleton_thr=fact_solo,
                refine_columns=True,
                derotate=True,
                merge_adjacent_regions=True,
            )
            e2e_recs_34.append(score_transcript(gt_txt, pred_txt))

        wk_recs = []
        for gt_txt, fc, hc in wk_ora_cache:
            pred_txt, _ = decode_crop_cells(fuse(fc, hc), singleton_thr=fact_solo, refine_columns=True, derotate=True)
            wk_recs.append(score_transcript(gt_txt, pred_txt))

        cu_recs = []
        for gt_txt, fc, hc in cu_cache:
            pred_txt, _ = decode_crop_cells(fuse(fc, hc), singleton_thr=fact_solo, refine_columns=True, derotate=True)
            cu_recs.append(score_transcript(gt_txt, pred_txt))

        long_recs = []
        for gt_txt, fc, hc in long_cache:
            pred_txt, _ = decode_crop_cells(fuse(fc, hc), singleton_thr=fact_solo, refine_columns=True, derotate=True)
            long_recs.append(score_transcript(gt_txt, pred_txt))

        negs = {}
        for key in ("rf18", "wkH15", "wkN4", "doc6"):
            nonempty = 0
            for nid, items in neg_cache[key].items():
                if not items:
                    continue
                crop_cells = [(cb, _shift_cells(cb, fuse(fc, hc))) for cb, fc, hc in items]
                pred_txt, _ = decode_scene_crops(
                    crop_cells,
                    singleton_thr=fact_solo,
                    refine_columns=True,
                    derotate=True,
                    merge_adjacent_regions=True,
                )
                if pred_txt.strip():
                    nonempty += 1
            negs[key] = nonempty

        s_e2e = summarize_cer_records(e2e_recs_34)
        s_wk = summarize_cer_records(wk_recs)
        s_cu = summarize_cer_records(cu_recs)
        s_long = summarize_cer_records(long_recs)
        return {
            "fact_cand_thr": fact_cand,
            "hyb_cand_thr": hyb_cand,
            "w_fact": w_fact,
            "matched_thr": matched_thr,
            "fact_solo_thr": fact_solo,
            "ora_wk105": s_wk["pooled_cer_pct"],
            "e2e_34": s_e2e["pooled_cer_pct"],
            "e2e_34_med": s_e2e["median_cer_pct"],
            "cu215": s_cu["pooled_cer_pct"],
            "long99": s_long["pooled_cer_pct"],
            "neg": negs,
            "neg_total": sum(negs.values()),
        }

    # Focused 24-point grid around the proven v3.5 operating point
    grid = [
        (fc, hc, wf, mt, fs)
        for fc in (0.25, 0.30)
        for hc in (0.25, 0.30)
        for wf in (0.65, 0.70, 0.75)
        for mt in (0.40, 0.42)
        for fs in (0.45,)
        if fs >= mt and fs >= fc
    ]
    results = []
    for idx, g in enumerate(grid, 1):
        r = eval_cfg(*g)
        results.append(r)
        print(
            f"  [{idx:2d}/{len(grid)}] fc={g[0]} hc={g[1]} wf={g[2]} mt={g[3]} fs={g[4]} | "
            f"ora_wk={r['ora_wk105']:.2f}% e2e_34={r['e2e_34']:.2f}% cu215={r['cu215']:.2f}% "
            f"long99={r['long99']:.2f}% neg={r['neg']}",
            flush=True,
        )
    # Rank: zero doc6 negs, low total negs (<=1), then lowest weighted clean_val CER
    winner = min(
        results,
        key=lambda r: (
            r["neg"]["doc6"],
            max(0, r["neg_total"] - 1),
            0.40 * r["e2e_34"] + 0.25 * r["cu215"] + 0.20 * r["ora_wk105"] + 0.15 * r["long99"] + 0.5 * r["neg_total"],
        ),
    )

    rel_fact = str(fact_ckpt.resolve().relative_to(ROOT.resolve())) if fact_ckpt.resolve().is_relative_to(ROOT.resolve()) else str(fact_ckpt)
    rel_hyb = str(hyb_ckpt.resolve().relative_to(ROOT.resolve())) if hyb_ckpt.resolve().is_relative_to(ROOT.resolve()) else str(hyb_ckpt)

    cfg = {
        "version": "clean_v4_accurate",
        "profile": "Accurate / Shutter",
        "arm": "factorized",
        "checkpoint": rel_fact,
        "conf_thr": winner["fact_solo_thr"],
        "singleton_thr": winner["fact_solo_thr"],
        "vflip_tta": False,
        "tta_views": ["orig", "hflip", "vflip"],
        "tta_view_conf_margin": 0.15,
        "tile_wide": True,
        "tile_aspect_thr": 10.0,
        "tile_window_aspect": 7.0,
        "tile_overlap": 0.35,
        "ensemble_hybrid": {
            "arm": "hybrid",
            "checkpoint": rel_hyb,
            "fact_cand_thr": winner["fact_cand_thr"],
            "hyb_cand_thr": winner["hyb_cand_thr"],
            "tta_views": ["orig", "hflip", "vflip"],
            "tta_view_conf_margin": 0.15,
            "tile_wide": True,
            "tile_aspect_thr": 5.5,
            "tile_window_aspect": 4.0,
            "tile_overlap": 0.35,
            "w_fact": winner["w_fact"],
            "matched_thr": winner["matched_thr"],
            "fact_solo_thr": winner["fact_solo_thr"],
            "hyb_solo_thr": 1.0,
            "use_log_odds": True,
        },
        "refine_columns": True,
        "derotate": True,
        "merge_adjacent_regions": True,
        "clean_val_metrics": winner,
        "gate3_clean_val": {
            "e2e_34_le_19_5": winner["e2e_34"] <= 19.5,
            "cu215_le_8_0": winner["cu215"] <= 8.0,
            "neg_doc6_zero": winner["neg"]["doc6"] == 0,
            "neg_total_le_1": winner["neg_total"] <= 1,
        },
        "notes": "Clean-room v4 2-architecture log-odds ensemble: CleanYOLOX-s (CSPDarknet-s) factorized + CleanHybridReader (MobileNetV4-Conv-Medium) verifier. Zero Ultralytics lineage; calibrated strictly on clean_val (manifest_v2.json).",
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(cfg, indent=2) + "\n")
    _assert_zero_ultralytics()
    return cfg


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--s1-cfg", type=Path, required=True)
    cli.add_argument("--factorized", type=Path, required=True)
    cli.add_argument("--hybrid", type=Path, required=True)
    cli.add_argument("--manifest", type=Path, default=ROOT / "data/natural-scene-clean/manifest_v2.json")
    cli.add_argument("--out", type=Path, default=ROOT / "data/clean-retrain/v4_clean/s2_accurate.json")
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    cfg = calibrate_stage2(
        args.s1_cfg,
        args.factorized,
        args.hybrid,
        manifest_path=args.manifest,
        out_json=args.out,
        device=args.device,
    )
    print("\n=== SELECTED STAGE 2 (CLEAN VAL) ===")
    print(json.dumps({"clean_val_metrics": cfg["clean_val_metrics"], "gate3_clean_val": cfg["gate3_clean_val"]}, indent=2))


if __name__ == "__main__":
    main()

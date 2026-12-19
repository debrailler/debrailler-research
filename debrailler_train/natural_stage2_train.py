"""Train the factorized detector or hybrid reader on cropped Braille signs."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from debrailler_data.annotation import ROOT, load_image
from debrailler_eval.clean_val import closeup_strips
from debrailler_eval.natural_decode import (
    PredCell,
    decode_crop_cells,
    decode_scene_crops,
    ground_truth_scene_transcript,
    score_transcript,
    summarize_cer_records,
)
from debrailler_eval.natural_region import (
    COCO_YOLOX_S_PATH,
    RTMDET_S_INIT_PATH,
    make_region_model,
    merge_fragment_boxes,
    pad_region_box,
    predict_regions,
)
from debrailler_eval.natural_stage2 import ARM_GEOMETRY, predict_crop_cells_enhanced
from debrailler_train.clean_hybrid import CleanHybridReader
from debrailler_train.clean_loss import CleanFactorizedDetectionLoss
from debrailler_train.clean_rtmdet import CleanRTMDetS
from debrailler_train.clean_yolox import CleanYOLOX
from debrailler_train.hybrid_data import sha
from debrailler_train.losses import bits_loss, focal_heatmap_loss
from debrailler_train.natural_stage2_data import (
    augment_stage2_crop,
    extract_jittered_pos_crop,
    extract_random_neg_crop,
    load_clean_book_replay_entries,
    load_stage2_corpus,
    mask_to_bitvec,
)


def make_stage2_model(
    arm: str,
    *,
    device: str = "cpu",
    seed: int = 20261206,
    pretrained: bool = True,
    checkpoint: Path | None = None,
    init_weights: Path | None = None,
    clean: bool = True,
    backbone: str | None = None,
) -> torch.nn.Module:
    """Load a trained reader strictly, or transfer compatible weights before training."""
    if not clean or arm not in ARM_GEOMETRY:
        raise ValueError(f"Expected a clean factorized or hybrid model, got {arm!r}")
    if checkpoint and init_weights:
        raise ValueError("Supply either a checkpoint or initialization weights")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    path = checkpoint or init_weights
    state = torch.load(path, map_location="cpu", weights_only=True) if path else {}
    sd = state.get("ema") or state.get("model") or state.get("state_dict") or state
    if arm == "hybrid":
        bb = backbone or state.get("backbone")
        if bb is None:
            if "encoder.stem.conv.conv.weight" in sd:
                bb = "cspdarknet_s"
            elif "encoder.stem_0.weight" in sd:
                bb = "convnext_nano"
            else:
                bb = "mobilenetv4_conv_medium"
        model = CleanHybridReader(backbone=bb, seed=seed)
        if path:
            model.load_state_dict(sd, strict=True)
    else:
        arch = backbone or state.get("arch")
        if arch is None:
            arch = "clean_yolox_s" if "backbone.backbone.stem.conv.conv.weight" in sd else "clean_rtmdet_s"
        if arch not in ("clean_rtmdet_s", "clean_yolox_s"):
            raise ValueError(f"Unsupported detector {arch!r}")
        detector = CleanRTMDetS if arch == "clean_rtmdet_s" else CleanYOLOX
        model = detector(nc=7, reg_max=int(state.get("reg_max", 16)))
        if checkpoint:
            model.load_state_dict(sd, strict=True)
        elif init_weights:
            matched, total = model.load_matching_tensors(init_weights)
            print(f"Transferred {matched}/{total} tensors from {init_weights.name}", flush=True)
        elif pretrained:
            if arch == "clean_rtmdet_s":
                model.load_rtmdet_coco(RTMDET_S_INIT_PATH)
            else:
                model.load_yolox_coco(COCO_YOLOX_S_PATH)
    return model.to(device)


def build_factorized_targets(
    samples: list[tuple[np.ndarray, np.ndarray]],
    *,
    canvas_w: int,
    canvas_h: int,
    device: str,
) -> dict[str, torch.Tensor]:
    imgs = np.stack([s[0] for s in samples])
    boxes_l, cls_l, idx_l, bits_l = [], [], [], []
    scale = np.array([canvas_w, canvas_h, canvas_w, canvas_h], dtype=np.float32)
    for i, (_, arr) in enumerate(samples):
        if len(arr):
            xyxy = arr[:, :4]
            xywh = np.concatenate(((xyxy[:, :2] + xyxy[:, 2:]) * 0.5, xyxy[:, 2:] - xyxy[:, :2]), axis=1) / scale
            boxes_l.append(xywh.astype(np.float32))
            idx_l.append(np.full(len(arr), i, dtype=np.int64))
            cls_l.append(np.zeros((len(arr), 1), dtype=np.float32))
            bits_l.append(np.asarray([mask_to_bitvec(int(m)) for m in arr[:, 4]], dtype=np.float32))

    if boxes_l:
        bboxes = torch.from_numpy(np.concatenate(boxes_l, axis=0)).to(device)
        cls = torch.from_numpy(np.concatenate(cls_l, axis=0)).to(device)
        batch_idx = torch.from_numpy(np.concatenate(idx_l, axis=0)).to(device)
        bits = (
            torch.from_numpy(np.concatenate(bits_l, axis=0)).to(device)
            if bits_l
            else torch.zeros((0, 6), device=device)
        )
    else:
        bboxes = torch.zeros((0, 4), dtype=torch.float32, device=device)
        cls = torch.zeros((0, 1), dtype=torch.float32, device=device)
        batch_idx = torch.zeros((0,), dtype=torch.int64, device=device)
        bits = torch.zeros((0, 6), dtype=torch.float32, device=device)

    return {
        "img": torch.from_numpy(imgs.transpose(0, 3, 1, 2).copy()).to(device).float() / 255.0,
        "bboxes": bboxes,
        "cls": cls,
        "batch_idx": batch_idx,
        "bits": bits,
    }


def build_hybrid_targets(
    samples: list[tuple[np.ndarray, np.ndarray]],
    *,
    canvas_w: int,
    canvas_h: int,
    device: str,
    neg_weight: float = 2.0,
) -> dict[str, torch.Tensor]:
    """Build CenterNet stride-4 center heatmaps + 3x3 bit targets for HybridReader fine-tuning."""
    bs = len(samples)
    mh, mw = canvas_h // 4, canvas_w // 4
    imgs = np.stack([s[0] for s in samples])
    heat = np.zeros((bs, 3, mh, mw), dtype=np.float32)
    heat_mask = np.zeros((bs, 3, mh, mw), dtype=np.float32)
    bits = np.zeros((bs, 6, mh, mw), dtype=np.float32)
    bits_mask = np.zeros((bs, mh, mw), dtype=np.float32)

    yy, xx = np.mgrid[0:mh, 0:mw].astype(np.float32)

    for i, (_, arr) in enumerate(samples):
        # Supervise ONLY channel 2 (cell_center); mask channels 0 (recto_dot) & 1 (verso_dent)
        is_neg = len(arr) == 0
        heat_mask[i, 2, :, :] = neg_weight if is_neg else 1.0
        for x0, y0, x1, y1, mask_f in arr:
            cx = 0.5 * (x0 + x1) / 4.0
            cy = 0.5 * (y0 + y1) / 4.0
            ch_m = max(2.0, (y1 - y0) / 4.0)
            cw_m = max(1.5, (x1 - x0) / 4.0)
            sig_x = max(0.8, 0.25 * cw_m)
            sig_y = max(1.0, 0.22 * ch_m)
            ix = int(np.clip(round(cx), 0, mw - 1))
            iy = int(np.clip(round(cy), 0, mh - 1))
            g = np.exp(-0.5 * (((xx - ix) / sig_x) ** 2 + ((yy - iy) / sig_y) ** 2))
            heat[i, 2] = np.maximum(heat[i, 2], g)
            heat[i, 2, iy, ix] = 1.0

            bvec = mask_to_bitvec(int(mask_f))
            y_lo, y_hi = max(0, iy - 1), min(mh, iy + 2)
            x_lo, x_hi = max(0, ix - 1), min(mw, ix + 2)
            bits_mask[i, y_lo:y_hi, x_lo:x_hi] = 1.0
            for b in range(6):
                bits[i, b, y_lo:y_hi, x_lo:x_hi] = bvec[b]

    return {
        "img": torch.from_numpy(imgs.transpose(0, 3, 1, 2).copy()).to(device).float() / 255.0,
        "heat": torch.from_numpy(heat).to(device),
        "heat_mask": torch.from_numpy(heat_mask).to(device),
        "bits": torch.from_numpy(bits).to(device),
        "bits_mask": torch.from_numpy(bits_mask).to(device),
    }


def preflight_stage2(args: argparse.Namespace) -> dict:
    """Check each requested source before loading images or allocating the model."""
    manifest = json.loads(args.manifest.read_text())
    cfg = json.loads(args.stage1_cfg.read_text())
    for path in (args.init_weights, ROOT / cfg["checkpoint"]):
        if not path.is_file():
            raise FileNotFoundError(path)
    if min(args.epochs, args.batch_size, args.samples_per_epoch, args.min_window_cells) < 1:
        raise ValueError("Training budgets and window size must be positive")
    if not 0 <= args.neg_prob < 1:
        raise ValueError("--neg-prob must be in [0, 1)")
    train_ids = set()
    val_ids = set()
    for split, pool in (
        (args.split, train_ids),
        (args.wikimedia_split, train_ids),
        (args.closeup_split, train_ids),
        (args.val_split, val_ids),
        (args.closeup_val_split, val_ids),
    ):
        if split is None:
            continue
        ids = manifest["splits"].get(split)
        if not ids:
            raise ValueError(f"Missing or empty Stage 2 split {split!r}")
        for sid in ids:
            scene = manifest["scenes"][sid]
            if not (ROOT / scene["image"]).is_file():
                raise FileNotFoundError(scene["image"])
            if not any(seg.get("cells_native") for seg in scene["segments"]):
                raise ValueError(f"Stage 2 requires cell labels in {split!r}")
        pool.update(ids)
    if train_ids & val_ids:
        raise ValueError("Stage 2 training and validation scenes overlap")
    weights = {"wild": args.wild_weight}
    if args.wikimedia_split:
        weights["wikimedia"] = args.wikimedia_weight
    if args.closeup_split:
        weights["closeup"] = args.closeup_weight
    if args.book_replay:
        if not manifest.get("clean_book_replay"):
            raise ValueError("--book-replay requires clean_book_replay in the manifest")
        for item in manifest["clean_book_replay"]:
            if not (ROOT / item["annotation"]).is_file():
                raise FileNotFoundError(item["annotation"])
        weights["book"] = args.book_weight
    if any(not math.isfinite(w) or w <= 0 for w in weights.values()):
        raise ValueError("Each enabled source must have positive weight")
    return {
        "train_scenes": len(train_ids),
        "val_scenes": len(val_ids),
        "mixture": {k: v / sum(weights.values()) for k, v in weights.items()},
        "manifest_sha256": sha(args.manifest),
        "stage1_cfg_sha256": sha(args.stage1_cfg),
        "init_sha256": sha(args.init_weights),
    }


def _validation_data(args, manifest):
    # Training uses the single-scale Stage 1 pass. The final sweep also runs the fallback.
    cfg = json.loads(args.stage1_cfg.read_text())
    model = make_region_model(device=args.device, checkpoint=ROOT / cfg["checkpoint"]).eval()
    scenes = []
    for sid in manifest["splits"][args.val_split]:
        if sid == "wild_BRA432_jpg":  # notebook excluded from the sign selection objective
            continue
        scene = manifest["scenes"][sid]
        rgb = np.asarray(load_image(ROOT / scene["image"], "RGB"))
        boxes = predict_regions(model, rgb, imgsz=cfg["imgsz"], conf_thr=cfg["conf_thr"], iou_thr=cfg["iou_thr"])
        crops = [pad_region_box(b, rgb.shape[1], rgb.shape[0]) for b in merge_fragment_boxes(boxes)]
        if not ground_truth_scene_transcript(scene):
            raise ValueError("Sign validation requires transcripts")
        scenes.append((scene, rgb, crops))
    if not scenes:
        raise ValueError("No validation signs")
    strips = closeup_strips(manifest, args.closeup_val_split) if args.closeup_val_split else []
    if args.closeup_val_split and not strips:
        raise ValueError("No usable close-up validation strips")
    negatives = []
    for item in manifest["negatives"]["neg_val_sign_crops"]:
        rgb = np.asarray(load_image(ROOT / item["image"], "RGB"))
        x0, y0, x1, y1 = item["crop_box"]
        negatives.append(rgb[y0:y1, x0:x1].copy())
    for item in manifest["negatives"].get("neg_val_wikimedia_full", []):
        rgb = np.asarray(load_image(ROOT / item["image"], "RGB"))
        if max(rgb.shape[:2]) > 1024:
            scale = 1024.0 / max(rgb.shape[:2])
            rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        negatives.append(rgb)
    return scenes, strips, negatives


def evaluate_stage2_val(model, arm, scenes, strips, negatives):
    """Score the EMA using the single-pass validation objective for checkpoint selection."""
    model.eval()

    def read(rgb):
        return predict_crop_cells_enhanced(model, arm, rgb, conf_thr=0.45 if arm == "hybrid" else 0.35)

    def shifted(cells, x, y):
        return [
            PredCell(c.x0 + x, c.y0 + y, c.x1 + x, c.y1 + y, c.mask, c.score, c.bit_probs, c.border_dist)
            for c in cells
        ]

    oracle_records, scene_records, closeup_records = [], [], []
    for scene, rgb, crops in scenes:
        for seg in scene["segments"]:
            if not seg["cells_native"] or not seg["transcript"]:
                continue
            bx0, by0, bx1, by1 = seg["box_native"]
            margin = 0.35 * max(4.0, by1 - by0)
            x, y, r, b = pad_region_box(tuple(seg["box_native"]), rgb.shape[1], rgb.shape[0])
            cells = [
                c
                for c in shifted(read(rgb[y:b, x:r]), x, y)
                if bx0 - margin <= c.cx <= bx1 + margin and by0 - margin <= c.cy <= by1 + margin
            ]
            hyp, _ = decode_crop_cells(cells, singleton_thr=0.45)
            oracle_records.append(score_transcript(seg["transcript"], hyp))
        results = []
        for box in crops:
            x, y, r, b = box
            results.append((box, shifted(read(rgb[y:b, x:r]), x, y)))
        hyp, _ = decode_scene_crops(results, singleton_thr=0.45)
        scene_records.append(score_transcript(ground_truth_scene_transcript(scene), hyp))
    for _, rgb, _, ref in strips:
        hyp, _ = decode_crop_cells(read(rgb), singleton_thr=0.45)
        closeup_records.append(score_transcript(ref, hyp))

    ora = summarize_cer_records(oracle_records)
    e2e = summarize_cer_records(scene_records)
    cu = summarize_cer_records(closeup_records) if closeup_records else None
    neg_fp = sum(len(decode_crop_cells(read(rgb), singleton_thr=0.45)[1]) for rgb in negatives)
    if cu is not None:
        obj = (
            0.35 * e2e["pooled_cer_pct"]
            + 0.30 * ora["pooled_cer_pct"]
            + 0.25 * cu["pooled_cer_pct"]
            + 0.10 * e2e["median_cer_pct"]
            + 0.15 * neg_fp
        )
    else:
        obj = (
            0.45 * e2e["pooled_cer_pct"]
            + 0.35 * ora["pooled_cer_pct"]
            + 0.20 * e2e["median_cer_pct"]
            + 0.15 * neg_fp
        )
    return obj, {
        "ora_pool": ora["pooled_cer_pct"],
        "e2e_pool": e2e["pooled_cer_pct"],
        "e2e_med": e2e["median_cer_pct"],
        "cu_pool": cu["pooled_cer_pct"] if cu else None,
        "neg_direct": neg_fp,
        "obj": round(obj, 3),
    }


def _update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, p in zip(ema.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema.buffers(), model.buffers()):
            eb.copy_(b)


def train_stage2(args: argparse.Namespace) -> dict:
    preflight = preflight_stage2(args)
    manifest = json.loads(args.manifest.read_text())
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    arm, device, seed = args.arm, args.device, args.seed
    epochs, batch_size, neg_prob = args.epochs, args.batch_size, args.neg_prob
    lr = args.lr if args.lr is not None else (5e-4 if arm == "factorized" else 3e-4)
    rng = np.random.default_rng(seed)
    geom = ARM_GEOMETRY[arm]
    cw, ch = geom["canvas_w"], geom["canvas_h"]
    aug_kwargs = dict(geom)
    if args.strong_geom:
        aug_kwargs.update(max_rot_deg=22.0, shear_max=0.08, scale_range=(0.70, 1.40), invert_prob=0.15)
    if args.v3_aug:
        aug_kwargs.update(persp_prob=0.45, glare_prob=0.30)

    def segments(entries):
        return [(entry, i) for entry in entries for i in range(len(entry.segments))]

    extra = set(manifest["splits"].get(args.wikimedia_split, []))
    entries, neg_imgs = load_stage2_corpus(manifest, args.split, extra_neg_scene_ids=extra)
    wild_pool = segments(entries)
    if neg_prob and not neg_imgs:
        raise ValueError("No training negatives available. Supply negatives or use --neg-prob 0")
    pools = {}
    if args.wikimedia_split:
        wiki, _ = load_stage2_corpus(manifest, args.wikimedia_split, load_negatives=False)
        # Sublinear sampling keeps large maps from dominating small plaques.
        weights = np.sqrt([len(e.segments) for e in wiki])
        wiki_probs = weights / weights.sum()
    if args.closeup_split:
        closeups, _ = load_stage2_corpus(manifest, args.closeup_split, load_negatives=False)
        pools["closeup"] = segments(closeups)
    if args.book_replay:
        pools["book"] = segments(load_clean_book_replay_entries(manifest))
        if not pools["book"]:
            raise ValueError("No single-sided book lines available for replay")

    src_names = list(preflight["mixture"])
    src_probs = list(preflight["mixture"].values())
    n_pos_per_epoch = args.samples_per_epoch
    validation = _validation_data(args, manifest)
    model = make_stage2_model(arm, device=device, seed=seed, init_weights=args.init_weights)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    if "ultralytics" in sys.modules:
        raise RuntimeError("Unexpected Ultralytics import")
    factorized = arm == "factorized"
    if factorized:
        criterion = CleanFactorizedDetectionLoss(model, bit_weight=2.0).to(device)
    body = [p for name, p in model.named_parameters() if not name.startswith("head.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": body, "lr": lr * (0.50 if factorized else 0.35)},
            {"params": model.head.parameters(), "lr": lr},
        ],
        weight_decay=5e-4 if factorized else 1e-3,
    )
    steps_per_epoch = max(1, math.ceil(n_pos_per_epoch / max(1, int(round(batch_size * (1.0 - neg_prob))))))
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(total_steps // 10, 150)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    empty_cells = np.zeros((0, 5), dtype=np.float32)

    best_obj = 1e9
    history: list[dict] = []
    global_step = 0
    eval_every = max(10, epochs // 6)
    drawn_counts = Counter()
    arch = (
        "clean_hybrid"
        if not factorized
        else ("clean_rtmdet_s" if isinstance(model, CleanRTMDetS) else "clean_yolox_s")
    )

    def save(name, epoch):
        payload = {
            "arm": arm,
            "clean": True,
            "arch": arch,
            "ema": ema.state_dict(),
            "model": model.state_dict(),
            "epoch": epoch,
            "split": args.split,
            "val_split": args.val_split,
            "seed": seed,
            "geometry": geom,
        }
        if factorized:
            payload["reg_max"] = model.reg_max
        else:
            payload["backbone"] = model.backbone_name
        torch.save(payload, out_dir / name)

    for epoch in range(1, epochs + 1):
        model.train()
        wild_order = rng.permutation(len(wild_pool))
        w_ptr = 0
        ep_loss = 0.0
        n_batches = 0
        pos_drawn = 0
        while pos_drawn < n_pos_per_epoch:
            samples = []
            for _ in range(batch_size):
                if neg_imgs and rng.random() < neg_prob:
                    src = "real_neg"
                    crop = extract_random_neg_crop(neg_imgs[int(rng.integers(len(neg_imgs)))], rng)
                    cells = empty_cells
                else:
                    src = src_names[int(rng.choice(len(src_names), p=src_probs))] if len(src_names) > 1 else "wild"
                    if src == "wild":
                        entry, si = wild_pool[wild_order[w_ptr % len(wild_order)]]
                        w_ptr += 1
                        window = None
                    elif src == "wikimedia":
                        entry = wiki[int(rng.choice(len(wiki), p=wiki_probs))]
                        si = int(rng.integers(len(entry.segments)))
                        window = 18 if len(entry.segments[si][2]) > 18 and rng.random() < 0.65 else None
                    else:
                        entry, si = pools[src][int(rng.integers(len(pools[src])))]
                        window = 14
                    crop, cells = extract_jittered_pos_crop(
                        entry,
                        si,
                        rng,
                        max_window_cells=window,
                        min_window_cells=args.min_window_cells,
                    )
                    pos_drawn += 1
                drawn_counts[src] += 1
                samples.append(augment_stage2_crop(crop, cells, rng=rng, **aug_kwargs))

            optimizer.zero_grad(set_to_none=True)
            if factorized:
                batch = build_factorized_targets(samples, canvas_w=cw, canvas_h=ch, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    preds = model(batch["img"])
                    loss_vec, _ = criterion(preds, batch)
                    loss = loss_vec.sum()
            else:
                batch = build_hybrid_targets(samples, canvas_w=cw, canvas_h=ch, device=device, neg_weight=2.0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(batch["img"])
                    heat_l = focal_heatmap_loss(out[:, :3], batch["heat"], batch["heat_mask"])
                    bit_l = bits_loss(out[:, 3:9], batch["bits"], batch["bits_mask"])
                    loss = heat_l[2] + 2.0 * bit_l

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at arm={arm} ep={epoch} step={global_step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            ema_decay = 0.995 * (1.0 - math.exp(-global_step / 250.0))
            _update_ema(ema, model, ema_decay)
            ep_loss += float(loss.item())
            n_batches += 1

        if epoch % eval_every == 0 or epoch == epochs:
            obj, row = evaluate_stage2_val(ema, arm, *validation)
            row.update(epoch=epoch, step=global_step, loss=round(ep_loss / n_batches, 4))
            history.append(row)
            print(json.dumps(row), flush=True)
            if obj < best_obj:
                best_obj = obj
                save("best.pt", epoch)
    save("last.pt", epochs)
    result = {
        **vars(args),
        **preflight,
        "lr": lr,
        "geometry": geom,
        "arch": arch,
        "drawn_counts": drawn_counts,
        "history": history,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=tuple(ARM_GEOMETRY))
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/natural-scene-clean/manifest_v2.json")
    ap.add_argument("--stage1-cfg", type=Path, required=True)
    ap.add_argument("--split", default="clean_train_wild")
    ap.add_argument("--val-split", default="clean_val_v2_wild")
    ap.add_argument("--wikimedia-split")
    ap.add_argument("--closeup-split")
    ap.add_argument("--closeup-val-split")
    ap.add_argument("--book-replay", action="store_true")
    ap.add_argument("--wild-weight", type=float, default=0.25)
    ap.add_argument("--wikimedia-weight", type=float, default=0.35)
    ap.add_argument("--closeup-weight", type=float, default=0.15)
    ap.add_argument("--book-weight", type=float, default=0.25)
    ap.add_argument(
        "--samples-per-epoch", type=int, default=1000, help="Positive draws before finishing the last batch"
    )
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--min-window-cells", type=int, default=2)
    ap.add_argument("--strong-geom", action="store_true")
    ap.add_argument("--v3-aug", action="store_true")
    ap.add_argument("--init-weights", type=Path, required=True, help="Raw light checkpoint or printed reader")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=130)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--neg-prob", type=float, default=0.18)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.preflight_only:
        print(json.dumps(preflight_stage2(args), indent=2))
    else:
        train_stage2(args)


if __name__ == "__main__":
    main()

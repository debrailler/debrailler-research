"""Pretrain a 63-pattern cell detector on augmented public page tiles."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchvision.ops import nms

from debrailler_data.annotation import ROOT, Annotation, load_image
from debrailler_data.cell_detector import build_targets, tile_origins
from debrailler_train.cell_detector_light_data import LightTileStream, Prefetcher
from debrailler_train.cell_page import Detection, assemble_page, remap_detections
from debrailler_train.clean_loss import AnchorFreeDetectionLoss
from debrailler_train.clean_rtmdet import RTMDET_S_COCO_SHA256, CleanRTMDetS
from debrailler_train.clean_yolox import YOLOX_S_COCO_SHA256, CleanYOLOX
from debrailler_train.hybrid_data import load_manifest_roster, sha

DEFAULT_OUT = ROOT / "data/clean-retrain/light-v2-rtmdet"
DEFAULT_COCO = ROOT / "data/clean-init/yolox_s.pth"
DEFAULT_RTMDET_COCO = ROOT / "data/clean-init/rtmdet_s_8xb32-300e_coco.pth"
DEFAULT_MANIFEST = ROOT / "data/public-pages/manifest.json"


def _assert_zero_ultralytics() -> None:
    loaded = [m for m in sys.modules if m == "ultralytics" or m.startswith("ultralytics.")]
    if loaded:
        raise RuntimeError(f"Forbidden Ultralytics modules imported: {loaded}")


def _load_pages_from_manifest(manifest_path: Path, split: str = "train"):
    rows, _ = load_manifest_roster(manifest_path, split)
    pages = []
    for row in rows:
        ann = Annotation.load(ROOT / row["annotation"])
        if (ann.id, ann.source, ann.image_path().resolve()) != (
            row["id"], row["source"], (ROOT / row["image"]).resolve()
        ):
            raise ValueError(f"Unpaired annotation {ann.id}")
        rgb = np.asarray(load_image(ann.image_path(), "RGB"), dtype=np.uint8).copy()
        pages.append({"pixels": rgb, "targets": build_targets(ann)})
    return rows, pages


def _atomic_save(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def filter_cell_output(output: torch.Tensor, confidence: float = 0.25, iou: float = 0.5) -> torch.Tensor:
    """Decode [67, A] detector output to [N, 6] (x1, y1, x2, y2, score, pattern 1..63)."""
    if output.ndim != 2 or output.shape[0] != 67 or not torch.isfinite(output).all():
        raise ValueError(f"Invalid nc=63 detector output shape {tuple(output.shape)}")
    score, cls = output[4:].max(0)
    keep = (score >= confidence) & (output[2] > 0) & (output[3] > 0)
    if not keep.any():
        return torch.zeros((0, 6), dtype=torch.float32, device=output.device)
    xywh = output[:4, keep].T.float()
    boxes = torch.cat((xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), dim=1)
    scores = score[keep].float()
    selected = nms(boxes, scores, iou)
    return torch.cat((boxes[selected], scores[selected, None], (cls[keep][selected, None] + 1).float()), dim=1)


@torch.inference_mode()
def predict_page_clean(
    model: torch.nn.Module,
    pixels: np.ndarray,
    *,
    image_name: str,
    page_id: str,
    size: int = 1024,
    overlap: int = 256,
    confidence: float = 0.25,
    iou: float = 0.5,
) -> Annotation:
    """Tiled inference on a full RGB uint8 page (zero Ultralytics)."""
    height, width = pixels.shape[:2]
    origins = tile_origins(width, height, size, overlap)
    xs, ys = sorted({x for x, _ in origins}), sorted({y for _, y in origins})

    def owned(center: float, origin: int, positions: list[int], extent: int) -> bool:
        idx = positions.index(origin)
        lo = 0.0 if idx == 0 else (positions[idx - 1] + origin + size) / 2.0
        hi = float(extent) if idx + 1 == len(positions) else (origin + positions[idx + 1] + size) / 2.0
        return lo <= center < hi

    device = next(model.parameters()).device
    model.eval()
    detections: list[Detection] = []
    for x, y in origins:
        tile = np.full((size, size, 3), 114, np.uint8)
        h, w = min(size, height - y), min(size, width - x)
        tile[:h, :w] = pixels[y : y + h, x : x + w]
        tensor = torch.from_numpy(tile.transpose(2, 0, 1).copy())[None].to(device).float() / 255.0
        output = model(tensor)[0][0].float()
        candidates = filter_cell_output(output, confidence=confidence, iou=iou).cpu().tolist()
        local: list[Detection] = []
        for left, top, right, bottom, score, pattern in candidates:
            cx, cy = (left + right) / 2.0 + x, (top + bottom) / 2.0 + y
            if owned(cx, x, xs, width) and owned(cy, y, ys, height):
                local.append(Detection((left, top, right, bottom), int(pattern), score))
        detections.extend(remap_detections(local, origin=(x, y)))
    return assemble_page(image_name, page_id, (width, height), detections)


def evaluate_public_p16(
    checkpoint: Path,
    *,
    use_ema: bool = True,
    device: str = "cuda",
    manifest: Path = DEFAULT_MANIFEST,
    split: str = "val",
) -> dict[str, Any]:
    """Evaluate `clean-light` on public pitch-normalized (p16) pages (zero Ultralytics)."""
    from PIL import Image

    from debrailler_eval.metrics import edit_distance, normalize

    _assert_zero_ultralytics()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    use_ema = use_ema and "ema" in ckpt
    sd = ckpt["ema"] if use_ema else ckpt.get("model", ckpt)
    if ckpt.get("arch") == "clean_rtmdet_s" or "backbone.stem.0.conv.weight" in sd:
        model: Any = CleanRTMDetS(nc=63, reg_max=int(ckpt.get("reg_max", 16)))
    else:
        model = CleanYOLOX(nc=63, reg_max=int(ckpt.get("reg_max", 16)))
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    rows, _ = load_manifest_roster(manifest, split)

    total_edits = 0
    total_ref = 0
    neg_insertions = 0
    neg_nonempty = 0
    neg_pages = 0
    pos_pages = 0
    empty_pos = 0
    total_cells = 0

    for row in rows:
        ann = Annotation.load(ROOT / row["annotation"])
        with load_image(ann.image_path(), "RGB") as img:
            w, h = img.size
            is_neg = "negative" in ann.tags or len(ann.recto_cells()) == 0
            if not is_neg and ann.scale and ann.scale.get("dot_pitch"):
                scale = 16.0 / float(ann.scale["dot_pitch"])
                nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
                pixels = np.asarray(img.resize((nw, nh), Image.Resampling.BILINEAR)).copy()
            else:
                pixels = np.asarray(img).copy()
        pred = predict_page_clean(model, pixels, image_name=row["image"], page_id=row["id"])
        pred_text = normalize("\n".join(pred.lines))
        ref_text = normalize("\n".join(ann.lines))
        if is_neg:
            neg_pages += 1
            ins = len(pred_text.replace("\n", "").replace(" ", ""))
            neg_insertions += ins
            if ins > 0:
                neg_nonempty += 1
        else:
            pos_pages += 1
            total_cells += len(pred.cells)
            if not pred.cells:
                empty_pos += 1
            total_edits += edit_distance(ref_text, pred_text)
            total_ref += len(ref_text)

    _assert_zero_ultralytics()
    return {
        "checkpoint": str(checkpoint),
        "weights": "ema" if use_ema else "model",
        "split": split,
        "pages": len(rows),
        "positive_pages": pos_pages,
        "empty_positive_pages": empty_pos,
        "cells_positive_pages": total_cells,
        "edits": total_edits,
        "ref_chars": total_ref,
        "pooled_cer": round(total_edits / max(1, total_ref), 6),
        "negative_pages": neg_pages,
        "negative_nonempty": neg_nonempty,
        "negative_insertions": neg_insertions,
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    _assert_zero_ultralytics()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if min(args.steps, args.batch_size, args.workers, args.save_every) < 1:
        raise ValueError("Steps, batch size, workers and save interval must be positive")
    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.pt"
    journal_path = out_dir / "updates.jsonl"

    rows, pages = _load_pages_from_manifest(args.manifest, split=args.split)
    stream = LightTileStream(
        pages,
        [r["id"] for r in rows],
        [r["source"] for r in rows],
        seed=args.seed,
        batch_size=args.batch_size,
        enabled=True,
        light=True,
    )

    arch = args.arch
    if arch == "clean_rtmdet_s":
        coco_path = args.coco_weights or DEFAULT_RTMDET_COCO
        init_sha = RTMDET_S_COCO_SHA256
        model: Any = CleanRTMDetS(nc=63, reg_max=args.reg_max)
        matched, total_t = model.load_rtmdet_coco(coco_path, expected_sha256=init_sha)
    else:
        coco_path = args.coco_weights or DEFAULT_COCO
        init_sha = YOLOX_S_COCO_SHA256
        model = CleanYOLOX(nc=63, reg_max=args.reg_max)
        matched, total_t = model.load_yolox_coco(coco_path, expected_sha256=init_sha)
    print(
        f"[clean-light:{arch}] Loaded {matched}/{total_t} tensors from Apache-2.0 {coco_path.name}; "
        f"params={sum(p.numel() for p in model.parameters()):,}",
        flush=True,
    )
    use_cuda = args.device.startswith("cuda")
    model = model.to(args.device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
    )

    def lr_factor(s: int) -> float:
        if s < args.warmup_steps:
            return (s + 1) / max(1, args.warmup_steps)
        progress = min(1.0, (s - args.warmup_steps) / max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    loss_fn = AnchorFreeDetectionLoss(model).to(args.device)

    start_step = 0
    if args.resume and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        ema.load_state_dict(state["ema"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_step = int(state["step"])
        print(f"[clean-light] Resumed from step {start_step}/{args.steps}", flush=True)
    elif not args.resume and (out_dir / "final.pt").exists():
        raise FileExistsError(f"{out_dir / 'final.pt'} already exists; pass --resume or use a new --output")

    _atomic_json(
        out_dir / "protocol.json",
        {
            "arch": arch,
            "nc": 63,
            "reg_max": args.reg_max,
            "init": str(coco_path),
            "init_sha256": init_sha,
            "init_license": "Apache-2.0",
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_steps": args.warmup_steps,
            "seed": args.seed,
            "precision": "bf16" if use_cuda else "fp32",
            "manifest_sha256": sha(args.manifest),
            "split": args.split,
            "tf32": False,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(args.device) if use_cuda else None,
        },
    )

    fetch = Prefetcher(stream, last_step=args.steps, workers=args.workers, ahead=20)
    t0 = time.monotonic()
    running_losses: list[float] = []
    running_comps: list[list[float]] = []

    model.train()
    try:
        with journal_path.open("a") as log:
            for step in range(start_step, args.steps):
                tick = time.monotonic()
                batch, _ = fetch.batch(step, args.device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                    preds = model(batch["img"])
                    components, _ = loss_fn(preds, batch)
                    loss = components.sum()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step + 1}: {components}")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
                lr = optimizer.param_groups[0]["lr"]
                optimizer.step()
                scheduler.step()

                with torch.no_grad():
                    decay = min(0.999, (step + 2) / (step + 11))
                    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1.0 - decay)
                    for dst_b, src_b in zip(ema.buffers(), model.buffers()):
                        dst_b.copy_(src_b)

                elapsed = time.monotonic() - tick
                loss_val = float(loss.detach())
                comp_vals = components.detach().float().cpu().tolist()
                running_losses.append(loss_val)
                running_comps.append(comp_vals)

                cur = step + 1
                rec = {
                    "step": cur,
                    "loss": round(loss_val, 5),
                    "components": [round(c, 5) for c in comp_vals],
                    "grad_norm": round(float(grad_norm), 4),
                    "lr": lr,
                    "seconds": round(elapsed, 4),
                    "targets": int(len(batch["cls"])),
                }
                log.write(json.dumps(rec) + "\n")
                if cur % 250 == 0 or cur == args.steps:
                    mean_l = sum(running_losses[-250:]) / len(running_losses[-250:])
                    mean_c = np.mean(running_comps[-250:], axis=0).round(4).tolist()
                    tot_s = time.monotonic() - t0
                    sps = (cur - start_step) / max(1e-6, tot_s)
                    eta_m = (args.steps - cur) / max(1e-6, sps) / 60.0
                    print(
                        f"step {cur:5d}/{args.steps} | loss={mean_l:.4f} [box/cls/dfl={mean_c}] "
                        f"| lr={lr:.2e} | {sps:.2f} step/s | elapsed={tot_s/60:.1f}m | eta={eta_m:.1f}m",
                        flush=True,
                    )
                    log.flush()
                if cur % args.save_every == 0 and cur < args.steps:
                    _atomic_save(
                        ckpt_path,
                        {
                            "step": cur,
                            "arch": arch,
                            "nc": 63,
                            "reg_max": args.reg_max,
                            "model": {k: v.cpu() for k, v in model.state_dict().items()},
                            "ema": {k: v.cpu() for k, v in ema.state_dict().items()},
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(),
                        },
                    )
    finally:
        fetch.close()

    final_path = out_dir / "final.pt"
    raw_path = out_dir / "final_raw.pt"
    payload = {
        "step": args.steps,
        "arch": arch,
        "nc": 63,
        "reg_max": args.reg_max,
        "init_sha256": init_sha,
        "model": {k: v.cpu() for k, v in model.state_dict().items()},
    }
    # The Stage 2 transfer loader prefers EMA when present. Keep the raw file separate.
    _atomic_save(raw_path, payload)
    _atomic_save(final_path, {**payload, "ema": {k: v.cpu() for k, v in ema.state_dict().items()}})
    summary = {
        "step": args.steps,
        "checkpoint": str(final_path),
        "checkpoint_sha256": sha(final_path),
        "raw_checkpoint": str(raw_path),
        "raw_checkpoint_sha256": sha(raw_path),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "last_250_mean_loss": round(sum(running_losses[-250:]) / max(1, len(running_losses[-250:])), 5),
    }
    _atomic_json(out_dir / "run-final.json", summary)
    _assert_zero_ultralytics()
    print(f"[clean-light] DONE: {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Public page manifest from scripts/prepare_public_annotations.py")
    cli.add_argument("--split", default="train")
    cli.add_argument("--arch", choices=("clean_rtmdet_s", "clean_yolox_s"), default="clean_rtmdet_s")
    cli.add_argument("--output", type=Path, default=DEFAULT_OUT)
    cli.add_argument("--coco-weights", type=Path, default=None)
    cli.add_argument("--steps", type=int, default=10000)
    cli.add_argument("--batch-size", type=int, default=4)
    cli.add_argument("--lr", type=float, default=1e-3)
    cli.add_argument("--weight-decay", type=float, default=5e-4)
    cli.add_argument("--warmup-steps", type=int, default=40)
    cli.add_argument("--reg-max", type=int, default=16)
    cli.add_argument("--seed", type=int, default=20261109)
    cli.add_argument("--workers", type=int, default=10)
    cli.add_argument("--save-every", type=int, default=1000)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--eval-split", help="Optionally evaluate EMA and raw weights on this manifest split")
    cli.add_argument("--eval-only", type=Path, default=None)
    args = cli.parse_args()

    checkpoint = args.eval_only or Path(train(args)["checkpoint"])
    if args.eval_only or args.eval_split:
        for use_ema in (True, False):
            res = evaluate_public_p16(
                checkpoint, manifest=args.manifest, use_ema=use_ema,
                device=args.device, split=args.eval_split or "val",
            )
            print(json.dumps(res), flush=True)
            if res["weights"] == "model":
                break


if __name__ == "__main__":
    main()

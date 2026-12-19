"""Clean-room Step 1B: Train `printed` (`CleanHybridReader`) with zero Ultralytics imports.

Mirrors `hybrid_train.py` faithfully (same audited 182-page public roster,
`HybridCrops`, `focal_heatmap_loss + 2 * bits_loss`, differential AdamW LR,
cosine decay, BF16, TF32 off, EMA) while replacing `HybridReader` with
Apache-2.0 `CleanHybridReader` (`cspdarknet_s` or `mobilenetv4_conv_medium`).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from debrailler_data.annotation import ROOT
from debrailler_train.clean_hybrid import SUPPORTED_BACKBONES, CleanHybridReader
from debrailler_train.hybrid_data import HybridCrops, Page, load_manifest_roster, sha
from debrailler_train.hybrid_synth import check_schedule, draw_kind
from debrailler_train.losses import bits_loss, focal_heatmap_loss


def _assert_zero_ultralytics() -> None:
    loaded = [m for m in sys.modules if m == "ultralytics" or m.startswith("ultralytics.")]
    if loaded:
        raise RuntimeError(f"Forbidden Ultralytics modules imported: {loaded}")


def _save(path: Path, state: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def average_checkpoints(paths: list[Path], output: Path, *, backbone: str) -> dict[str, Any]:
    """Uniformly average state dicts (matching `tail-blend` and `sparse-trained/average.pt`)."""
    _assert_zero_ultralytics()
    if len(paths) < 2:
        raise ValueError("Need at least two checkpoints to average")
    states = []
    for p in paths:
        raw = torch.load(p, map_location="cpu", weights_only=True)
        sd = raw.get("ema") or raw.get("state_dict") or raw.get("model") or raw
        states.append(sd)
    keys = list(states[0].keys())
    if any(list(sd.keys()) != keys for sd in states[1:]):
        raise ValueError("Checkpoint state dict keys differ")
    avg: dict[str, torch.Tensor] = {}
    for k in keys:
        t0 = states[0][k]
        if t0.is_floating_point():
            acc = sum(sd[k].double() for sd in states) / len(states)
            avg[k] = acc.to(t0.dtype)
        else:
            avg[k] = t0.clone()
    _save(output, avg)
    receipt = {
        "backbone": backbone,
        "inputs": {str(p): sha(p) for p in paths},
        "output": str(output),
        "sha256": sha(output),
    }
    _atomic_json(output.with_suffix(".json"), receipt)
    return receipt


def train(args: argparse.Namespace) -> dict[str, Any]:
    _assert_zero_ultralytics()
    torch.set_num_threads(1)
    cv2.setNumThreads(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if args.batch < 4 or args.crop < 64 or args.crop % 32 or min(args.epochs, args.batch) < 1:
        raise ValueError("Invalid training shape or budget")

    rates = (args.lr, args.lr) if args.lr else (1e-4, 3e-4)
    revised = args.recipe != "original"
    rows, audit = load_manifest_roster(args.manifest, split=args.split)
    pages = [Page.load(r) for r in rows]

    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    data = HybridCrops(
        pages,
        args.epochs,
        args.batch,
        args.seed,
        args.crop,
        revised=revised,
        texture=args.recipe == "photographic",
        sparse=args.recipe == "sparse",
        p_synth=0.0,
        cooldown=0,
        return_index=True,
    )
    preflight = check_schedule(data, args.batch, args.epochs, 0, 0.0)
    preflight.update(
        steps_per_epoch=data.steps,
        pages=dict(Counter(draw_kind(pg) for pg in pages)),
    )

    model = CleanHybridReader(
        backbone=args.backbone,
        init=None if args.warm_start else args.init,
        seed=args.seed,
    )
    if args.warm_start is not None:
        raw = torch.load(args.warm_start, map_location="cpu", weights_only=True)
        sd = raw.get("ema") or raw.get("state_dict") or raw.get("model") or raw
        model.load_state_dict(sd, strict=True)
        print(f"[clean-hybrid] Warm-started {args.backbone} from {args.warm_start}", flush=True)
    elif args.init is not None:
        print(f"[clean-hybrid] Initialized {args.backbone} from {args.init}", flush=True)

    model = model.cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    old_params = [v for n, v in model.named_parameters() if not n.startswith("head.")]
    opt = torch.optim.AdamW(
        [{"params": old_params}, {"params": model.head.parameters()}],
        lr=rates[1],
        weight_decay=0.001,
        fused=True,
    )

    protocol = {
        "backbone": args.backbone,
        "recipe": args.recipe,
        "epochs": args.epochs,
        "batch": args.batch,
        "crop": args.crop,
        "seed": args.seed,
        "learning_rates": list(rates),
        "steps_per_epoch": data.steps,
        "init_path": str(args.warm_start or args.init or ""),
        "init_sha256": sha(args.warm_start) if args.warm_start else (sha(args.init) if args.init else None),
        "manifest": str(args.manifest),
        "manifest_sha256": sha(args.manifest),
        "dsbi_audit": dict(audit),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "precision": "bf16",
        "params": sum(v.numel() for v in model.parameters()),
    }
    _atomic_json(out_dir / "protocol.json", protocol)

    start_epoch = 0
    if args.resume and (out_dir / "resume.pt").exists():
        st = torch.load(out_dir / "resume.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["optimizer"])
        start_epoch = int(st["epoch"])
        print(f"[clean-hybrid] Resumed at epoch {start_epoch}/{args.epochs}", flush=True)

    dataset = Subset(data, range(start_epoch * data.steps * args.batch, len(data)))
    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        num_workers=args.workers,
        pin_memory=True,
        multiprocessing_context="fork" if args.workers else None,
    )
    batches = iter(loader)
    print(
        f"[clean-hybrid] {args.backbone} | recipe={args.recipe} | {len(pages)} pages | "
        f"{args.epochs} ep x {data.steps} steps (crop={args.crop}, batch={args.batch}) | "
        f"{sum(v.numel() for v in model.parameters()):,} params",
        flush=True,
    )

    tick = time.monotonic()
    total_steps = args.epochs * data.steps
    model.train()
    for epoch in range(start_epoch, args.epochs):
        losses = []
        for offset in range(data.steps):
            step = epoch * data.steps + offset + 1
            mult = min(1.0, step / 64.0) * (0.08 + 0.92 * (1.0 + math.cos(math.pi * step / total_steps)) / 2.0)
            for group, lr in zip(opt.param_groups, rates, strict=True):
                group["lr"] = lr * mult
            *samples, _indices = next(batches)
            rgb, heat, mask, bits, bm = [v.cuda(non_blocking=True) for v in samples]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(rgb.contiguous(memory_format=torch.channels_last).float() / 255.0)
            heats = focal_heatmap_loss(logits[:, :3], heat, mask)
            bit = bits_loss(logits[:, 3:], bits, bm)
            loss = heats.sum() + 2.0 * bit
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1} step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                decay = min(0.995, (step + 1) / (step + 10))
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1.0 - decay)
                for dest, src in zip(ema.buffers(), model.buffers()):
                    dest.copy_(src)
            losses.append(torch.cat([heats.detach(), bit.detach().view(1)]))

        means = torch.stack(losses).mean(0).cpu().tolist()
        if (epoch + 1) % 8 == 0 or epoch + 1 == args.epochs:
            print(
                f"epoch {epoch + 1:3d}/{args.epochs} step {step:4d} "
                f"recto/verso/center/bits {np.round(means, 4).tolist()} "
                f"elapsed {time.monotonic() - tick:.0f}s",
                flush=True,
            )
            _save(out_dir / f"ema-{epoch + 1:03d}.pt", {k: v.cpu() for k, v in ema.state_dict().items()})
            _save(
                out_dir / "resume.pt",
                {
                    "backbone": args.backbone,
                    "model": {k: v.cpu() for k, v in model.state_dict().items()},
                    "ema": {k: v.cpu() for k, v in ema.state_dict().items()},
                    "optimizer": opt.state_dict(),
                    "epoch": epoch + 1,
                },
            )

    final_ckpt = out_dir / f"ema-{args.epochs:03d}.pt"
    _assert_zero_ultralytics()
    return {
        "backbone": args.backbone,
        "recipe": args.recipe,
        "final": str(final_ckpt),
        "sha256": sha(final_ckpt),
        "elapsed_seconds": round(time.monotonic() - tick, 1),
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--manifest", type=Path, default=ROOT / "data/public-pages/manifest.json", help="JSON manifest produced by scripts/prepare_public_annotations.py")
    cli.add_argument("--split", default="train")
    cli.add_argument("--backbone", choices=SUPPORTED_BACKBONES, default="mobilenetv4_conv_medium")
    cli.add_argument("--recipe", choices=("original", "revised", "photographic", "sparse"), default="revised")
    cli.add_argument("--init", type=Path, default=None, help="Backbone init checkpoint (light-v1, yolox_s, or safetensors)")
    cli.add_argument("--warm-start", type=Path, default=None, help="Previous CleanHybridReader checkpoint")
    cli.add_argument("--epochs", type=int, default=96)
    cli.add_argument("--batch", type=int, default=12)
    cli.add_argument("--crop", type=int, default=320)
    cli.add_argument("--lr", type=float, default=None)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--seed", type=int, default=20261121)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--average", nargs="+", type=Path, default=None, help="Average these checkpoints into --output")
    args = cli.parse_args()

    if args.average is not None:
        receipt = average_checkpoints(args.average, args.output, backbone=args.backbone)
        print(json.dumps(receipt, indent=2), flush=True)
        return

    res = train(args)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()

# Training v4-Clean

Use one shell at the repository root. Full runs used CUDA and BF16. For a CPU check, the last command below runs small synthetic batches through all four trainers and both calibration scripts. It needs the two initialization files and no training photos.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-train.txt
python -m pip install -e .
python scripts/download_init_weights.py
python -m pytest -q tests/test_training_cli.py
```

The downloader checks SHA-256. For an existing cache, set `DEBRAILLER_INIT_DIR` before testing. The integration test skips if either file is missing.

## Public pages

Use [Angelina](https://github.com/IlyaOvodov/AngelinaDataset/tree/e13038d483bb58e17046d640e078dc4768276e9b) and [DSBI](https://github.com/yeluo1994/DSBI/tree/6937eb8973efe5ff337e5c018485cb626303f5c2). Keep both checkouts in place. The manifest records absolute paths and hashes. The detector also reads DSBI’s original recto grids.

```sh
python scripts/prepare_public_annotations.py --v4-roster \
  --angelina-dir /path/to/AngelinaDataset --dsbi-dir /path/to/DSBI --out data/public-pages
pages=data/public-pages/manifest.json
init=data/clean-init
```

`--v4-roster` selects images in the recorded order by [SHA-256](../scripts/v4_public_roster.json). Base and light use 170 Angelina pages and 6 DSBI scans. The revised tail and sparse runs use the same 170 plus 12 DSBI scans after review of related sheets.

Omit the flag for the source lists alone and drop both `--split train_revised` arguments below. Either way, `val` and `test` are converter splits, with every fifth training scan per DSBI book reserved for validation. The historical evaluation groups and review evidence are separate. Check for related pages before comparing scores.

## Document reader and cell pretraining

The 170 Angelina pages include 122 book pages, 16 handwritten pages and 32 negatives. The printed runs used seed 20261121, batch 8 and 32 steps per epoch on those rosters. Average the base and tail equally before sparse training. The final printed reader is the sparse EMA at epoch 128.

```sh
train_printed() {
  python -m debrailler_train.clean_hybrid_train --backbone mobilenetv4_conv_medium --batch 8 --seed 20261121 "$@"
}
train_printed --manifest "$pages" --recipe original --epochs 224 --crop 512 --lr 3e-4 \
  --init "$init/mobilenetv4_conv_medium.e500_r224_in1k.safetensors" --output runs/base
train_printed --manifest "$pages" --split train_revised --recipe revised --epochs 112 --crop 448 \
  --warm-start runs/base/ema-224.pt --output runs/tail
train_printed --average runs/base/ema-224.pt runs/tail/ema-112.pt --output runs/tail-blend.pt
train_printed --manifest "$pages" --split train_revised --recipe sparse --epochs 128 --crop 448 \
  --warm-start runs/tail-blend.pt --output runs/sparse
printed=runs/sparse/ema-128.pt

python -m debrailler_train.clean_light_train --manifest "$pages" --arch clean_rtmdet_s \
  --coco-weights "$init/rtmdet_s_8xb32-300e_coco.pth" --steps 10000 --batch-size 4 \
  --lr 1e-3 --warmup-steps 40 --weight-decay 5e-4 --seed 20261109 --output runs/light
```

The tail and sparse defaults use learning rates of 1e-4 for the body and 3e-4 for the head. Light pretrains a 63-pattern detector. Stage 2 takes its raw weights from `final_raw.pt`. The separate `final.pt` holds both raw and EMA weights. Use `--eval-split val` for optional pitch-normalized evaluation.

## Signs inputs

These commands need a separate `manifest_v2.json`, labeled images, negative crops and book annotations. These are absent from this checkout. The public page converter cannot build this corpus. See the [source credits](../THIRD_PARTY_NOTICES.md) and [synthetic example](../tests/test_training_cli.py) for the data sources and JSON structure. Paths inside the Signs manifest are absolute or relative to the repository root, configurable with `DEBRAILLER_DATA_ROOT`.

The local manifest at the recorded path has SHA-256 `fa5a8b32936270e8407c93c52630d2d3883013ed0f6b7dbc9ab6ffeac7b30883`.

| Input | Recorded roster |
| --- | --- |
| Stage 1 | `clean_train_v2_s1` has 223 scenes, including 108 wild, 94 Wikimedia and 21 Wikimedia with regions only. Copy-paste also uses `clean_train_closeup`. |
| Stage 2 | Sample positives separately from wild (108), Wikimedia (94), close-ups (664) and book replay. Of 150 book entries, 139 yielded single-sided lines. |
| Negatives | 185 training headers, 21 Wikimedia frames and 38 public pages. Validation uses 18 Roboflow headers, 15 Wikimedia headers, 4 frames and 6 pages. |
| Validation | `clean_val_v2_wild` has 35 scenes. Calibration drops one notebook from `clean_val_wild`, leaving 18 signs plus 16 from `clean_val_wikimedia`. The 117 `clean_val_closeup` images yield 215 strips. |

## Train and calibrate Signs

Train the region detector twice, then calibrate it before training the readers. The first run’s checkpoint records epoch 90, splits and seed. The learning rate, grid and metal settings come from the training notes. Its full run log is missing. The cooldown log records a negative probability of 0.22, used below for both passes.

```sh
signs=data/natural-scene-clean/manifest_v2.json
train_regions() {
  python -m debrailler_train.natural_region_train --manifest "$signs" --arch clean_rtmdet_s \
    --split clean_train_v2_s1 --val-split clean_val_v2_wild --imgsz 960 --batch-size 12 \
    --copy-paste-closeup-split clean_train_closeup --copy-paste-prob 0.38 --elevator-grid-prob 0.12 \
    --neg-prob 0.22 --hard-neg-doc-boost 3 --metal-aug "$@"
}
train_regions --epochs 90 --lr 5e-4 --seed 20261206 \
  --coco-weights "$init/rtmdet_s_8xb32-300e_coco.pth" --out runs/regions
train_regions --epochs 45 --lr 1.5e-4 --seed 20261207 \
  --init-checkpoint runs/regions/best.pt --out runs/cool
python scripts/clean_stage1_calibrate.py runs/cool/best.pt --manifest "$signs" --out runs/s1.json
```

Both readers trained for 130 epochs, and both selected epoch 105. The summaries omit the exact Stage 1 settings for checkpoint selection and the negative sampling probability. These commands use the freshly calibrated detector and the trainer’s 0.18 default, consistent with the recorded 17.8–18.1% negative draws. Add `--preflight-only` to a trainer command to check its inputs before training.

```sh
train_sign_reader() {
  python -m debrailler_train.natural_stage2_train --manifest "$signs" --stage1-cfg runs/s1.json \
    --split clean_train_wild --val-split clean_val_v2_wild --wikimedia-split clean_train_wikimedia \
    --closeup-split clean_train_closeup --closeup-val-split clean_val_closeup --book-replay \
    --wild-weight 0.25 --wikimedia-weight 0.35 --closeup-weight 0.15 --book-weight 0.25 \
    --epochs 130 --samples-per-epoch 1000 --batch-size 24 --neg-prob 0.18 --seed 20261206 --strong-geom "$@"
}
train_sign_reader --arm factorized --init-weights runs/light/final_raw.pt --lr 5e-4 --v3-aug --out runs/factorized
train_sign_reader --arm hybrid --init-weights "$printed" --lr 3e-4 --out runs/hybrid
python scripts/clean_stage2_calibrate.py --manifest "$signs" --s1-cfg runs/s1.json \
  --factorized runs/factorized/best.pt --hybrid runs/hybrid/best.pt --out runs/s2.json
```

Inspect the validation metrics and gates in both JSON files. The saved run used 0.35 at 960 px and 0.50 on the 1280 px fallback. Stage 2 used 0.25 for both candidates, 0.65 factorized weight, 0.40 for matches and 0.45 for factorized-only cells. New sweeps can select different thresholds.

## Export

The original v4 exporter at `87110866eeae17c1b695a5e7afde35c691af2e12` retained local source paths in Document ONNX diagnostics. The current exporter removes only path-bearing `pkg.torch.onnx.stack_trace` entries from nodes before saving. This changes the ONNX file hash while preserving the graph, weights, checkpoint digest and license metadata. The Core ML export path is unchanged.

The printed reader supports ONNX. For Core ML, install `requirements-export-macos.txt`. Add `--verify-macos` on Apple Silicon to compare reader probabilities and detector confidence against PyTorch.

```sh
export_reader() {
  python -m debrailler_train.clean_export "$@"
}
export_reader printed_onnx exports/HybridBraille.onnx --backbone mobilenetv4_conv_medium --checkpoint "$printed"
export_reader printed exports/HybridBraille.mlpackage --backbone mobilenetv4_conv_medium --checkpoint "$printed"
export_reader stage1 exports/NaturalStage1.mlpackage --backbone clean_rtmdet_s --checkpoint runs/cool/best.pt
export_reader factorized exports/NaturalStage2Factorized.mlpackage --backbone clean_rtmdet_s --checkpoint runs/factorized/best.pt
export_reader hybrid exports/NaturalStage2Hybrid.mlpackage --backbone mobilenetv4_conv_medium --checkpoint runs/hybrid/best.pt
python scripts/clean_ane_smoke_bench.py --smoke-dir exports
```

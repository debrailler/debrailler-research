# Reproducing Clean-Room Training & Export

This guide walks through training all four Debrailler `v4-Clean` production models from verified Apache-2.0 initializations and exporting them to Core ML FP16 (`.mlpackage`) and CPU ONNX (`.onnx`).

Total training time on a single 16 GiB GPU (e.g. RTX 5080, BF16): **~2–3 hours** for all four models.

## 1. Environment & Pretrained Weights

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-train.txt
pip install -e .

# Download & SHA-256 verify Apache-2.0 RTMDet-s COCO + MobileNetV4-Conv-Medium
python scripts/download_init_weights.py
```

Verify the clean stack and zero-Ultralytics guard before training:

```sh
pytest -q tests/test_clean_models.py
```

## 2. Prepare Public Document Datasets

Clone [AngelinaDataset](https://github.com/IlyaOvodov/AngelinaDataset) (CC-BY-4.0) and [DSBI](https://github.com/yeluo1994/DSBI), then generate normalized annotations and a split manifest:

```sh
python scripts/prepare_public_annotations.py \
  --angelina-dir /path/to/AngelinaDataset \
  --dsbi-dir /path/to/DSBI \
  --out data/public-pages
```

For natural-scene Signs training, assemble a clean-license manifest (`data/natural-scene-clean/manifest_v2.json`) from [`debrailler-dataset`](https://github.com/debrailler/debrailler-dataset) and audited CC-BY-4.0 Roboflow sign datasets.

## 3. Train All Four Models

### Step A — Document Reader (`printed`, `CleanHybridReader(MobileNetV4-Conv-Medium)`)

```sh
# Base dense stride-4 training (96 epochs)
python -m debrailler_train.clean_hybrid_train \
  --manifest data/public-pages/manifest.json \
  --backbone mobilenetv4_conv_medium \
  --init data/clean-init/mobilenetv4_conv_medium.e500_r224_in1k.safetensors \
  --recipe revised --epochs 96 --batch 12 --crop 320 \
  --output runs/printed-base

# Sparse-site fine-tune (128 epochs, 448px crops)
python -m debrailler_train.clean_hybrid_train \
  --manifest data/public-pages/manifest.json \
  --backbone mobilenetv4_conv_medium \
  --warm-start runs/printed-base/ema-096.pt \
  --recipe sparse --epochs 128 --batch 8 --crop 448 \
  --output runs/printed-sparse
```

Promoted checkpoint: `runs/printed-sparse/ema-128.pt`.

### Step B — Braille Cell Pretrain (`light-v2-rtmdet`, `CleanRTMDetS`, `nc=63`)

Pretrains `CleanRTMDetS` on 63-class Braille cells so Stage-2 `factorized` inherits sharp tactile dot features:

```sh
python -m debrailler_train.clean_light_train \
  --manifest data/public-pages/manifest.json \
  --arch clean_rtmdet_s \
  --coco-weights data/clean-init/rtmdet_s_8xb32-300e_coco.pth \
  --total-steps 10000 --batch-size 4 \
  --output runs/light-v2-rtmdet
```

Use `runs/light-v2-rtmdet/final_raw.pt` (raw model weights without `bs=4` EMA BN lag) to initialize Stage-2 `factorized`.

### Step C — Signs Stage 1 Region Detector (`stage1`, `CleanRTMDetS`, `nc=1`)

```sh
# Main 960x960 training
python -m debrailler_train.natural_region_train \
  --manifest data/natural-scene-clean/manifest_v2.json \
  --split clean_train_wild --val-split clean_val_wild \
  --clean --arch clean_rtmdet_s \
  --coco-weights data/clean-init/rtmdet_s_8xb32-300e_coco.pth \
  --imgsz 960 --epochs 90 --batch-size 12 --lr 5e-4 \
  --neg-prob 0.22 --copy-paste-prob 0.38 --elevator-grid-prob 0.12 \
  --hard-neg-doc-boost 3.0 --metal-aug \
  --out runs/stage1-rtmdet

# 45-epoch cosine cooldown
python -m debrailler_train.natural_region_train \
  --manifest data/natural-scene-clean/manifest_v2.json \
  --split clean_train_wild --val-split clean_val_wild \
  --clean --arch clean_rtmdet_s \
  --init-checkpoint runs/stage1-rtmdet/best.pt \
  --imgsz 960 --epochs 45 --batch-size 12 --lr 1.5e-4 \
  --neg-prob 0.22 --copy-paste-prob 0.38 --elevator-grid-prob 0.12 \
  --hard-neg-doc-boost 3.0 --metal-aug \
  --out runs/stage1-rtmdet-cool
```

### Step D — Signs Stage 2 Ensemble (`factorized` + `hybrid`)

```sh
# 1. Factorized cell detector (CleanRTMDetS nc=7, 640x256)
python -m debrailler_train.natural_stage2_train \
  --variant factorized --clean --arch clean_rtmdet_s \
  --manifest data/natural-scene-clean/manifest_v2.json \
  --split clean_train --val-split clean_val \
  --init-weights runs/light-v2-rtmdet/final_raw.pt \
  --epochs 130 --samples-per-epoch 1000 --batch-size 24 --lr 5e-4 \
  --strong-geom --v3-aug \
  --out runs/stage2-factorized

# 2. Hybrid dense verifier (CleanHybridReader MNV4-Conv-M, 512x160)
python -m debrailler_train.natural_stage2_train \
  --variant hybrid --clean --backbone mobilenetv4_conv_medium \
  --manifest data/natural-scene-clean/manifest_v2.json \
  --split clean_train --val-split clean_val \
  --init-weights runs/printed-sparse/ema-128.pt \
  --epochs 130 --samples-per-epoch 1000 --batch-size 24 \
  --strong-geom \
  --out runs/stage2-hybrid
```

## 4. Calibrate Thresholds (Zero-Peeking)

Sweep operating points strictly on `clean_val` (never on locked test sets):

```sh
python scripts/clean_stage1_calibrate.py \
  --checkpoint runs/stage1-rtmdet-cool/best.pt \
  --manifest data/natural-scene-clean/manifest_v2.json \
  --out runs/calibration/s1_selected.json

python scripts/clean_stage2_calibrate.py \
  --stage1 runs/stage1-rtmdet-cool/best.pt \
  --s1-config runs/calibration/s1_selected.json \
  --factorized runs/stage2-factorized/best.pt \
  --hybrid runs/stage2-hybrid/best.pt \
  --manifest data/natural-scene-clean/manifest_v2.json \
  --out runs/calibration/s2_accurate.json
```

## 5. Export to Core ML FP16 & CPU ONNX

Install `requirements-export-macos.txt` (adds `coremltools>=9.0`). Add `--verify-macos` on Apple Silicon macOS to check eager vs FP16 ANE numerical parity (`rtol=0.03, atol=0.025`):

```sh
python -m debrailler_train.clean_export printed exports/HybridBraille.mlpackage \
  --backbone mobilenetv4_conv_medium --checkpoint runs/printed-sparse/ema-128.pt --overwrite

python -m debrailler_train.clean_export printed_onnx exports/HybridBraille.onnx \
  --backbone mobilenetv4_conv_medium --checkpoint runs/printed-sparse/ema-128.pt --overwrite

python -m debrailler_train.clean_export stage1 exports/NaturalStage1.mlpackage \
  --backbone clean_rtmdet_s --checkpoint runs/stage1-rtmdet-cool/best.pt --overwrite

python -m debrailler_train.clean_export factorized exports/NaturalStage2Factorized.mlpackage \
  --backbone clean_rtmdet_s --checkpoint runs/stage2-factorized/best.pt --overwrite

python -m debrailler_train.clean_export hybrid exports/NaturalStage2Hybrid.mlpackage \
  --backbone mobilenetv4_conv_medium --checkpoint runs/stage2-hybrid/best.pt --overwrite
```

Benchmark FP16 Apple Neural Engine latency on macOS:

```sh
python scripts/clean_ane_smoke_bench.py --models-dir exports/
```

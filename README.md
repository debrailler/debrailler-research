# Debrailler Research

Clean-room PyTorch training, calibration, whole-page evaluation, and Core ML / ONNX export pipeline for Debrailler's four Braille vision models — **zero Ultralytics**, **MIT code**, **Apache-2.0 models**.

## Model Lineup (`v4-Clean`)

All four models are built from two pure-CNN Apache-2.0 upstream families (`OpenMMLab RTMDet-s` and `timm MobileNetV4-Conv-Medium`), designed for fast FP16 execution on Apple Neural Engine (iOS 17+) and CPU ONNX:

| Role | Model | Upstream Init | Export Contract | FP16 Size |
| --- | --- | --- | --- | ---: |
| `printed` | `CleanHybridReader(MNV4-Conv-M)` | `timm` ImageNet (Apache-2.0) | `1024×1024` -> `[1,9,256,256]` (+ CPU ONNX) | `15.06 MiB` |
| `stage1` | `CleanRTMDetS (nc=1)` | OpenMMLab RTMDet-s COCO (Apache-2.0) | `960²` / `1280²` -> `[1,5,N]` | `19.35 MiB` |
| `factorized` | `CleanRTMDetS (nc=7)` | RTMDet-s -> Braille pretrain (Apache-2.0) | `256×640` -> `[1,11,3360]` | `19.34 MiB` |
| `hybrid` | `CleanHybridReader(MNV4-Conv-M)` | Warm-start from `printed` (Apache-2.0) | `160×512` -> `[1,9,40,128]` | `15.06 MiB` |

## Quick Start

### 1. Whole-Page Scorer (Zero Dependencies, Python 3.10+)

```sh
python3 -B -m unittest discover -s tests -p 'test_document.py'
python3 -B -m examples.demo create demo
python3 -B -m debrailler_eval.document prepare demo/manifest.json demo/synthetic.zip demo/bundle demo/inputs.json
python3 -B -m examples.demo predict demo/inputs.json demo/predictions.json
python3 -B -m debrailler_eval.document score demo/manifest.json demo/bundle/metadata.jsonl demo/inputs.json demo/predictions.json demo/report.json
```

### 2. Clean Training & Export Environment

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-train.txt
pip install -e .

# Verify all model contracts, gradient smoke tests, and the zero-Ultralytics guard
pytest -q tests/test_clean_models.py

# Download and SHA-256 verify both Apache-2.0 init checkpoints into data/clean-init/
python scripts/download_init_weights.py
```

For macOS Core ML FP16 export and ANE parity checks, install `requirements-export-macos.txt`.

## Documentation

- **[docs/TRAINING.md](docs/TRAINING.md)** — End-to-end training, calibration, and Core ML / ONNX export commands for all 4 models.
- **[docs/RESEARCH.md](docs/RESEARCH.md)** — Architecture rationale and `v4-Clean` benchmark results.
- **[docs/EVALUATION.md](docs/EVALUATION.md)** — Whole-page Document evaluation protocol (`debrailler-document-replay-v1`).

## License

Code and documentation are licensed under the **[MIT License](LICENSE)**. Trained clean-room weights are **Apache-2.0**. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

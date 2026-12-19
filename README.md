# Debrailler Research

Debrailler reads six-dot Braille from photographs. **Document** reads a page with one dense model. **Signs** finds Braille regions, then combines two readers on each crop.

This repository contains the PyTorch models, trainers, Signs calibration, export tools and a whole-page scorer. The native page reader, Signs manifest, photos and trained weights live separately.

| v4-Clean model | Job | Backbone | RGB input (H × W) | Export output |
| --- | --- | --- | --- | --- |
| `printed` | Page heatmaps and dots | MobileNetV4 Conv Medium | 1024 × 1024 | `[1,9,256,256]` |
| `stage1` | Sign regions | RTMDet-s | 960² or 1280² | `[1,5,N]` |
| `factorized` | Cell boxes and six dots | RTMDet-s | 256 × 640 | `[1,11,3360]` |
| `hybrid` | Second opinion on each crop | MobileNetV4 Conv Medium | 160 × 512 | `[1,9,40,128]` |

## Try the scorer

Use Python 3.10+ from the repository root with a fresh `demo` directory name. This example uses canned predictions, including a failed read and a false positive. It needs no model or external packages.

```sh
python3 -B -m examples.demo create demo
python3 -B -m debrailler_eval.document prepare demo/manifest.json demo/synthetic.zip demo/bundle demo/inputs.json
python3 -B -m examples.demo predict demo/inputs.json demo/predictions.json
python3 -B -m debrailler_eval.document score demo/manifest.json demo/bundle/metadata.jsonl demo/inputs.json demo/predictions.json demo/report.json
```

Open `demo/report.json` for the five results. The [evaluation guide](docs/EVALUATION.md) explains how to score a native reader.

## Train or evaluate

- [Training and export](docs/TRAINING.md) covers setup, a CPU smoke test, the recorded training recipe, Signs calibration, Core ML and printed ONNX export.
- [Research results](docs/RESEARCH.md) compares the models with the previous readers and explains which scores need private inputs.

The code and documentation use the [MIT license](LICENSE). The v4-Clean weights use Apache-2.0. See [third-party notices and data credits](THIRD_PARTY_NOTICES.md) for the upstream projects.

# Debrailler Research

Debrailler reads six-dot Braille from photographs. **Document** reads a page with one dense model. **Signs** finds Braille regions, then combines two readers on each crop.

This repository contains the PyTorch models, trainers, Signs calibration, export tools and a whole-page scorer. The native page reader, Signs manifest, photos and trained weights live separately.

## Reader replays

Both readers in each comparison saw identical images. The Document and Signs tables score six-dot Braille before translation, including normalized spaces and line breaks. **Pooled character error rate (CER)** is the number of edits divided by the number of reference characters. Lower is better. **Exact** counts images with no errors. **No read** counts blank outputs, which cost one deletion per reference character.

### Documents · seen by brailletools

We ran both readers on all 50 AngelinaDataset test photos without perspective correction. References include word gaps and line breaks derived from cell boxes. Core includes the numeric-prefix orientation bigram fix (`orientationRetried` triggered on 2 of 50 photos). The [brailletools split manifest](https://github.com/brailletools/braille-training/blob/d648a4baefc568f3ddeafee81c0b393856287e12/eval/splits.json) marks all 50 photos as seen. This replay cannot establish generalization.

| Reader | Pooled CER ↓ | Edits / chars | Exact | No read |
| --- | ---: | ---: | ---: | ---: |
| Debrailler v4-Clean | 3.53% | 542 / 15,341 | 5 / 50 | 0 / 50 |
| brailletools | 7.99% | 1,226 / 15,341 | 5 / 50 | 0 / 50 |

### Signs · six-dot Braille

On all 112 NSCR test scenes, v4-Clean made 14 fewer edits than our private v3.5 reader (`13.01%` vs. `14.27%` CER; the separate DotNeuralNet YOLOv8m replay scored `39.21%` CER, `434 / 1,107` edits, `18 / 112` exact). Both readers located the Braille themselves. This set has been evaluated before. An [independent English test](docs/COMPARISON.md#independent-english-test) is still pending.

| Reader | Pooled CER ↓ | Edits / chars | Exact | No read |
| --- | ---: | ---: | ---: | ---: |
| Debrailler v4-Clean | **13.01%** | 144 / 1,107 | 64 / 112 | 3 / 112 |
| Debrailler v3.5 (private) | 14.27% | 158 / 1,107 | 61 / 112 | 2 / 112 |

### Signs · NSCR English (shared Stage-1 crops)

On all 36 clean uncontracted English and numeric full scenes in `nscr_test` (36 distinct groups), Debrailler’s 8.9M Stage-1 detector located the Braille regions and supplied identical padded crops to both Debrailler Stage 2 (`25.62M` total) and BrailleQwen-2B (`2.22B` total). All 40 Stage-1 crops were visually audited for zero printed-text leakage; 2 scenes included a Stage-1 false-positive box, one of which Debrailler Stage 2 rejected.

| Reader | Pooled text CER ↓ | Edits / chars | Exact | No read |
| --- | ---: | ---: | ---: | ---: |
| Debrailler v4-Clean | 5.19% | 14 / 270 | 30 / 36 | 0 / 36 |
| Stage 1 + BrailleQwen-2B | **4.07%** | 11 / 270 | 30 / 36 | 0 / 36 |

### Packaging

Packaging uses the Signs reader. Of four verified packaging photos, three were training inputs and one was used for validation. Packaging remains unscored.

## Supplement · BrailleBench Grade 1

We scored **English text** on all 215 Grade 1 strips. Both readers received the same whole images. Debrailler Signs found its own regions, fell back to a whole-frame Stage-2 pass (requiring at least 2 decoded cells) when Stage 1 returned zero regions, and translated the cells with Liblouis set to Grade 1. BrailleQwen read each strip directly without a grade hint.

| Reader | Pooled text CER ↓ | Edits / chars | Exact | No read |
| --- | ---: | ---: | ---: | ---: |
| Debrailler v4-Clean | 12.26% | 318 / 2,593 | 137 / 215 | 1 / 215 |
| BrailleQwen-2B | 2.28% | 59 / 2,593 | 189 / 215 | 0 / 215 |

[BrailleQwen’s authors](https://huggingface.co/ai4bharat/BrailleQwen-2B#braillebench-development-set) used BrailleBench as a development set when designing synthetic training data. They used no benchmark images or labels for fine-tuning. Debrailler has also evaluated these strips before. This replay cannot establish performance on unseen images.

---

We ran these replays locally on Linux, using a CPU for documents and an RTX 5080 for the other runs. No exclusions within the declared slices, failed calls or external retries. [Protocol and reproduction](docs/COMPARISON.md) · [Aggregate JSON](docs/benchmarks.json)

## Models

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

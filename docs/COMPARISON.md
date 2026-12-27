# Paired reader comparisons

For the two single-page ChatGPT examples on the website, see [How we ran the ChatGPT comparison](CHATGPT_COMPARISON.md).

These are descriptive local replays on positive images. None is an independent generalization test. A reader gets a copy of the same EXIF-oriented RGB pixels for each ID. Its output is scored once against the same normalized reference. No per-image choices, exclusions, external inference or selection by score. The [runner](../scripts/compare_readers.py) checks the ordered IDs, groups, source bytes and normalized references before inference. Assets stay outside Git.

**Scoring.** Use [Research edit distance](../debrailler_eval/metrics.py) on each image. Pooled CER = 100 × total edits / total reference characters. Exact counts images with zero edits. A no-read is empty after normalization, including a failed call. It costs the full reference length in deletions. Failed calls are also counted separately. Missing data, changed inputs or broken setup invalidate a run. No application-level retry. Do not compare CER across tasks or grades.

## Document · seen by brailletools

Use all 50 photos from Ilya G. Ovodov’s [AngelinaDataset v1.1 uploaded test list](https://github.com/IlyaOvodov/AngelinaDataset/tree/e13038d483bb58e17046d640e078dc4768276e9b/uploaded) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The [Research loader](../debrailler_data/angelina.py) derives front-side lines and spaces from annotated cell boxes. Layout errors in those derived references count. Normalize six-dot Braille with the [page rules](EVALUATION.md), preserving line breaks. There are 15,341 reference characters, counting normalized gaps and line breaks. None of the 50 images matches a hash in the v4 Angelina training roster. This set has been evaluated before. [brailletools’ split manifest](https://github.com/brailletools/braille-training/blob/d648a4baefc568f3ddeafee81c0b393856287e12/eval/splits.json) marks the uploads as seen. Treat the results as descriptive.

Feed each whole photo as supplied, without corner detection, perspective correction or manual rotation. This tests the readers on raw photos, outside Core’s recommended rectified input. Use Core’s `db_read_printed_oriented` with the release ONNX model, OpenCV DNN on CPU, automatic orientation, unknown side and `full_sheet=false`. Use brailletools’ JavaScript `readPage` with its defaults (0°, front, top light), line layout and Unicode output. The JS reader used the supplied orientation throughout. Neither reader translated the Braille.

The [orientation fix](#versions-and-rerun) compares the numeric prefix `⠼` followed by a digit with the same pair rotated 180°. This helps Core keep math pages upright when their dot patterns differ from ordinary prose. It reduced errors on photo #13 (`16123469868604291475964485342376.labeled.jpg`) from 215 to 5 edits. Across all 50 photos, total edits fell from 752 to 542 and internal orientation retries fell from 12 to 2.

## Signs · six-dot Braille

NSCR images served as evaluation inputs for v4-Clean. See the [separate history of draft annotation](../THIRD_PARTY_NOTICES.md#training-and-evaluation-data). Use all 112 full images in the [NSCR](https://doi.org/10.57760/sciencedb.j00188.00007) test split (109 groups, 232 labeled segments). The local research manifest fixes the order and references. Use `ground_truth_scene_transcript` to assemble the regions in reading order, then the same normalization as Document (1,107 reference characters). No oracle crops, grade, translation or second attempt on a miss. These are natural scenes, with no packaging-specific labels. Use only aggregate results from the local CC BY-NC-ND 4.0 fixtures.

Use the end-to-end FP32 Signs pipeline for v4-Clean and the original **private** Debrailler v3.5 Accurate reader, each with its own frozen settings. When Stage 1 finds no region, v4-Clean runs Stage 2 on the whole frame and requires at least two decoded cells. This fallback gave zero false positives across 158 negatives. The private reader uses its app’s factorized candidate threshold of 0.35. This differs from the older 0.30 recipe in [historical results](RESEARCH.md). No previous weights are distributed here. BrailleQwen only emits print text, so it cannot enter this six-dot comparison.

In a separate sandboxed replay on the same 112 scenes, [DotNeuralNet YOLOv8m](https://github.com/snoop2head/DotNeuralNet/tree/c0b7795270cfe5442fa980c73ee0f8ada07c911e) (25.91M parameters) scored 39.21% pooled CER (434 edits over 1,107 characters, 18 exact scenes and five blanks including one upstream failure). At least five test groups also appear in [published NSBD figures](https://pmc.ncbi.nlm.nih.gov/articles/PMC9377889/). Whether they entered that model’s training set is unknown. The archived Debrailler run for this comparison predates the whole-frame fallback and had four blanks. The README replay with fallback had three. Both recorded 144 edits.

## Signs · NSCR English (shared Stage-1 crops)

To compare Debrailler’s on-device Stage-2 recognizer (`16.74M`) against BrailleQwen-2B (`2.21B`) on full natural scenes without bypassing Stage 1’s padding contract, we selected all 36 clean full-scene uncontracted English and numeric signs in `nscr_test` (36 distinct groups, `270` English characters, selected strictly from NSCR ground-truth labels with no label typos or contracted words; roster SHA-256 `be443a673294cd43e9c0646ed116fb5cba820ad45aa4a593a3761cd9593fb872`).

Because BrailleQwen reads cropped Braille strips rather than locating Braille in full scenes, Debrailler’s 8.9M Stage-1 detector (`predict_regions_multiscale` + `pad_region_box`) runs once per full photo and supplies the exact same padded crops (in reading order) to both Debrailler Stage 2 + Liblouis `en-ueb-g1.ctb` (`25.62M` total) and BrailleQwen-2B (`2.22B` total, BF16 greedy, `256` tokens). Visual inspection of all 40 Stage-1 crops confirmed zero printed-text leakage. Two scenes (`sid=104` and `sid=158`) included a Stage-1 false-positive box on non-Braille decoration; Debrailler Stage 2 rejected one of them (`sid=104`, `0` edits vs. `2` for BrailleQwen). Both pipelines tied at `30 / 36` (`83.3%`) exact scenes (`14` vs. `11` edits; `5.19%` vs. `4.07%` pooled text CER).

*Historical note:* An earlier 29-crop recognition-only pilot fed raw unpadded VOC bounding-box JPEGs directly into Stage 2 (bypassing both Stage 1 and `pad_region_box`), yielding `27 / 29` (`93.1%`) exact / `12` edits for Debrailler vs. `29 / 29` for BrailleQwen. Subsequent ablation confirmed that unpadded tight crops double Stage-2 CER across all 232 NSCR VOC segments (`13.27%` vs. `6.28%` with `pad_region_box`), whereas adding unconditional border padding hurts already-padded crops (`6.28%` → `8.51%`) and BrailleBench strips (`18.47%` → `28.15%`). The 36-scene shared Stage-1 crop protocol keeps Stage 2 in-distribution while running both readers from full photos. See the [shared-crop command](#versions-and-rerun) below.

## Packaging

The local Commons categories for pharmaceutical packaging and food products contain nine photos. Four appear in the full-scene Signs manifest with verified labels. Three belong to training and one to validation. One validation photo is insufficient for a separate benchmark.

## Supplement · BrailleBench Grade 1

This measures **English print transcription**. It is separate from the six-dot NSCR replay and the unscored Packaging slice. The [model card](https://huggingface.co/ai4bharat/BrailleQwen-2B#braillebench-development-set) identifies BrailleBench as a development set used to design synthetic training data. BrailleQwen’s authors say they used no benchmark photos or labels to fine-tune the model. Debrailler has evaluated these strips before. Neither result estimates performance on unseen images.

Use all 215 Grade 1 strips in [the authors’ benchmark](https://github.com/Kartik0806/BrailleBench/tree/04a075a3cea8a72d635e5ea9dbe142c0673ebb1f/real-braille-images/benchmark), in label order. Exclude other grades and the separate book collection by design. The pinned roster covers only those 215 unique inputs. Both readers receive the same whole RGB strip, without reference boxes, labels or reference lengths.

- **Debrailler v4-Clean** uses the Signs detector at 960 px with its conditional 1280 px pass, then crops its own regions and runs the two cell readers with tiling and three views. When Stage 1 finds zero regions, it falls back to a whole-frame Stage-2 pass and accepts the result only if at least 2 cells decode (`0 / 158` FPs across all negative pools; cuts BrailleBench blanks from `18` to `1` and CER from `15.16%` to `12.26%`). Back-translate normalized six-dot lines with Liblouis 3.39.0 using the known Grade 1 table `en-ueb-g1.ctb`. Note that BrailleBench Grade 1 includes flat 2D printed diagrams with placeholder dots, hand-drawn circles, visible print edges, and non-English strips alongside embossed photos.
- **BrailleQwen-2B** processes the whole strip with its own image processor. Its chat template receives the image and “Transcribe the Braille characters shown in this image.” No system message or grade hint. Run BF16 greedy generation with a fixed 256-token limit. Retain the output if capped. No answer reached the limit.

Compare both outputs against `ground_truth`. Lowercase, trim and collapse whitespace to one space. Keep punctuation. The denominator is 2,593 English characters. Every blank counts as deletion of the full reference. No failed calls or exclusions. A fresh Grade 1-only run reproduced the archived aggregate for both readers. The [historical retry experiment](RESEARCH.md) uses a different protocol.

## Independent English test

On 19 December 2026, **0 Signs and 0 Packaging photos** met the criteria for an independent paired English test. No inference was run on those candidates. Exposure of the underlying Qwen model to other public sources is unknown.

We required private originals captured after both frozen releases, with independent English and six-dot references. The [BrailleQwen revision](https://huggingface.co/api/models/ai4bharat/BrailleQwen-2B/revision/eb4acaebb027b7c4aa9e73a6e62cb6c7755898d0) dates to 31 October 2026. The [Core weight release commit](https://github.com/debrailler/debrailler-core/commit/d8072f760b6164c53efbedc10bb7870cceac5e8e) dates to 19 December. We rejected entire source families before counting candidate photos. The counts below overlap.

| Local source | Reason for exclusion |
| --- | --- |
| Owner field photos | All three original files match the owner verification receipt dated 17 December. Two have positive raw-cell references and one is a negative. There is no independent English key or EXIF capture date. All three were replayed with the previous reader. The 32 labeled page photos, including five English pages, and guided page repeats are Documents. |
| [Signs training and calibration](TRAINING.md) | Verified 1,039 image hashes across 568 groups. Excluded 887 training and 152 validation images, including close-ups, regions, calibration and checkpoint selection. Also excluded every negative pool (287 entries), mined views, book replay and their source variants. |
| Commons | All 252 public originals excluded, including 250 with draft records, all 12 previous selection rows and all nine packaging candidates. A separate, older reader assisted with draft annotation. Its influence on individual labels is unresolved. |
| NSCR and BrailleBench | NSCR has 554 scene records, 546 unique files and 480 groups. Its test split has already been replayed. For the independent test we excluded both public copies, all 259 BrailleBench benchmark photos and the 142 book images. Other public and synthetic exports also lack qualifying provenance. |

The field files had no exact match in the checked scene, negative, Commons or benchmark inventories. A previous rotated and reflected whole-image screen found no review hits across 992 files. Different crops, items with the same design and capture sessions can escape those checks. We could not establish independent groups for the field set. The local data and review directories yielded no later qualifying originals.

### Proposed blind pilot

1. **Freeze before capture.** Use the versions below and the released Signs settings. Take the first 12 eligible English signs and 12 eligible packages separately, starting 20 December 2026 UTC or later. Aim for ordinary full-frame photographs of short, uncontracted six-dot UEB Grade 1 labels. Keep the owner receipt, trusted capture date, original bytes and SHA-256 locally. Avoid visible print that gives away the answer.
2. **Group before scoring.** Link the same physical item, product or sign template, location and capture session across all sources. Check hashes and perceptual neighbors including crops, rotations and edited copies, then review manually. Reject unresolved provenance and any group used for training, mining, drafts, tuning, threshold or checkpoint decisions, or prior evaluation. Take one frame per remaining group in capture order. Log all exclusions and replacements before inference. If a slice falls short, keep it unscored.
3. **Label blind.** Two Braille readers independently transcribe the visible cells, spaces and line breaks and translate to English with surrounding print hidden. No model drafts or access to each other’s labels. A third reader resolves disagreements before inference. Reject illegible, incomplete or ambiguous labels and other grades at this stage. Lock the ordered IDs, groups, input hashes and both reference sets privately.
4. **Run once offline.** Give both readers identical EXIF-oriented RGB full frames without boxes. Back-translate Debrailler FP32 output using the fixed Liblouis `en-ueb-g1.ctb` table. Run BrailleQwen BF16 with its chat template and “Transcribe the Braille characters shown in this image.” Use greedy decoding with a 256-token cap. Record truncations. No retakes, retries, prompt changes or tuning.
5. **Report each slice separately.** Compare English outputs with the same human print reference, lowercasing and collapsing whitespace to one space, trimming ends and retaining punctuation. Separately score Debrailler’s Unicode cells with the page rules. Never reconstruct cells from BrailleQwen text. Report pooled CER, edits, characters, exact reads, blanks and failures for all locked photos. Release only aggregate counts for review. Fresh photos cannot rule out familiar wording or designs.

## Versions and rerun

The [aggregate JSON](benchmarks.json) preserves the [original counts and roster digests](https://github.com/debrailler/debrailler-research/blob/cb5ace3778f1c6f95b7c9a0eca9abc67723f1c13/docs/benchmarks.json). The [comparison runners](https://github.com/debrailler/debrailler-research/tree/cb5ace3778f1c6f95b7c9a0eca9abc67723f1c13/scripts) use the model code from [Research 3c3c44f](https://github.com/debrailler/debrailler-research/tree/3c3c44f72db99835c41b5cbf60cb3e2f2d8500de). To [render the tables](../scripts/benchmark_tables.py), run `python3 -B -m scripts.benchmark_tables`. The tests check the README against this output. We did not measure comparable latency or test Core ML on iPhone.

- **Document code.** To reproduce the orientation correction, build [Core 3394eb3](https://github.com/debrailler/debrailler-core/commit/3394eb3fcdb7877d5f4038d8d6632a50dde91beb). [Core PR #2](https://github.com/debrailler/debrailler-core/pull/2) added the numeric-prefix cue to [d8072f7](https://github.com/debrailler/debrailler-core/commit/d8072f760b6164c53efbedc10bb7870cceac5e8e), the revision that pins the ONNX weights. The replay records the fix and the ONNX digest but does not identify the exact native build.
- **Debrailler models.** Use the Apache-2.0 weights from `v0.2.0-rc.2` on the [Core releases page](https://github.com/debrailler/debrailler-core/releases). They are byte-for-byte identical to the RC1 weights used in this comparison. The runner checks the Document ONNX digest and the three [Signs checkpoint digests](../debrailler_data/reader-settings.json). The private v3.5 process (`bf70771`) received only the sequence number, dimensions and RGB pixels. Its dependencies stay outside this checkout.
- **brailletools** uses [brailleocr 1a4194f](https://github.com/brailletools/brailleocr/tree/1a4194f3546c6d35e87d816b382a4d231ad6c2b6/js) and its pinned [dataset v0.2.0](https://github.com/brailletools/dataset/tree/1b0db31c2fc5a1bdcd98414e1b21fdf71cc763b0/models) ONNX detector and classifier. Upstream declares [BSD-3-Clause for the JS reader](https://github.com/brailletools/brailleocr/blob/1a4194f3546c6d35e87d816b382a4d231ad6c2b6/LICENSE.md) and [original models](https://github.com/brailletools/dataset/blob/1b0db31c2fc5a1bdcd98414e1b21fdf71cc763b0/README.md#license). Its separate [training project](https://github.com/brailletools/braille-training/tree/d648a4baefc568f3ddeafee81c0b393856287e12) uses Ultralytics and declares AGPL-3.0. No external reader code or models are bundled.
- **BrailleQwen-2B** uses [AI4Bharat’s eb4acae snapshot](https://huggingface.co/ai4bharat/BrailleQwen-2B/tree/eb4acaebb027b7c4aa9e73a6e62cb6c7755898d0) (Apache-2.0). Use Transformers 5.26.0, local files only. Debrailler uses [Liblouis 3.39.0 and the iOS tables](https://github.com/debrailler/debrailler-ios/tree/1054460f5eaf3844d578417f209ece1714c05638/Vendor/Liblouis) (LGPL-2.1-or-later).
- **AngelinaReader** has no measured row. At [d9ef306](https://github.com/IlyaOvodov/AngelinaReader/tree/d9ef306d697388808a1e6ccdaeaa3e9eb90e737e) there is no explicit code license. The [standalone weights](https://ovdv.ru/files/retina_chars_eced60.clr.008) returned HTTP 404. The older address yielded no file and GitHub had no release assets. [The maintainer confirms the download is unavailable](https://github.com/IlyaOvodov/AngelinaReader/issues/54). The AngelinaDataset images are a separate project.

Run from the Research root with Python 3.13, the [training dependencies](../requirements-train.txt) and local files at the revisions above. Set `WORK` to an existing scratch directory outside Git. Set `CORE` to the Core checkout at `3394eb3`, `OCR` to the brailleocr checkout, `MODELS` to the brailletools ONNX directory, `ONNX` to the extracted release ONNX directory and `ANGELINA` to the AngelinaDataset checkout. On Linux, with Node 24, OpenCV 5 development headers and Core’s Rust toolchain installed, run the following.

```sh
(cd "$OCR/js" && npm ci --omit=dev --ignore-scripts --no-audit --no-fund)
"$CORE/Scripts/build-printed-linux.sh" "$WORK/printed.so" --test
python3 -B -m scripts.compare_readers document --data "$ANGELINA" \
  --core "$WORK/printed.so" --settings "$CORE/Sources/DebraillerInference/Resources/document-settings.json" \
  --onnx "$ONNX/HybridBraille.onnx" --js "$OCR/js" --models "$MODELS"
```

For the NSCR evaluation use a CUDA GPU. Set `CHECKPOINTS` to the release’s `pytorch/data/clean-retrain` directory. The command requires the local NSCR manifest and photos under `DATA_ROOT`. It reproduces only v4 because the old reader is private.

```sh
python3 -B -m scripts.compare_readers scenes --data "$DATA_ROOT" --checkpoints "$CHECKPOINTS"
```

Both English comparisons use the same CUDA checkpoints, Transformers 5.26.0 and a local BrailleQwen snapshot. Set `IOS` to the pinned iOS checkout and `QWEN` to the snapshot directory. Build Liblouis once, then run the **NSCR shared-crop comparison** on the full scenes.

```sh
src="$IOS/Vendor/Liblouis/liblouis"
cc -O2 -shared -fPIC -DHAVE_CONFIG_H -I"$src" -I"$src/include" "$src"/*.c -o "$WORK/liblouis.so"
HF_HUB_OFFLINE=1 python3 -B -m scripts.compare_nscr_english_stage1 --data "$DATA_ROOT" --checkpoints "$CHECKPOINTS" \
  --qwen "$QWEN" --liblouis "$WORK/liblouis.so" --tables "$IOS/Sources/BrailleTranslation/Resources/Tables"
```

For the **Grade 1 supplement**, set `BENCH` to `real-braille-images/benchmark`. The benchmark revision specifies no redistribution license. Keep images and references local.

```sh
HF_HUB_OFFLINE=1 python3 -B -m scripts.compare_readers grade1 --data "$BENCH" --checkpoints "$CHECKPOINTS" \
  --qwen "$QWEN" --liblouis "$WORK/liblouis.so" --tables "$IOS/Sources/BrailleTranslation/Resources/Tables"
```

Each run emits aggregate JSON to stdout. The roster digest covers the ordered array of `[id, group, image_sha256, normalized_reference]` records as compact UTF-8 JSON. Only aggregate counts and version metadata go into the website export.

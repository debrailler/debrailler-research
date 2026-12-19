# Whole-page evaluation

The [five-item example](../README.md#try-the-scorer) creates working examples of every file in `debrailler-document-replay-v1`. The scorer uses the Python standard library. Real predictions require a separate native reader.

## Freeze the run

Start from the structure of `demo/manifest.json`. Set `population` to `development_replay`, list the eligible IDs and groups, and replace every placeholder with the actual dataset, model, runtime and evaluator pins. Record the archive and metadata hashes, checkpoint, exported model, rights receipt, settings, preprocessor and rectified input hashes. Record orientation and side policies. The reader boundary is `upright_rectified_rgba`.

## Prepare and score

Extract the archive first. `prepare` checks the archive, metadata and local images, then writes a label-free list. Use fresh output filenames.

```sh
python3 -B -m debrailler_eval.document prepare RUN.json BUNDLE.zip EXTRACTED/ INPUTS.json
```

For a photo-free Commons archive with `sources.jsonl`, add `--materialized DOWNLOADER-OUTPUT/` pointing to the separate image directory.

Give inference only `INPUTS.json` and the selected images. Follow `demo/predictions.json` for the output format. Copy the frozen model and runtime fields, hash the exact input file into `inputs_sha256` and include each ID once. Use `recognized` for nonempty Braille. Use empty text for `empty`, `prediction_failure`, `invalid_input` or `retake`.

```sh
python3 -B -m debrailler_eval.document score RUN.json EXTRACTED/metadata.jsonl INPUTS.json PREDICTIONS.json REPORT.json
```

## Read the report

Blank Braille cells become spaces. The scorer collapses whitespace within lines, drops blank lines and preserves line breaks. Character error rate is edit distance divided by reference length, including gaps and line breaks. A failed positive loses every reference character.

Compare median, P90 and the fraction at or below 2% error within each split and capture role. Negatives have no per-page CER. Their insertions count in the pooled result. The report omits both texts but retains IDs, groups and per-item counts.

# Whole-page Document replay

This measures the raw six-dot Braille a **Document / Book Page** read delivers,
not its translation, dot-coordinate accuracy, capture guidance or Signs
accuracy. `debrailler-document-replay-v1` is deliberately narrower than the
historical scorer: it scores the entire delivered text of a reviewed
single-page image. It does not import historical receipts, crop outputs to
labeled polygons, use oracle text, or reproduce a historical benchmark by
changing its denominator.

## Freeze the run

1. **Dataset.** Approve the exact versioned archive and eligible ID/group roster
   before any predictions. This protocol accepts complete `pages` transcripts
   (no clipped outline, multiple regions or region-only references) and
   separately chosen, confirmed negatives. Review that each transcript covers
   the whole page. `outline_clipped` must be a JSON boolean, and only `false`
   qualifies. No outline at all is allowed if the transcript covers the full
   page. The catalog must preserve `train`, `validation` or `test` and must
   not put the same group in two splits, even outside the selected roster.
   V1 accepts only `development_replay` for real material. Of 42 staged owner
   photos, at most 30 pass the outline rule: 8 train pages, 12 test pages, and
   10 guided repeats linked to their original test groups. A test label or a
   downloadable archive does not make these groups independent. Freeze a
   separate protocol for genuinely unseen groups.
2. **Model.** Pin the approved checkpoint SHA-256, deployed artifact SHA-256
   and rights receipt SHA-256. The selected Document checkpoint is sparse-sites
   `1f3775c5c2845edab3d5218583356f84fb7784c974f73777299945c05cf12d7f`.
   Verify the bytes and corresponding source using **debrailler-core**'s
   `models/README.md` and `tools/verify_model_release.py`. The old tract/ONNX
   reader is not a substitute. Its existing Python wheel does not implement
   this model. No model or receipt is supplied by this repository.
3. **Runtime.** Pin current Core and evaluator commits, platform/toolchain,
   executable entry point and settings file SHA-256. The native API expects
   upright, already rectified RGBA; the dataset gives you original upright
   WebPs, not those pixels. Before recognition, record the rectifier build
   and configuration as `preprocessor_sha256` and freeze a raster receipt
   with each ID's rectified width, height, and SHA-256 of tightly packed RGBA
   bytes (`rectified_inputs_sha256` pins that receipt). Record a terminal
   preprocessing failure when no raster can be produced. The real adapter
   must verify that receipt at the native boundary. Document orientation,
   color conversion, side and rectification policies. No label regions,
   transcripts, private crops or device calibration go into those choices.
4. **Protocol.** Freeze the run manifest outside the evaluated source commit
   and record the commands and file checksums. The scorer compares content and
   provenance pins; it does not attest that hashes in a receipt are truthful,
   that groups are independent or that anyone has distribution rights.

The demo generates a full manifest template. Replace its synthetic values and
select one entry per item: `{"id":"…","group":"…"}`. `dataset` holds `version`,
`archive_sha256` and `metadata_sha256`. `model` holds `checkpoint_sha256`,
`artifact_sha256` and `rights_receipt_sha256`. `runtime` holds `core_commit`,
`entry_point`, `toolchain`, `settings_sha256`, `preprocessor_sha256`,
`rectified_inputs_sha256`, `input_stage`, `orientation_policy` and `side_policy`. `population`, `name`, `protocol` and `evaluator_commit`
complete the manifest. Use actual full Git SHAs and exact file digests, not
placeholder pins.

## Run without reference leakage

```sh
# Owner bundle, with the sanitized WebPs included:
python3 -B -m debrailler_eval.document prepare RUN.json OWNER.zip EXTRACTED/ INPUTS.json

# Or run confirmed Commons negatives from the photo-free source-pinned labels ZIP:
python3 -B -m debrailler_eval.document prepare RUN.json COMMONS-LABELS.zip EXTRACTED/ INPUTS.json \
  --materialized DOWNLOADER-OUTPUT/

python3 -B -m debrailler_eval.document score RUN.json EXTRACTED/metadata.jsonl INPUTS.json PREDICTIONS.json REPORT.json
sha256sum RUN.json RASTERS.json INPUTS.json PREDICTIONS.json REPORT.json
```

In both modes, `prepare` checks the exact archive and label bytes. For the
owner bundle it verifies each chosen image in both the ZIP and its extraction.
For Commons, follow `DOWNLOAD.md` in **debrailler-dataset** first, using a
separate output directory. The scorer pairs the archived `sources.jsonl`
entry with the label and checks the **derived WebP** against the pinned output
SHA-256. It never fetches a network image, reads an original JPEG or falls back
to the labels directory. The Commons package only supplies confirmed negatives
for this Document protocol; its signs are not page positives.

`INPUTS.json` has only IDs, relative image names, hashes and dimensions.
Run inference with the selected `images/` and input list, not the archive,
scorer metadata or working repo. `RASTERS.json` is the separately generated
rectification receipt that the real adapter verifies. Record one terminal
outcome per ID using this JSON shape:

```json
{
  "protocol": "debrailler-document-replay-v1",
  "inputs_sha256": "sha256 of INPUTS.json bytes",
  "model": {"checkpoint_sha256": "…", "artifact_sha256": "…", "rights_receipt_sha256": "…"},
  "runtime": {
    "core_commit": "…", "entry_point": "…", "toolchain": "…", "settings_sha256": "…",
    "preprocessor_sha256": "…", "rectified_inputs_sha256": "…",
    "input_stage": "upright_rectified_rgba", "orientation_policy": "…", "side_policy": "…"
  },
  "items": [{"id": "example", "status": "recognized", "text": "⠁⠃"}]
}
```

Use `recognized` for delivered, nonempty raw Braille. Use `empty`,
`prediction_failure`, `invalid_input` or `retake` with empty text. Do not retry
or drop failed items unless the run protocol separately defines a recapture
arm. IDs must match exactly, with no extras or missing records. The report
contains no reference or prediction text. Keep the unredacted input/output
receipts local until their inclusion is approved separately.

## Read the report

Each positive gets `(substitutions + deletions + insertions) / normalized
reference length`. Normalize a blank Braille cell to a space, collapse runs
within each line, remove empty lines and join with newlines. Word gaps and
line breaks count as symbols. A failed positive scores 100% deletions; a
recognized output can exceed 100% CER. Report median and linearly interpolated
P90 within each `split/capture_role` cohort, with group counts, usable outputs
at ≤2%, and the status breakdown. In particular, keep train pages, test pages,
and guided repeats separate. Guided repeats share test groups and are not
additional independent trials. Fewer than ten groups makes P90 very
small-sample evidence. Mixed-cohort, recognized-only and pooled summaries are
secondary. Negatives have no CER: report nonempty outputs and insertions.
Paired group uncertainty, latency, position and capture measurements are
outside the first scorer; do not infer them from its report.

## Before publishing

- Record the research code license separately from model and data rights.
  The credits of the data and model releases stay with those artifacts.
  Release no NSCR-trained prototype, NSCR inputs, draft labels or prediction
  logs. The selected clean models are not initialized from that prototype
  and did not train on NSCR images; dataset lineage should still disclose
  the machine-drafted, human-reviewed labels and the YOLO11s initialization.
- Approve the exact archive, roster and model distribution receipt. Supply a
  pinned, portable current Document inference adapter and matching backend;
  the qualified CPU model/wheel is still missing. Exercise one cleared page
  through both the native API and current wheel before calling the workflow
  repeatable. Check Braille text and position/orientation against the same
  frozen settings, then run all frozen IDs from a fresh checkout.
- Publish the exact successful command, frozen manifest, output report hash
  and scope with the result. The historical Linux replay matched 129 prepared
  development/evaluation transcripts and 87 overlapping public controls; it
  did not supply a standalone CPU model release or an independent benchmark.

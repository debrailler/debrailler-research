# Whole-Page Document Evaluation (`debrailler-document-replay-v1`)

`debrailler_eval.document` measures raw six-dot Unicode Braille accuracy on complete single-page Document reads using only the Python 3.10+ standard library.

## Workflow (No Reference Leakage)

1. **Freeze a run manifest (`RUN.json`)** pinning dataset archive/metadata SHA-256, model checkpoint/artifact/receipt SHA-256 (current clean-room `printed` checkpoint: `f8a56bcd0d4ef5892cea808b06db75bd57ed46a41b12826dbd4ba98b1c42d057`), runtime commit, preprocessor/raster receipt SHA-256, and eligible ID/group roster.
2. **Prepare an image-only handoff (`INPUTS.json`)**:
   ```sh
   # Standard archive with WebP images
   python3 -B -m debrailler_eval.document prepare RUN.json BUNDLE.zip EXTRACTED/ INPUTS.json

   # Commons photo-free labels archive + locally materialized images
   python3 -B -m debrailler_eval.document prepare RUN.json COMMONS-LABELS.zip EXTRACTED/ INPUTS.json \
     --materialized DOWNLOADER-OUTPUT/
   ```
3. **Run inference** against `INPUTS.json` and `EXTRACTED/images/` only, writing one record per ID (`recognized`, `empty`, `prediction_failure`, `invalid_input`, or `retake`) to `PREDICTIONS.json`:
   ```json
   {
     "protocol": "debrailler-document-replay-v1",
     "inputs_sha256": "<sha256 of INPUTS.json>",
     "model": {"checkpoint_sha256": "…", "artifact_sha256": "…", "rights_receipt_sha256": "…"},
     "runtime": {
       "core_commit": "…", "entry_point": "…", "toolchain": "…", "settings_sha256": "…",
       "preprocessor_sha256": "…", "rectified_inputs_sha256": "…",
       "input_stage": "upright_rectified_rgba", "orientation_policy": "…", "side_policy": "…"
     },
     "items": [{"id": "example", "status": "recognized", "text": "⠁⠃"}]
   }
   ```
4. **Score and record checksums**:
   ```sh
   python3 -B -m debrailler_eval.document score RUN.json EXTRACTED/metadata.jsonl INPUTS.json PREDICTIONS.json REPORT.json
   sha256sum RUN.json RASTERS.json INPUTS.json PREDICTIONS.json REPORT.json
   ```

## Scoring Rules

- **Normalization:** Blank Braille cell (`⠀`) -> ASCII space; collapse consecutive spaces per line; drop empty lines; join with `\n`.
- **Positives:** Per-page `CER = edit_distance(ref, hyp) / len(ref)` (failed positives count as 100% deletions). Report median, interpolated P90, `% ≤ 2%`, and status breakdown per `split/capture_role` cohort. Keep `train`, `test`, and `guided` repeats separate.
- **Negatives:** Report non-empty emissions and total inserted Braille characters separately (no CER).
- **Redaction:** `REPORT.json` omits reference and predicted text so aggregate scores can be shared safely.

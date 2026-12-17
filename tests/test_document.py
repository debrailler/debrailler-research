import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

from debrailler_eval.document import digest, serialized
from debrailler_eval.metrics import edits, normalize, quantile


class MetricsTests(unittest.TestCase):
    def test_normalization_keeps_one_gap_and_line_break(self):
        self.assertEqual(normalize("  ⠁  ⠃\n\n ⠉⠀⠀⠙ "), "⠁ ⠃\n⠉ ⠙")
        for bad in ("print text", "⣿", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize(bad)

    def test_cell_gap_and_line_break_are_each_an_edit(self):
        reference = "⠁⠃ ⠉\n⠙"
        self.assertEqual(edits(reference, reference), (0, 0, 0))
        self.assertEqual(edits(reference, "⠁⠁ ⠉\n⠙"), (1, 0, 0))
        self.assertEqual(edits(reference, "⠁⠃⠉\n⠙"), (0, 1, 0))
        self.assertEqual(edits(reference, "⠁⠃ ⠉ ⠙"), (1, 0, 0))
        self.assertEqual(edits(reference, "⠁⠃ ⠉"), (0, 2, 0))
        self.assertEqual(edits(reference, ""), (0, 6, 0))
        self.assertEqual(edits("", "⠁"), (0, 0, 1))

    def test_quantiles_use_linear_interpolation(self):
        self.assertEqual(quantile([1, 0, 0.5], .5), 0.5)
        self.assertAlmostEqual(quantile([1, 0, 0.5], .9), 0.9)
        self.assertIsNone(quantile([], .9))


class CLITests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "run with spaces"
        self.success(self.invoke("examples.demo", "create", self.root))
        self.manifest = self.root / "manifest.json"
        self.bundle = self.root / "bundle"
        self.archive = self.root / "synthetic.zip"
        self.metadata = self.bundle / "metadata.jsonl"
        self.inputs = self.root / "inputs.json"
        self.predictions = self.root / "predictions.json"
        self.report = self.root / "report.json"

    def invoke(self, module, *args):
        return subprocess.run([sys.executable, "-S", "-B", "-m", module, *map(str, args)],
                              capture_output=True, text=True, check=False)

    def prepare(self, *args):
        return self.invoke("debrailler_eval.document", "prepare", self.manifest, self.archive, self.bundle, self.inputs, *args)

    def score(self):
        return self.invoke("debrailler_eval.document", "score", self.manifest, self.metadata,
                           self.inputs, self.predictions, self.report)

    def success(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)

    def failure(self, result, reason):
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(reason, result.stderr)
        self.assertFalse(self.report.exists())

    def predicted(self):
        self.success(self.prepare())
        self.success(self.invoke("examples.demo", "predict", self.inputs, self.predictions))
        return json.loads(self.predictions.read_bytes())

    def test_smoke_checks_groups_empty_failures_and_negatives(self):
        self.predicted()
        for row in json.loads(self.inputs.read_bytes())["items"]:
            self.assertEqual(set(row), {"id", "image", "sha256", "width", "height"})
        self.success(self.score())
        report = json.loads(self.report.read_bytes())
        self.assertEqual(report["population"], "synthetic")
        self.assertEqual(report["positive"]["groups"], 2)
        self.assertEqual(report["positive"]["items"], 3)
        self.assertEqual(report["positive"]["median_cer"], .5)
        self.assertAlmostEqual(report["positive"]["p90_cer"], .9)
        self.assertTrue(report["positive"]["p90_very_small_sample"])
        self.assertEqual(report["positive"]["usable_fraction_at_most_2pct"], 1 / 3)
        cohorts = report["cohorts"]
        self.assertEqual(cohorts["train/page"]["positive"]["median_cer"], 1)
        self.assertEqual(cohorts["test/page"]["positive"]["median_cer"], 0)
        self.assertEqual(cohorts["test/guided_repeat"]["positive"]["median_cer"], .5)
        self.assertEqual(cohorts["train/scene"]["negative"]["nonempty"], 1)
        self.assertEqual(cohorts["validation/scene"]["negative"]["nonempty"], 0)
        self.assertEqual(report["negative"]["nonempty"], 1)
        self.assertEqual(report["negative"]["insertions"], 1)
        self.assertEqual(report["pooled"]["cer_including_negative_insertions"], 4 / 9)
        self.assertEqual([x["cer"] for x in report["items"]], [0, .5, 1, None, None])
        self.assertNotIn("⠁", self.report.read_text(encoding="utf-8"))
        old = self.report.read_bytes()
        self.assertEqual(self.score().returncode, 2)
        self.assertEqual(self.report.read_bytes(), old)

    def test_missing_and_duplicate_predictions_are_errors(self):
        predictions = self.predicted()
        original = list(predictions["items"])
        for bad, reason in ((original[:-1], "cover every"), (original + original[:1], "duplicate")):
            with self.subTest(reason=reason):
                self.predictions.write_bytes(serialized({**predictions, "items": bad}))
                self.failure(self.score(), reason)

    def test_prediction_receipt_pins_and_status_are_checked(self):
        predictions = self.predicted()
        for changes, reason in (
            ({"inputs_sha256": "f" * 64}, "not bound"),
            ({"runtime": {**predictions["runtime"], "toolchain": "other"}}, "provenance differs"),
            ({"runtime": {**predictions["runtime"], "rectified_inputs_sha256": "f" * 64}}, "provenance differs"),
            ({"items": [{**predictions["items"][0], "status": "empty"}, *predictions["items"][1:]]}, "status and text"),
        ):
            with self.subTest(reason=reason):
                self.predictions.write_bytes(serialized({**predictions, **changes}))
                self.failure(self.score(), reason)

    def test_tampered_archive_metadata_image_and_input_are_rejected(self):
        self.predicted()
        for path, action, reason in (
            (self.archive, self.prepare, "archive does not match"),
            (self.metadata, self.prepare, "metadata does not match"),
            (self.bundle / "images/clean.webp", self.prepare, "image is not"),
            (self.inputs, self.score, "input manifest does not match"),
        ):
            with self.subTest(reason=reason):
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                try:
                    self.failure(action(), reason)
                finally:
                    path.write_bytes(original)

    def test_nested_release_archive_and_extract_must_match_by_member(self):
        manifest = json.loads(self.manifest.read_bytes())
        self.archive.unlink()
        with ZipFile(self.archive, "x") as archive:
            for path in self.bundle.rglob("*"):
                if path.is_file():
                    archive.write(path, "debrailler-v0.1/" + path.relative_to(self.bundle).as_posix())
        manifest["dataset"]["archive_sha256"] = digest(self.archive)
        self.manifest.write_bytes(serialized(manifest))
        self.success(self.prepare())
        self.inputs.unlink()
        self.archive.unlink()
        with ZipFile(self.archive, "x") as archive:
            archive.write(self.metadata, "metadata.jsonl")
        manifest["dataset"]["archive_sha256"] = digest(self.archive)
        self.manifest.write_bytes(serialized(manifest))
        self.failure(self.prepare(), "archive missing")

    def commons_archive(self, *, match_source=True):
        rows = [json.loads(line) for line in self.metadata.read_bytes().splitlines()]
        chosen = next(row for row in rows if row["id"] == "negative")
        self.metadata.write_text(json.dumps(chosen) + "\n", encoding="utf-8")
        source = self.bundle / "sources.jsonl"
        source.write_text(json.dumps({
            "id": chosen["id"], "image": chosen["image"], "sha1": "1" * 40, "sha256": "1" * 64,
            "output_sha256": chosen["sha256"] if match_source else "0" * 64,
        }) + "\n", encoding="utf-8")
        self.archive.unlink()
        with ZipFile(self.archive, "x") as archive:
            archive.write(self.metadata, "metadata.jsonl")
            archive.write(source, "sources.jsonl")
        manifest = json.loads(self.manifest.read_bytes())
        manifest["dataset"]["archive_sha256"] = digest(self.archive)
        manifest["dataset"]["metadata_sha256"] = digest(self.metadata)
        manifest["items"] = [{"id": chosen["id"], "group": chosen["group"]}]
        self.manifest.write_bytes(serialized(manifest))
        return chosen["image"]

    def test_label_only_archive_accepts_only_explicit_verified_derivatives(self):
        image = self.commons_archive()
        materialized = self.root / "download output"
        (materialized / "images").mkdir(parents=True)
        original = self.bundle / image  # Present as a decoy; must never be fallback input.
        derivative = materialized / image
        self.failure(self.prepare(), "supply --materialized")
        self.failure(self.prepare("--materialized", self.bundle), "separate directory")
        self.failure(self.prepare("--materialized", materialized), "No such file")
        derivative.symlink_to(original)
        self.failure(self.prepare("--materialized", materialized), "not the expected version")
        derivative.unlink()
        derivative.write_bytes(b"not the derivative")
        self.failure(self.prepare("--materialized", materialized), "not the expected version")
        derivative.write_bytes(original.read_bytes())
        self.success(self.prepare("--materialized", materialized))
        self.assertEqual(json.loads(self.inputs.read_bytes())["items"][0]["image"], image)

    def test_label_only_archive_source_pairing_and_source_bytes_are_checked(self):
        self.commons_archive(match_source=False)
        materialized = self.root / "download output"
        materialized.mkdir()
        self.failure(self.prepare("--materialized", materialized), "source and label derivative pins disagree")
        source = self.bundle / "sources.jsonl"
        source.write_bytes(source.read_bytes() + b"\n")
        self.failure(self.prepare("--materialized", materialized), "archive member hash does not match: sources.jsonl")

    def test_unknown_splits_and_group_overlap_rejected_even_for_unselected_rows(self):
        original = [json.loads(line) for line in self.metadata.read_bytes().splitlines()]
        manifest = json.loads(self.manifest.read_bytes())
        manifest["items"] = manifest["items"][:1]
        for changes, reason in (
            ({"split": "reserved"}, "unknown dataset split"),
            ({"split": "train", "historical_split": "train"}, "group crosses release splits"),
            ({"historical_split": "train"}, "unexpected collection, capture role or historical split"),
        ):
            with self.subTest(reason=reason):
                rows = [original[0], {**original[1], **changes}, *original[2:]]
                self.metadata.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                manifest["dataset"]["metadata_sha256"] = digest(self.metadata)
                self.manifest.write_bytes(serialized(manifest))
                self.failure(self.prepare(), reason)

    def test_missing_and_nonboolean_outline_flags_are_rejected(self):
        original = [json.loads(line) for line in self.metadata.read_bytes().splitlines()]
        manifest = json.loads(self.manifest.read_bytes())
        for invalid in ({}, {"outline_clipped": "false"}, {"outline_clipped": 0}, {"outline_clipped": None}):
            with self.subTest(invalid=invalid):
                first = {k: v for k, v in original[0].items() if k != "outline_clipped"}
                rows = [{**first, **invalid}, *original[1:]]
                self.metadata.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                manifest["dataset"]["metadata_sha256"] = digest(self.metadata)
                self.manifest.write_bytes(serialized(manifest))
                self.failure(self.prepare(), "outline_clipped must be a boolean")

    def test_historical_replay_cannot_be_declared_held_out_by_changing_a_field(self):
        manifest = json.loads(self.manifest.read_bytes())
        manifest["population"] = "held_out"
        self.manifest.write_bytes(serialized(manifest))
        self.failure(self.prepare(), "unexpected protocol or population")

    def test_zero_placeholder_provenance_cannot_be_a_public_result(self):
        manifest = json.loads(self.manifest.read_bytes())
        manifest["population"] = "development_replay"
        self.manifest.write_bytes(serialized(manifest))
        self.failure(self.prepare(), "placeholder pins")

    def test_region_only_and_multi_region_cannot_be_scored_as_full_pages(self):
        manifest = json.loads(self.manifest.read_bytes())
        original = [json.loads(line) for line in self.metadata.read_bytes().splitlines()]
        for changes, reason in (
            ({"label_type": "region_only", "transcript": ""}, "complete Document transcript"),
            ({"regions": [{"transcript": "⠁"}, {"transcript": "⠃"}]}, "region-limited"),
            ({"outline_clipped": True}, "clipped outline"),
        ):
            with self.subTest(reason=reason):
                rows = [{**original[0], **changes}, *original[1:]]
                self.metadata.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                manifest["dataset"]["metadata_sha256"] = digest(self.metadata)
                self.manifest.write_bytes(serialized(manifest))
                self.failure(self.prepare(), reason)


if __name__ == "__main__":
    unittest.main()

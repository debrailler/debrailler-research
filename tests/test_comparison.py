import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from debrailler_eval.metrics import normalize
from scripts.benchmark_tables import tables
from scripts.compare_nscr_english_stage1 import ROSTER_SHA256 as ENGLISH_SCENES_ROSTER, SCENE_IDS
from scripts.compare_readers import Case, ROSTERS, compare, digest, freeze, grade1_strips, normalize_print


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "sample.png"
        Image.new("RGB", (4, 3), (15, 20, 25)).save(self.path)
        self.cases = [Case("first", "1", self.path, "a"), Case("second", "1", self.path, "bc!")]
        rows = [(c.key, c.group, digest(c.path), c.reference) for c in self.cases]
        self.pin = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()

    def test_exact_input_order_and_references(self):
        self.assertEqual(len(freeze(self.cases, self.pin)), 2)
        for cases in (self.cases[:1], self.cases[::-1], self.cases[:1] * 2,
                      [self.cases[0], Case("second", "1", self.path, "bc")]):
            with self.assertRaises(ValueError):
                freeze(cases, self.pin)
        hashes = freeze(self.cases, self.pin)
        self.path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            compare(self.cases, hashes, {"a": lambda *_: "abc"}, normalize_print)

    def test_paired_pixels_pooled_and_no_read(self):
        def first(image, group):
            image.putpixel((0, 0), (0, 0, 0))
            return next(predictions)

        def second(image, group):
            self.assertEqual(image.getpixel((0, 0)), (15, 20, 25))
            if next(failures):
                raise RuntimeError("unavailable")
            return " BC! "

        predictions, failures = iter([" a ", "  "]), iter([True, False])
        report = compare(self.cases, freeze(self.cases, self.pin), {"a": first, "b": second}, normalize_print)
        self.assertEqual(report["1"]["a"], dict(images=2, characters=4, edits=3, exact=1,
                                                no_read=1, failed=0, cer_pct=75.0))
        self.assertEqual(report["1"]["b"], dict(images=2, characters=4, edits=1, exact=1,
                                                no_read=1, failed=1, cer_pct=25.0))
        self.assertNotIn("bc!", json.dumps(report))

    def test_distinct_scoring_domains(self):
        self.assertEqual(normalize_print(" T\n  esT! "), "t est!")
        self.assertEqual(normalize("⠁⠀⠀⠃\n⠉"), "⠁ ⠃\n⠉")
        with self.assertRaises(ValueError):
            normalize("English")

    def test_grade1_input_only(self):
        root = self.path.parent
        labels = root / "labels.jsonl"
        records = [
            {"id": "a", "grade": 1, "image_path": "a.jpg", "ground_truth": " A!  "},
            {"id": "b", "grade": 2, "image_path": "b.jpg", "ground_truth": "B"},
            {"id": "c", "grade": "1", "image_path": "c.jpg", "ground_truth": "C"},
        ]
        labels.write_text("\n".join(json.dumps(row) for row in records))
        with patch("scripts.compare_readers.checked", return_value=labels):
            cases = list(grade1_strips(root))
        self.assertEqual([(c.key, c.group, c.reference) for c in cases], [("a", "1", "a!"), ("c", "1", "c")])


class TableTests(unittest.TestCase):
    def setUp(self):
        self.sample = dict(
            id="sample", status="measured", normalization="english", independent_holdout=False,
            n=3, reference_characters=10,
            rows=[dict(reader="a", edits=1, cer_pct=10.0, exact=2, no_read=0, failed=0),
                  dict(reader="b", edits=4, cer_pct=40.0, exact=1, no_read=1, failed=1)],
        )
        self.data = dict(readers={"a": {"label": "A"}, "b": {"label": "B"}}, slices=[self.sample])

    def test_measured_slices_and_exposure(self):
        other = dict(self.sample, id="other", normalization="braille", seen_by=["a"])
        self.data["slices"].extend([dict(id="pending", status="not_tested", n=0, rows=[]), other])
        english, braille = tables(self.data)
        self.assertIn("Pooled text CER", english)
        self.assertIn("**10.00%**", english)
        self.assertIn("Pooled CER", braille)
        self.assertNotIn("**", braille)
        for flag in (dict(supplementary=True), dict(development_set_for=["b"])):
            data = dict(self.data, slices=[dict(self.sample, **flag)])
            self.assertNotIn("**", tables(data)[0])

    def test_invalid_aggregates(self):
        for change in (dict(n=0), dict(reference_characters=0), dict(status="not_tested"),
                       dict(seen_by=["a"], independent_holdout=True), dict(rows=self.sample["rows"][:1])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                tables(dict(self.data, slices=[dict(self.sample, **change)]))
        for change in (dict(reader="b"), dict(cer_pct=0.1), dict(edits="1"), dict(edits=-1, cer_pct=-10.0),
                       dict(exact=3), dict(no_read=2), dict(failed=1)):
            first, second = self.sample["rows"]
            data = dict(self.data, slices=[dict(self.sample, rows=[dict(first, **change), second])])
            with self.subTest(change=change), self.assertRaises(ValueError):
                tables(data)
        with self.assertRaises(ValueError):
            tables(dict(self.data, slices=[self.sample, self.sample]))


class RecordedReplayTests(unittest.TestCase):
    """Check the archived replay against the runners, independent of display order or wording."""

    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        self.data = json.loads((root / "docs/benchmarks.json").read_text())
        self.slices = {s["id"]: s for s in self.data["slices"]}
        self.readme = (root / "README.md").read_text()

    def test_replay_coverage(self):
        runs = {
            "documents": (ROSTERS["document"], {"document", "brailletools"}),
            "signs": (ROSTERS["scenes"], {"signs", "legacy"}),
            "english_scenes": (ENGLISH_SCENES_ROSTER, {"signs", "s1_qwen"}),
            "english_g1": (ROSTERS["grade1"], {"signs", "qwen"}),
        }
        for key, (roster, readers) in runs.items():
            with self.subTest(key=key):
                s = self.slices[key]
                self.assertEqual(s["roster_sha256"], roster)
                self.assertEqual({r["reader"] for r in s["rows"]}, readers)
                self.assertEqual(s["excluded"], 0)
                self.assertTrue(all(r["failed"] == 0 for r in s["rows"]))
                self.assertIs(s["independent_holdout"], False)
                if key in ("english_scenes", "english_g1"):
                    self.assertEqual((s["grade"], s["normalization"]), (1, "english"))
                else:
                    self.assertEqual(s["normalization"], "braille")
        scenes = self.slices["english_scenes"]
        self.assertEqual(scenes["n"], len(SCENE_IDS))
        self.assertEqual(len(set(SCENE_IDS)), len(SCENE_IDS))
        self.assertEqual(scenes["groups"], scenes["n"])

    def test_exposure(self):
        self.assertEqual(self.slices["documents"]["seen_by"], ["brailletools"])
        supplement = self.slices["english_g1"]
        self.assertTrue(supplement["supplementary"])
        self.assertEqual(supplement["development_set_for"], ["qwen"])
        self.assertIn(supplement["model_card"], self.readme)
        packaging = self.slices["packaging"]
        self.assertEqual(packaging["status"], "not_tested")
        self.assertIs(packaging["independent_holdout"], False)
        audit = packaging["audit"]
        self.assertEqual(audit["training"] + audit["validation"], audit["verified_full_scene_labels"])

    def test_readme_tables(self):
        measured = [s for s in self.data["slices"] if s["status"] == "measured"]
        for s, block in zip(measured, tables(self.data), strict=True):
            self.assertRegex(s["roster_sha256"], r"^[0-9a-f]{64}$")
            self.assertIsInstance(s["independent_holdout"], bool)
            self.assertGreaterEqual(s["excluded"], 0)
            self.assertIn(block, self.readme)

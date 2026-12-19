import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from debrailler_eval.metrics import normalize
from scripts.benchmark_tables import tables
from scripts.compare_nscr_english_stage1 import ROSTER_SHA256 as ENGLISH_SCENES_ROSTER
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

    def test_website_and_readme_match(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads((root / "docs/benchmarks.json").read_text())
        readme = (root / "README.md").read_text()
        self.assertEqual([s["id"] for s in data["slices"]], ["documents", "signs", "english_scenes", "packaging", "english_g1"])
        self.assertEqual(data["slices"][0]["seen_by"], ["brailletools"])
        self.assertIn("seen by brailletools", readme)
        self.assertEqual(set(ROSTERS), {"document", "scenes", "grade1"})
        all_rosters = set(ROSTERS.values()) | {ENGLISH_SCENES_ROSTER}
        english_scenes = data["slices"][2]
        self.assertEqual(english_scenes["roster_sha256"], ENGLISH_SCENES_ROSTER)
        self.assertEqual((english_scenes["n"], english_scenes["groups"], english_scenes["reference_characters"]), (36, 36, 270))
        self.assertEqual([r["reader"] for r in english_scenes["rows"]], ["signs", "s1_qwen"])
        supplement = data["slices"][-1]
        self.assertTrue(supplement["supplementary"])
        self.assertEqual(supplement["roster_sha256"], ROSTERS["grade1"])
        self.assertEqual((supplement["grade"], supplement["normalization"]), (1, "english"))
        self.assertEqual((supplement["n"], supplement["reference_characters"]), (215, 2593))
        self.assertEqual([r["reader"] for r in supplement["rows"]], ["signs", "qwen"])
        self.assertEqual(supplement["development_set_for"], ["qwen"])
        self.assertIn(supplement["model_card"], readme)
        self.assertIn("development set", readme)
        self.assertIn("Pooled text CER", tables(data)[-1])
        self.assertNotIn("**", tables(data)[-1])
        self.assertNotIn("BrailleBench", readme.split("## Supplement")[0])
        for text in (readme, json.dumps(data)):
            self.assertNotRegex(text.lower(), r"grade[ _-]?2|english_g2|en-ueb-g2")
        for block in tables(data):
            self.assertIn(block, readme)
        for s in data["slices"]:
            self.assertIs(s["independent_holdout"], False)
            if s["status"] == "not_tested":
                self.assertEqual((s["id"], s["n"], s["rows"]), ("packaging", 0, []))
                continue
            self.assertIn(s["roster_sha256"], all_rosters)
            self.assertEqual(len(s["rows"]), 2)
            self.assertEqual(s["excluded"], 0)
            for row in s["rows"]:
                self.assertEqual(row["failed"], 0)

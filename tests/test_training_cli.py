"""CLI regression tests. The full CPU smoke test needs the two offline initializations."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
INIT = Path(os.environ.get("DEBRAILLER_INIT_DIR", ROOT / "data/clean-init"))
RTMDET = INIT / "rtmdet_s_8xb32-300e_coco.pth"
MNV4 = INIT / "mobilenetv4_conv_medium.e500_r224_in1k.safetensors"


def run(*args):
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    subprocess.run([sys.executable, "-B", *map(str, args)], check=True, env=env, cwd=ROOT)


def prepare(root):
    angelina, dsbi = root / "Angelina", root / "DSBI"
    for group, lists in {"books": ("train", "val"), "handwritten": ("train", "val"),
                         "not_braille": ("train",), "uploaded": ("test",)}.items():
        folder = angelina / group
        folder.mkdir(parents=True)
        for split in lists:
            (folder / f"{split}.txt").write_text(f"{split}.jpg\n" if group != "handwritten" else "")
            if group == "handwritten":
                continue
            Image.new("RGB", (192, 96), "grey").save(folder / f"{split}.jpg")
            cells = "" if group == "not_braille" else "0.2;0.2;0.3;0.5;1\n0.4;0.2;0.5;0.5;3\n"
            (folder / f"{split}.csv").write_text(cells)
    (dsbi / "data").mkdir(parents=True)
    (dsbi / "train.txt").write_text("a.jpg\n")
    (dsbi / "test.txt").write_text("")
    Image.new("RGB", (192, 96), "white").save(dsbi / "data/a.jpg")
    (dsbi / "data/a+recto.txt").write_text("0\n30 40 60 70\n30 40 50\n1 1 1 0 0 0 0 0\n1 2 1 1 0 0 0 0\n")
    (dsbi / "data/a+verso.txt").write_text("")
    run("scripts/prepare_public_annotations.py", "--angelina-dir", angelina, "--dsbi-dir", dsbi,
        "--out", root / "pages")
    return root / "pages/manifest.json"


def test_public_annotations(tmp_path):
    from debrailler_train.cell_detector_light_data import LightTileStream
    from debrailler_train.clean_light_train import _load_pages_from_manifest
    from debrailler_train.hybrid_data import Page, load_manifest_roster

    manifest = prepare(tmp_path)
    splits = json.loads(manifest.read_text())["splits"]
    assert {k: len(v) for k, v in splits.items()} == {"train": 3, "val": 1, "test": 1}
    rows, _ = load_manifest_roster(manifest)
    assert sum(Page.load(r).negative for r in rows) == 1
    _, pages = _load_pages_from_manifest(manifest)
    assert sum(len(p["targets"]["classes"]) for p in pages) == 4
    stream = LightTileStream(pages, [r["id"] for r in rows], [r["source"] for r in rows], batch_size=1)
    _, samples = stream.tiles(0)
    assert len(json.loads(samples[0])["targets_sha256"]) == 64
    Path(rows[0]["annotation"]).write_text("{}")
    with pytest.raises(ValueError, match="Changed annotation"):
        load_manifest_roster(manifest)


def test_v4_roster():
    from scripts.prepare_public_annotations import select_v4_pages

    hashes = json.loads((ROOT / "scripts/v4_public_roster.json").read_text())
    rows = [{"image_sha256": key} for key in set().union(*hashes.values())]
    train, revised = select_v4_pages(rows)
    assert (len(train), len(revised)) == (176, 182)
    assert train[:170] == revised[:170]
    assert [r["image_sha256"] for r in train] == hashes["angelina"] + hashes["dsbi_base"]
    assert [r["image_sha256"] for r in revised] == hashes["angelina"] + hashes["dsbi_revised"]
    with pytest.raises(ValueError, match="Missing v4 training image"):
        select_v4_pages(rows[1:])
    with pytest.raises(ValueError, match="Duplicate training images"):
        select_v4_pages(rows + rows[:1])


def signs_manifest(root, pages):
    image = root / "strip.png"
    Image.new("RGB", (480, 128), "grey").save(image)
    cells = [dict(x0=x, x1=x + 12, y0=40, y1=66, mask=1, class_id="1") for x in range(24, 424, 20)]
    splits = dict(clean_train_wild=["train"], clean_train_wikimedia=["wiki"], clean_train_closeup=["close"],
                  clean_train_v2_s1=["train", "wiki"], clean_val_wild=["rf"], clean_val_wikimedia=["wk"],
                  clean_val_v2_wild=["rf", "wk"], clean_val_closeup=["cu"])
    scenes = {}
    for sid in ("train", "wiki", "close", "rf", "wk", "cu"):
        seg = dict(segment_id=sid, box_native=[24, 40, 416, 66], cells_native=cells, transcript="\u2801" * len(cells))
        scenes[sid] = dict(image=str(image), width=480, height=128, segments=[seg])
    header = dict(image=str(image), crop_box=[0, 0, 480, 32])
    negatives = dict(neg_train_sign_crops=[dict(header, scene_id="train")], neg_train_public_docs=[],
                     neg_val_sign_crops=[dict(header, id="a"), dict(header, id="b", source="wikimedia_header")],
                     neg_val_wikimedia_full=[dict(image=str(image), id="c")], neg_eval_public_docs=[str(image)])
    books = [dict(page_id=r["id"], annotation=r["annotation"]) for r in json.loads(pages.read_text())["splits"]["train"]]
    manifest = root / "manifest_v2.json"
    manifest.write_text(json.dumps(dict(splits=splits, scenes=scenes, negatives=negatives, clean_book_replay=books)))
    return manifest


@pytest.mark.skipif(not RTMDET.exists() or not MNV4.exists(), reason="Requires offline RTMDet and MobileNet weights")
def test_training_cli():
    import torch

    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        pages = prepare(root)
        printed = ["-m", "debrailler_train.clean_hybrid_train"]
        small = ["--manifest", pages, "--batch", 4, "--epochs", 1, "--crop", 96, "--workers", 0, "--device", "cpu"]
        base, tail, sparse = (root / variant / "ema-001.pt" for variant in ("base", "tail", "sparse"))
        blend = root / "blend.pt"
        run(*printed, *small, "--recipe", "original", "--init", MNV4, "--lr", "3e-4", "--output", base.parent)
        run(*printed, *small, "--recipe", "revised", "--warm-start", base, "--output", tail.parent)
        run(*printed, "--average", base, tail, "--output", blend)
        run(*printed, *small, "--recipe", "sparse", "--warm-start", blend, "--output", sparse.parent)
        run("-m", "debrailler_train.clean_light_train", "--manifest", pages, "--coco-weights", RTMDET,
            "--steps", 1, "--batch-size", 1, "--workers", 1, "--device", "cpu", "--eval-split", "val",
            "--output", root / "light")
        raw = root / "light/final_raw.pt"
        raw_state = torch.load(raw, map_location="cpu", weights_only=True)
        final = torch.load(root / "light/final.pt", map_location="cpu", weights_only=True)
        assert "ema" not in raw_state and "ema" in final
        assert all(torch.equal(v, final["model"][k]) for k, v in raw_state["model"].items())
        del raw_state, final

        signs = ["--manifest", signs_manifest(root, pages), "--device", "cpu"]
        stage1 = ["-m", "debrailler_train.natural_region_train", *signs, "--imgsz", 128, "--epochs", 1,
                  "--batch-size", 2, "--copy-paste-closeup-split", "clean_train_closeup", "--metal-aug"]
        run(*stage1, "--coco-weights", RTMDET, "--out", root / "base-s1")
        run(*stage1, "--init-checkpoint", root / "base-s1/best.pt", "--out", root / "cool")
        cfg = root / "s1.json"
        run("scripts/clean_stage1_calibrate.py", root / "cool/best.pt", *signs, "--out", cfg)
        assert len(json.loads(cfg.read_text())["sweep"]) == 19
        for arm, init in (("factorized", raw), ("hybrid", sparse)):
            run("-m", "debrailler_train.natural_stage2_train", *signs, "--arm", arm, "--stage1-cfg", cfg,
                "--wikimedia-split", "clean_train_wikimedia", "--closeup-split", "clean_train_closeup",
                "--closeup-val-split", "clean_val_closeup", "--book-replay", "--strong-geom",
                *(["--v3-aug"] if arm == "factorized" else []), "--init-weights", init,
                "--epochs", 1, "--samples-per-epoch", 2, "--batch-size", 2, "--out", root / arm)
            result = json.loads((root / arm / "result.json").read_text())
            assert result["history"][0]["step"] >= 1
            assert result["mixture"] == {"wild": 0.25, "wikimedia": 0.35, "closeup": 0.15, "book": 0.25}
        run("scripts/clean_stage2_calibrate.py", *signs, "--s1-cfg", cfg, "--factorized", root / "factorized/best.pt",
            "--hybrid", root / "hybrid/best.pt", "--out", root / "s2.json")
        assert len(json.loads((root / "s2.json").read_text())["sweep"]) == 24


def test_flipped_sign_views_agree():
    """Each network sees the same dot in the original, horizontal and vertical views."""
    import numpy as np
    import torch

    from debrailler_eval.natural_decode import decode_crop_cells
    from debrailler_eval.natural_ensemble import fuse_two_arch_cells
    from debrailler_eval.natural_stage2 import predict_crop_cells_enhanced

    class FixedViews(torch.nn.Module):
        def __init__(self, predictions):
            super().__init__()
            self.output = torch.nn.Parameter(predictions, requires_grad=False)

        def forward(self, inputs):
            assert len(inputs) == len(self.output)
            return self.output

    crop = np.zeros((112, 224, 3), dtype=np.uint8)
    boxes = torch.zeros(3, 11, 1)
    boxes[:, :5, 0] = torch.tensor([320, 128, 24, 36, 0.9])
    dense = torch.full((3, 9, 40, 128), -10.0)
    for view, (bit, y, x) in enumerate([(0, 20, 64), (3, 20, 63), (2, 19, 64)]):
        boxes[view, 5 + bit, 0] = 1
        dense[view, 2, y, x] = 10
        dense[view, 3 + bit] = 10
    views = ("orig", "hflip", "vflip")
    factorized = predict_crop_cells_enhanced(FixedViews(boxes), "factorized", crop, tta_views=views)
    hybrid = predict_crop_cells_enhanced(FixedViews(dense), "hybrid", crop, tta_views=views)
    for cells in (factorized, hybrid):
        assert len(cells) == 1 and cells[0].mask == 1
        assert (cells[0].cx, cells[0].cy) == pytest.approx((112, 56), abs=4)
    text, _ = decode_crop_cells(fuse_two_arch_cells(factorized, hybrid))
    assert text == "\u2801"

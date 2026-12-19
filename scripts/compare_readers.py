"""Run local, paired comparisons. Only aggregate counts go to stdout."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageOps

from debrailler_eval.metrics import edit_distance, normalize


ROSTERS = {
    "scenes": "c514008c817a7e0a895c09e648b6d4b350e8cda47fe194960cf4f12a06765f92",
    "document": "1bfdba73c5e36a11295514d5c16aa9d4d3c932837c4e1769f49cfad43b92298d",
    "grade1": "155a17d478bf00a0c1a53c41dd022423b58cedd2152f5b093faa6b09041f7265",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected digest for {path.name}")
    return path


def check_files(paths, expected):
    h = hashlib.sha256()
    for path in sorted(paths):
        h.update(path.name.encode() + bytes.fromhex(digest(path)))
    if h.hexdigest() != expected:
        raise ValueError("Unexpected reader files")


@dataclass(frozen=True)
class Case:
    key: str
    group: str
    path: Path
    reference: str


def normalize_print(text):
    return " ".join(text.lower().split())


def freeze(cases, expected):
    rows = [(c.key, c.group, digest(c.path), c.reference) for c in cases]
    if not rows or len(set(c.key for c in cases)) != len(rows) or any(not c.reference for c in cases):
        raise ValueError("Expected distinct IDs with nonempty references")
    data = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Changed IDs, order, groups, pixels or references")
    return [row[2] for row in rows]


def compare(cases, hashes, readers, normalize_text):
    if not readers:
        raise ValueError("No readers specified")
    totals = defaultdict(lambda: defaultdict(Counter))
    for index, (case, expected) in enumerate(zip(cases, hashes, strict=True), 1):
        data = case.path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Image changed after preflight")
        with Image.open(io.BytesIO(data)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        for name, read in readers.items():
            counts = totals[case.group][name]
            counts["images"] += 1
            counts["characters"] += len(case.reference)
            try:
                prediction = normalize_text(read(image.copy(), case.group))
            except (subprocess.SubprocessError, RuntimeError) as error:
                print(f"{name} call {index} failed ({type(error).__name__})", file=sys.stderr)
                counts["failed"] += 1
                prediction = ""
            distance = edit_distance(case.reference, prediction)
            counts["edits"] += distance
            counts["exact"] += int(distance == 0)
            counts["no_read"] += int(not prediction)
            counts.setdefault("failed", 0)
        if index % 10 == 0:
            print(f"{index}/{len(cases)} paired", file=sys.stderr, flush=True)
    for group in totals.values():
        for counts in group.values():
            if counts["failed"] == counts["images"]:
                raise RuntimeError("All calls failed. Check reader setup.")
            counts["cer_pct"] = round(100 * counts["edits"] / counts["characters"], 2)
    return totals


def documents(root):
    from debrailler_data import angelina

    checked(root / "uploaded/test.txt", "aa0cfa8ad233205aca11d2c09c69d87f6a57e2c1b05767b2d1f11732d4dc950c")
    for group, rel, split in angelina.entries(root):
        if group == "uploaded" and split == "test":
            ann = angelina.load(group, rel, split, root=root.resolve())
            yield Case(ann.id, "page", root / group / rel, normalize("\n".join(ann.lines)))


def core_reader(library, settings, model):
    """Use Core's synchronous RGB tile contract and a single CPU ONNX session."""
    import ctypes as c
    import cv2
    import numpy as np

    class Result(c.Structure):
        _fields_ = [("status", c.c_int32), ("text", c.c_void_p)]

    pixels = c.POINTER(c.c_uint8)
    provider = c.CFUNCTYPE(c.c_int32, c.c_void_p, pixels, c.POINTER(c.c_float))
    lib = c.CDLL(str(library.resolve()))
    lib.db_printed_text_free.argtypes = [c.c_void_p]
    lib.db_printed_text_free.restype = None
    read = lib.db_read_printed_oriented
    read.restype = Result
    read.argtypes = [pixels, c.c_size_t, *([c.c_int32] * 5), c.c_char_p, provider, c.c_void_p, c.c_void_p]
    config = checked(settings, "505c34ac99b6095888a1fef9d89ae5d05e9a1f15825f8b3efba7ec1d87e5bef8").read_bytes()
    cv2.setNumThreads(3)
    net = cv2.dnn.readNetFromONNX(str(model))
    # The OpenCV 5 graph engine defaults to CPU and may warn that it ignores explicit targets.
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    @provider
    def predict(_, rgb, output):
        try:
            tile = np.ctypeslib.as_array(rgb, shape=(1024, 1024, 3))
            net.setInput(tile.transpose(2, 0, 1)[None].astype(np.float32) / 255, "rgb")
            maps = net.forward("probabilities")
            if maps.shape != (1, 9, 256, 256):
                return 1
            np.ctypeslib.as_array(output, shape=maps.shape)[:] = maps
            return 0
        except Exception as error:
            # Exceptions must never propagate through a C callback.
            print(f"Tile provider failed ({type(error).__name__})", file=sys.stderr)
            return 1

    def core(image, group):
        rgba = np.asarray(image.convert("RGBA"))
        result = read(rgba.ctypes.data_as(pixels), rgba.size, *image.size, 0, 0, -1, config, predict, None, None)
        try:
            if result.status or not result.text:
                raise RuntimeError("Core read failed")
            page = json.loads(c.string_at(result.text))
            if page["orientationRetried"]:
                print("Internal orientation retry", file=sys.stderr)
            return "\n".join(page["lines"])
        finally:
            lib.db_printed_text_free(result.text)

    return core


def document_readers(args):
    model = checked(args.onnx, "706056f5301763fa6a493074f62414b1112cd8e65b1023c945516cf137b03cd2")
    check_files((args.js / "src").glob("*.js"), "e45dae658850355f9fa8a125a189bbe45515dad989e10e4e6fe5e5f623da1764")
    checked(args.js / "package-lock.json", "50d0c39f8519195ea39e32a67194f176478a9e8715f113072bbf360c65fa44f8")
    checked(args.models / "cell_detector.onnx", "9fa711051889fb4a5cc0bda53c99c29a39a87b8f9c6c18e4719e6f6e2c66038c")
    checked(args.models / "cell_classifier.onnx", "59bac1eb583c2a580db801f12ea9fa97d0d1f4c9182bb48589a17be6a48fb9db")

    core = core_reader(args.core, args.settings, model)

    def brailletools(image, group):
        adapter = Path(__file__).with_name("brailletools.mjs")
        return subprocess.run(
            ["node", adapter, args.js, args.models, str(image.width), str(image.height)],
            input=image.tobytes(), check=True, capture_output=True, timeout=90,
        ).stdout.decode()

    return {"Debrailler v4-Clean": core, "brailletools": brailletools}


def grade1_strips(root):
    labels = checked(root / "labels.jsonl", "b32f4cd78207be668cff3d075bd4613b2acfe0dc396863734b5a0a2453888ab6")
    for row in map(json.loads, labels.read_text(encoding="utf-8").splitlines()):
        if str(row["grade"]) == "1":
            yield Case(str(row["id"]), "1", root / row["image_path"], normalize_print(row["ground_truth"]))


def translator(library, tables):
    import ctypes as c

    lib = c.CDLL(str(library.resolve()))
    lib.lou_version.restype = c.c_char_p
    if lib.lou_charSize() != 4 or lib.lou_version() != b"3.39.0":
        raise ValueError("Expected UCS-4 Liblouis 3.39.0")
    check_files(tables.glob("*.*"), "b7d9ee1458458b8a7fd6baea243539fa7dfb44dcb6cd02b5de63e37ef352671b")
    wide, length = c.POINTER(c.c_uint32), c.POINTER(c.c_int)
    back = lib.lou_backTranslateString
    back.argtypes = [c.c_char_p, wide, length, wide, length, c.c_void_p, c.c_void_p, c.c_int]

    def translate(text):
        table = tables / "en-ueb-g1.ctb"
        lines = []
        for line in normalize(text).splitlines():
            n = len(line)
            cells = (c.c_uint32 * n)(*map(ord, line.replace(" ", "\u2800")))
            output = (c.c_uint32 * (32 * (n + 1)))()
            used, size = c.c_int(n), c.c_int(len(output))
            # dotsIO | ucBrl, matching the iOS translator.
            ok = back(bytes(table.resolve()), cells, c.byref(used), output, c.byref(size), None, None, 4 | 64)
            if not ok or used.value != n or not 0 <= size.value < len(output):
                raise RuntimeError("Incomplete UEB back-translation")
            lines.append("".join(map(chr, output[:size.value])))
        return "\n".join(lines)

    return translate


def raw_signs(checkpoints):
    from dataclasses import replace

    import numpy as np
    import torch

    from debrailler_data.reader_settings import NATURAL_SCENE
    from debrailler_eval import natural_region as region
    from debrailler_eval.natural_decode import decode_scene_crops
    from debrailler_eval.natural_ensemble import fuse_two_arch_cells
    from debrailler_eval.natural_stage2 import predict_crop_cells_enhanced
    from debrailler_train.natural_stage2_train import make_stage2_model

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    settings = NATURAL_SCENE
    settings_path = Path(__file__).resolve().parents[1] / "debrailler_data/reader-settings.json"
    checked(settings_path, "ba8cf39d7c0714fb83197361d5a5a168c050840d29cb60d677b87869ce5e54cf")
    paths = {
        "stage1": "stage1/s1_rtmdet_s_960_cool/best.pt",
        "factorized": "stage2/clean_factorized_rtmdet/best.pt",
        "hybrid": "stage2/clean_hybrid/best.pt",
    }
    models = {}
    for name, path in paths.items():
        weights = checked(checkpoints / path, getattr(settings.models, name + "_checkpoint_sha256"))
        if name == "stage1":
            model = region.make_region_model(device="cuda", checkpoint=weights)
        else:
            model = make_stage2_model(name, device="cuda", checkpoint=weights)
        models[name] = model.eval()

    def arm(name, crop):
        s = settings.stage2
        return predict_crop_cells_enhanced(
            models[name], name, crop, conf_thr=getattr(s, name + "_cand_thr"), iou_thr=s.nms_iou_thr,
            tta_views=("orig", "hflip", "vflip"), view_conf_margin=s.tta_view_conf_margin, tile_wide=True,
            tile_aspect_thr=getattr(s, name + "_tile_aspect_thr"),
            tile_window_aspect=getattr(s, name + "_tile_window_aspect"), tile_overlap=s.tile_overlap,
        )

    @torch.inference_mode()
    def signs(image, _group):
        rgb = np.asarray(image)
        regions = region.predict_regions_multiscale(models["stage1"], rgb)
        boxes = region.complete_dense_paragraph_boxes(region.merge_fragment_boxes(regions))
        is_fallback = not boxes
        jobs = []
        if is_fallback:
            cells = fuse_two_arch_cells(arm("factorized", rgb), arm("hybrid", rgb))
            jobs.append(((0, 0, image.width, image.height), cells))
        else:
            for box in boxes:
                x, y, right, bottom = region.pad_region_box(box, *image.size)
                crop = rgb[y:bottom, x:right]
                cells = fuse_two_arch_cells(arm("factorized", crop), arm("hybrid", crop))
                shifted = [replace(p, x0=p.x0 + x, y0=p.y0 + y, x1=p.x1 + x, y1=p.y1 + y) for p in cells]
                jobs.append(((x, y, right, bottom), shifted))
        text, kept = decode_scene_crops(
            jobs, singleton_thr=settings.decode.singleton_thr, space_gap_factor=settings.decode.space_gap_factor,
            refine_columns=True, derotate=True, merge_adjacent_regions=True,
        )
        if is_fallback and len(kept) < 2:
            return ""
        return text

    return signs


def grade1_readers(args):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    raw = raw_signs(args.checkpoints)
    translate = translator(args.liblouis, args.tables)

    def signs(image, grade):
        return translate(raw(image, grade))

    files = ("chat_template.jinja", "config.json", "generation_config.json", "model.safetensors",
             "processor_config.json", "tokenizer.json", "tokenizer_config.json")
    check_files((args.qwen / f for f in files), "101c3fd7940b1bfd493e9208bf9410fecbf437a60c6564a55693520531ba329a")
    processor = AutoProcessor.from_pretrained(args.qwen, local_files_only=True)
    qwen = AutoModelForImageTextToText.from_pretrained(
        args.qwen, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
    ).to("cuda").eval()
    message = [{"type": "image"}, {"type": "text", "text": "Transcribe the Braille characters shown in this image."}]
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True,
    )

    @torch.inference_mode()
    def brailleqwen(image, _grade):
        inputs = processor(text=[prompt], images=[[image]], return_tensors="pt").to("cuda")
        tokens = qwen.generate(**inputs, max_new_tokens=256, do_sample=False)
        answer = tokens[0, inputs["input_ids"].shape[1]:]
        if len(answer) == 256:
            print("Generation reached 256 tokens", file=sys.stderr)
        return processor.tokenizer.decode(answer, skip_special_tokens=True)

    return {"Debrailler v4-Clean": signs, "BrailleQwen-2B": brailleqwen}


def scenes(root):
    from debrailler_eval.natural_decode import ground_truth_scene_transcript

    manifest = checked(root / "data/natural-scene-poc/manifest.json",
                       "0e01e028955249f1babc3862cf828b1d777f97f12ed43131ecc5294f9bb27e85")
    data = json.loads(manifest.read_text())
    for key in data["splits"]["nscr_test"]:
        scene = data["scenes"][key]
        text = ground_truth_scene_transcript(scene)
        yield Case(str(key), "scene", root / scene["image"], normalize(text))


def scene_readers(args):
    return {"Debrailler v4-Clean": raw_signs(args.checkpoints)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    doc = tasks.add_parser("document", help="AngelinaDataset uploaded test photos")
    for name in ("data", "core", "settings", "onnx", "js", "models"):
        doc.add_argument("--" + name, type=Path, required=True)
    doc.set_defaults(load=documents, readers=document_readers, normalize=normalize)
    sign = tasks.add_parser("grade1", help="Supplementary BrailleBench Grade 1 English text only (CUDA)")
    for name in ("data", "checkpoints", "liblouis", "tables", "qwen"):
        sign.add_argument("--" + name, type=Path, required=True)
    sign.set_defaults(load=grade1_strips, readers=grade1_readers, normalize=normalize_print)
    raw = tasks.add_parser("scenes", help="NSCR test scenes, v4 only (local research manifest, CUDA)")
    raw.add_argument("--data", type=Path, required=True)
    raw.add_argument("--checkpoints", type=Path, required=True)
    raw.set_defaults(load=scenes, readers=scene_readers, normalize=normalize)
    args = parser.parse_args()
    cases = list(args.load(args.data))
    hashes = freeze(cases, ROSTERS[args.task])
    result = compare(cases, hashes, args.readers(args), args.normalize)
    print(json.dumps({"roster_sha256": ROSTERS[args.task], "results": result}, indent=2))


if __name__ == "__main__":
    main()

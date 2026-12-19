"""Run the paired 36-scene NSCR Grade-1 English comparison on shared Stage-1 crops."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps

from debrailler_eval.metrics import edit_distance, normalize
from scripts.compare_readers import check_files, checked, digest, normalize_print, translator

# All 36 clean full-scene uncontracted English & numeric scenes in nscr_test (36 distinct groups).
SCENE_IDS = (
    "2", "25", "34", "40", "57", "75", "82", "104", "106", "115", "137", "158",
    "166", "226", "231", "233", "238", "239", "272", "301", "303", "316", "317",
    "330", "334", "348", "391", "392", "393", "395", "434", "438", "477", "496",
    "507", "530",
)
ROSTER_SHA256 = "be443a673294cd43e9c0646ed116fb5cba820ad45aa4a593a3761cd9593fb872"


def sort_boxes_reading_order(boxes):
    """Order padded Stage-1 crops top-to-bottom, grouping overlapping rows left-to-right."""
    if len(boxes) <= 1:
        return list(boxes)
    order = sorted(boxes, key=lambda b: (b[1] + b[3]) / 2.0)
    rows = []
    for box in order:
        placed = False
        for row in rows:
            ry0 = min(item[1] for item in row)
            ry1 = max(item[3] for item in row)
            overlap = max(0, min(ry1, box[3]) - max(ry0, box[1]))
            min_h = max(1, min(ry1 - ry0, box[3] - box[1]))
            if overlap / min_h >= 0.4:
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])
    ordered = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda b: b[0]))
    return ordered


def freeze_english_scenes(root, translate):
    from debrailler_eval.natural_decode import ground_truth_scene_transcript

    manifest_path = checked(
        root / "data/natural-scene-poc/manifest.json",
        "0e01e028955249f1babc3862cf828b1d777f97f12ed43131ecc5294f9bb27e85",
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = []
    rows = []
    for sid in SCENE_IDS:
        scene = manifest["scenes"][sid]
        path = root / scene["image"]
        ref = normalize_print(translate(normalize(ground_truth_scene_transcript(scene))))
        group = str(scene.get("group", sid))
        file_sha = digest(path)
        rows.append((sid, group, file_sha, ref))
        cases.append((sid, path, file_sha, ref))
    actual = hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    if actual != ROSTER_SHA256:
        raise ValueError(f"Changed 36-scene English roster digest: {actual}")
    return cases


def main():
    import numpy as np
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from debrailler_data.reader_settings import NATURAL_SCENE
    from debrailler_eval import natural_region as region
    from debrailler_eval.natural_decode import decode_scene_crops
    from debrailler_eval.natural_ensemble import fuse_two_arch_cells
    from debrailler_eval.natural_stage2 import predict_crop_cells_enhanced
    from debrailler_train.natural_stage2_train import make_stage2_model

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoints", "liblouis", "tables", "qwen"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    settings = NATURAL_SCENE
    checked(
        Path(__file__).resolve().parents[1] / "debrailler_data/reader-settings.json",
        "ba8cf39d7c0714fb83197361d5a5a168c050840d29cb60d677b87869ce5e54cf",
    )
    translate = translator(args.liblouis, args.tables)
    cases = freeze_english_scenes(args.data, translate)

    s1 = region.make_region_model(
        device="cuda",
        checkpoint=checked(args.checkpoints / "stage1/s1_rtmdet_s_960_cool/best.pt", settings.models.stage1_checkpoint_sha256),
    ).eval()
    fact = make_stage2_model(
        "factorized",
        device="cuda",
        checkpoint=checked(args.checkpoints / "stage2/clean_factorized_rtmdet/best.pt", settings.models.factorized_checkpoint_sha256),
    ).eval()
    hyb = make_stage2_model(
        "hybrid",
        device="cuda",
        checkpoint=checked(args.checkpoints / "stage2/clean_hybrid/best.pt", settings.models.hybrid_checkpoint_sha256),
    ).eval()

    qwen_files = (
        "chat_template.jinja", "config.json", "generation_config.json", "model.safetensors",
        "processor_config.json", "tokenizer.json", "tokenizer_config.json",
    )
    check_files((args.qwen / f for f in qwen_files), "101c3fd7940b1bfd493e9208bf9410fecbf437a60c6564a55693520531ba329a")
    processor = AutoProcessor.from_pretrained(args.qwen, local_files_only=True)
    qwen = AutoModelForImageTextToText.from_pretrained(
        args.qwen, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
    ).to("cuda").eval()
    message = [{"type": "image"}, {"type": "text", "text": "Transcribe the Braille characters shown in this image."}]
    prompt = processor.apply_chat_template([{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True)

    def arm(model, name, crop):
        s = settings.stage2
        return predict_crop_cells_enhanced(
            model, name, crop, conf_thr=getattr(s, name + "_cand_thr"), iou_thr=s.nms_iou_thr,
            tta_views=("orig", "hflip", "vflip"), view_conf_margin=s.tta_view_conf_margin, tile_wide=True,
            tile_aspect_thr=getattr(s, name + "_tile_aspect_thr"),
            tile_window_aspect=getattr(s, name + "_tile_window_aspect"), tile_overlap=s.tile_overlap,
        )

    totals = {
        "Debrailler v4-Clean": dict(images=0, characters=0, edits=0, exact=0, no_read=0, failed=0),
        "Stage 1 + BrailleQwen-2B": dict(images=0, characters=0, edits=0, exact=0, no_read=0, failed=0),
    }
    with torch.inference_mode():
        for sid, path, expected_sha, ref in cases:
            if digest(path) != expected_sha:
                raise ValueError(f"Image changed after preflight: {sid}")
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            rgb = np.asarray(image)
            fh, fw = rgb.shape[:2]
            regs = region.predict_regions_multiscale(s1, rgb)
            boxes = region.complete_dense_paragraph_boxes(region.merge_fragment_boxes(regs))
            padded_boxes = sort_boxes_reading_order([region.pad_region_box(b, fw, fh) for b in boxes])

            jobs = []
            qwen_parts = []
            for x0, y0, x1, y1 in padded_boxes:
                crop = rgb[y0:y1, x0:x1]
                cells = fuse_two_arch_cells(arm(fact, "factorized", crop), arm(hyb, "hybrid", crop))
                shifted = [replace(p, x0=p.x0 + x0, y0=p.y0 + y0, x1=p.x1 + x0, y1=p.y1 + y0) for p in cells]
                jobs.append(((x0, y0, x1, y1), shifted))
                inputs = processor(text=[prompt], images=[[Image.fromarray(crop)]], return_tensors="pt").to("cuda")
                tokens = qwen.generate(**inputs, max_new_tokens=256, do_sample=False)
                answer = tokens[0, inputs["input_ids"].shape[1]:]
                qwen_parts.append(processor.tokenizer.decode(answer, skip_special_tokens=True))

            if jobs:
                raw_text, _ = decode_scene_crops(
                    jobs, singleton_thr=settings.decode.singleton_thr,
                    space_gap_factor=settings.decode.space_gap_factor,
                    refine_columns=True, derotate=True, merge_adjacent_regions=True,
                )
                deb_pred = normalize_print(translate(raw_text))
            else:
                deb_pred = ""
            qw_pred = normalize_print(" ".join(qwen_parts))

            for label, pred in (("Debrailler v4-Clean", deb_pred), ("Stage 1 + BrailleQwen-2B", qw_pred)):
                row = totals[label]
                dist = edit_distance(ref, pred)
                row["images"] += 1
                row["characters"] += len(ref)
                row["edits"] += dist
                row["exact"] += int(dist == 0)
                row["no_read"] += int(not pred)

    for row in totals.values():
        row["cer_pct"] = round(100 * row["edits"] / row["characters"], 2)
    print(json.dumps({"roster_sha256": ROSTER_SHA256, "results": totals}, indent=2))


if __name__ == "__main__":
    main()

"""Validation data shared by both Signs calibrators and the Stage 2 trainer."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from debrailler_data.annotation import ROOT, load_image
from debrailler_data.braille_cells import CellBox, cells_to_lines
from debrailler_eval.natural_decode import ground_truth_scene_transcript
from debrailler_eval.natural_region import pad_region_box


def closeup_strips(manifest: dict, split: str, *, wide: bool = False):
    """Use up to two segments per image. Keep cells with at least 70% of their area visible."""
    min_cells, max_window_cells = (18, 34) if wide else (3, 12)
    out: list[tuple[str, np.ndarray, list[dict], str]] = []
    for sid in manifest["splits"][split]:
        sc = manifest["scenes"][sid]
        rgb = np.asarray(load_image(ROOT / sc["image"], "RGB"))
        im_h, im_w = rgb.shape[:2]
        for seg in sc["segments"][:2]:
            raw_cells = sorted(seg.get("cells_native") or [], key=lambda c: c["x0"])
            if len(raw_cells) < min_cells:
                continue
            sub = raw_cells[:max_window_cells]
            bx0 = min(c["x0"] for c in sub)
            by0 = min(c["y0"] for c in sub)
            bx1 = max(c["x1"] for c in sub)
            by1 = max(c["y1"] for c in sub)
            if wide and (bx1 - bx0) / max(1.0, by1 - by0) < 6.0:
                continue
            bh = max(4.0, by1 - by0)
            cx0 = max(0, int(math.floor(bx0 - 0.25 * bh)))
            cy0 = max(0, int(math.floor(by0 - 0.22 * bh)))
            cx1 = min(im_w, int(math.ceil(bx1 + 0.25 * bh)))
            cy1 = min(im_h, int(math.ceil(by1 + 0.22 * bh)))
            crop = rgb[cy0:cy1, cx0:cx1].copy()
            # Keep all GT cells in the scene inside this crop (shifted to crop coords)
            gt_in_crop: list[dict] = []
            cboxes: list[CellBox] = []
            for s2 in sc["segments"]:
                for c in s2.get("cells_native") or []:
                    nx0, ny0, nx1, ny1 = c["x0"] - cx0, c["y0"] - cy0, c["x1"] - cx0, c["y1"] - cy0
                    oa = max(1.0, (c["x1"] - c["x0"]) * (c["y1"] - c["y0"]))
                    vx0, vy0 = max(0.0, nx0), max(0.0, ny0)
                    vx1, vy1 = min(float(crop.shape[1]), nx1), min(float(crop.shape[0]), ny1)
                    if max(0.0, vx1 - vx0) * max(0.0, vy1 - vy0) / oa >= 0.70:
                        gt_in_crop.append(
                            {
                                "x0": vx0,
                                "y0": vy0,
                                "x1": vx1,
                                "y1": vy1,
                                "mask": int(c["mask"]),
                                "class_id": str(c.get("class_id", "")),
                            }
                        )
                        cboxes.append(CellBox(vx0, vy0, vx1, vy1, str(c.get("class_id", "")), int(c["mask"])))
            if not cboxes:
                continue
            ref_txt = "\n".join(cells_to_lines(cboxes))
            out.append((seg["segment_id"], crop, gt_in_crop, ref_txt))
    return out


def long_strips(manifest: dict):
    """Wide Wikimedia segments and the first 34 cells of long close-up lines."""
    out = []
    seen = set()
    for sid in manifest["splits"]["clean_val_wikimedia"]:
        scene = manifest["scenes"][sid]
        rgb = np.asarray(load_image(ROOT / scene["image"], "RGB"))
        for seg in scene["segments"]:
            x0, y0, x1, y1 = seg["box_native"]
            if len(seg["cells_native"]) < 18 or (x1 - x0) / max(1.0, y1 - y0) < 6.0:
                continue
            l, t, r, b = pad_region_box(tuple(seg["box_native"]), rgb.shape[1], rgb.shape[0])
            out.append((rgb[t:b, l:r].copy(), seg["transcript"]))
            seen.add(seg["segment_id"])
    for sid, crop, _, text in closeup_strips(manifest, "clean_val_closeup", wide=True):
        if sid not in seen:
            out.append((crop, text))
    return out


class CleanValBundle:
    """The sign cohort excludes the notebook present in the 35-scene validation split."""

    def __init__(self, manifest_path: Path, *, include_strips: bool = False):
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.val_ids: list[str] = list(self.manifest["splits"]["clean_val_v2_wild"])
        self.rf18_ids: list[str] = [s for s in self.manifest["splits"]["clean_val_wild"] if s != "wild_BRA432_jpg"]
        self.wk16_ids: list[str] = list(self.manifest["splits"]["clean_val_wikimedia"])
        self.manifest["splits"]["_val_rf18"] = self.rf18_ids
        self.manifest["splits"]["_val_34signs"] = self.rf18_ids + self.wk16_ids

        self.val_images: dict[str, np.ndarray] = {
            sid: np.asarray(load_image(ROOT / self.manifest["scenes"][sid]["image"], "RGB"))
            for sid in self.val_ids
        }
        if not self.rf18_ids or not self.wk16_ids or not set(self.rf18_ids + self.wk16_ids) <= set(self.val_ids):
            raise ValueError("Both sign validation cohorts must be present in clean_val_v2_wild")
        if include_strips:
            for sid in self.rf18_ids + self.wk16_ids:
                if not ground_truth_scene_transcript(self.manifest["scenes"][sid]):
                    raise ValueError(f"Missing labeled transcript for validation scene {sid}")
            self.closeup_strips = closeup_strips(self.manifest, "clean_val_closeup")
            self.long_strips = long_strips(self.manifest)
            if not self.closeup_strips or not self.long_strips:
                raise ValueError("Stage 2 calibration requires close-up and long validation strips")

        # Clean val negatives (43 total: 18 RF headers, 15 Wiki headers, 4 Wiki N full, 6 public docs)
        self.neg_rf: dict[str, np.ndarray] = {}
        self.neg_wk_h: dict[str, np.ndarray] = {}
        for it in self.manifest["negatives"]["neg_val_sign_crops"]:
            rgb = np.asarray(load_image(ROOT / it["image"], "RGB"))
            x0, y0, x1, y1 = it["crop_box"]
            crop = rgb[y0:y1, x0:x1].copy()
            if it.get("source") == "wikimedia_header":
                self.neg_wk_h[it["id"]] = crop
            else:
                self.neg_rf[it["id"]] = crop
        self.neg_wk_n: dict[str, np.ndarray] = {
            it["id"]: np.asarray(load_image(ROOT / it["image"], "RGB"))
            for it in self.manifest["negatives"].get("neg_val_wikimedia_full", [])
        }
        self.neg_doc: dict[str, np.ndarray] = {
            rel: np.asarray(load_image(ROOT / rel, "RGB"))
            for rel in self.manifest["negatives"]["neg_eval_public_docs"]
        }
        if not all((self.neg_rf, self.neg_wk_h, self.neg_wk_n, self.neg_doc)):
            raise ValueError("Calibration requires both header pools, Wikimedia negatives and public documents")

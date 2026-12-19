# Research Notes & `v4-Clean` Benchmark Results

Debrailler reads six-dot Braille from photographs using two specialized pipelines:

- **Document (`printed`)**: Dense stride-4 probability maps (`recto`, `verso`, `center`, dots 1–6) decoded by `debrailler-core`'s native C++/Rust pitch, relief, and lattice stages.
- **Signs (`stage1` + `factorized` + `hybrid`)**: Region detection followed by a two-architecture cell-reading ensemble decoded in `debrailler-ios`.

## Clean-Room Architecture Findings

Replacing the historical Ultralytics YOLO11s models with Apache-2.0 backbones revealed one dominant architectural factor for tactile Braille: **overlapping `3×3` stems + `5×5` depthwise convolutions beat `2×2` non-overlapping `Focus` stems everywhere**.

- **YOLOX `Focus` aliasing:** `CleanYOLOX-s` (`CSPDarknet-s`) uses a `2×2` non-overlapping space-to-depth stem that blurs 4 px Braille dots, limiting Stage-1 recall and fine paper-Braille accuracy.
- **`MobileNetV4-Conv-Medium` (`printed` & `hybrid`):** Overlapping `3×3` stem + Universal Inverted Bottleneck (`5×5`/`3×3` depthwise convs), pure `Conv + BN + ReLU/SiLU`, `15.06 MiB` FP16. Beats YOLO11s on every public Document cohort while maintaining 2-architecture ensemble diversity with `CleanRTMDetS`.
- **`CleanRTMDetS` (`stage1` & `factorized`):** Apache-2.0 OpenMMLab `CSPNeXt-s` + `CSPNeXtPAFPN` + decoupled SepBN head with overlapping `3×3` stem and `5×5` depthwise separable convs (`19.35 MiB` FP16). Pretraining `CleanRTMDetS(nc=63)` (`light-v2-rtmdet`) dropped public dev `p16` CER 5× vs `CleanYOLOX-s` (`0.68%` vs `3.44%`).

## `v4-Clean` Evaluation Scorecard

All thresholds were selected strictly on `clean_val` / public controls with zero peeking at locked test suites.

### Document Reader (`printed`)

| Cohort | Historical YOLO11s | `v4-Clean` (`MNV4-Conv-M`) |
| --- | ---: | ---: |
| Public dev (34 pages) | `61` edits (`0.17%` med / `2.09%` P90) | **`58` edits (`0.07%` med / `1.51%` P90)** |
| Public reg (53 pages) | `71` edits (`0.00%` med / `0.98%` P90) | **`68` edits (`0.00%` med / `0.80%` P90)** |
| DSBI subset (4 pages) | `16` edits (`4/4 ≤ 2%`) | **`15` edits (`4/4 ≤ 2%`)** |
| Public negatives (6 pages) | `0` insertions | **`0` insertions** |
| Reviewed private (32 pages) | `0.75%` med / `5.48%` P90 (`1.40%` grp med) | **`0.86%` med / `5.95%` P90 (`1.03%` grp med)** |
| Reviewed guided (10 pages) | `0.00%` med / `2.32%` P90 | **`0.00%` med / `2.82%` P90 (`7/10` exact)** |

### Natural-Scene Signs (`stage1` + `factorized` + `hybrid`)

| Benchmark | Historical `v3.5` (YOLO11s) | `v4-Clean` (Zero Ultralytics) |
| --- | ---: | ---: |
| `clean_val` (`s34_cov` / `e2e_34` / `cu215` / `neg`) | `90.64%` / `18.77%` / `7.49%` / `0/0/1/0` | **`93.03%` / `17.24%` / `6.02%` / `0/0/0/0`** |
| Locked `nscr_test` (112) Oracle | `7.90%` (`78` edits) | **`6.28%` (`62` edits, `−1.62 pp`)** |
| Locked `nscr_test` (112) E2E | `0.0%` med / `14.18%` pool | **`0.0%` med / `13.01%` pool (`−1.17 pp`)** |
| Locked `NSCR` (546) Oracle | `8.27%` (`427` edits) | **`6.93%` (`358` edits, `−1.34 pp`)** |
| Locked `NSCR` (546) E2E | `0.0%` med / `13.88%` pool (`307` exact) | **`0.0%` med / `14.30%` pool (`313` exact)** |
| Locked `BrailleBench` Grade 1 (215, with retry) | `13.34%` | **`12.26%` (`−1.08 pp`)** |
| Locked `RU+ZH` (320) 63-pattern matched / GT | `96.16%` / `93.92%` (`1` pattern `<70%`) | **`97.16%` / `95.24%` (`0` patterns `<70%`)** |
| Specificity (clean sign headers / negative docs) | `1/56` / `0/6` | **`1/56` / `0/6`** |

## Credits

- [AngelinaDataset](https://github.com/IlyaOvodov/AngelinaDataset) (CC-BY-4.0) and [DSBI](https://github.com/yeluo1994/DSBI) for Document training and public controls.
- [BrailleBench](https://arxiv.org/abs/2610.36195) and [NSCR](https://doi.org/10.57760/sciencedb.j00188.00007) used strictly as held-out evaluation benchmarks (never trained on, never redistributed).

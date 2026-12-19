# What changed in v4-Clean

The printed reader predicts front dots, back dents, cell centers and six dot probabilities at quarter resolution. The native Document reader turns those maps into lines. Signs uses RTMDet-s to find regions and cells, then combines the cell predictions with a MobileNetV4 reader using weighted log odds.

Both backbones use overlapping convolutions early in the network. Small dots were a concern with the previous space-to-depth stem. In the 63-class pretraining experiment, RTMDet-s reached 0.68% pooled character error at a normalized 16-pixel dot pitch, versus 3.44% for YOLOX-s. Several parts of the models changed at once, so this comparison cannot isolate the stem’s effect.

## Document

Character error rate (CER) counts edits per reference character. Lower is better. Median and 90th percentile describe individual positive pages. The development set includes six negatives, reported separately. The four DSBI scans are part of the regression set.

| Cohort | Previous YOLO11s | v4-Clean |
| --- | --- | --- |
| Development, 34 pages | 61 edits · 0.17% median · 2.09% P90 | 58 edits · 0.07% median · 1.51% P90 |
| Regression, 53 pages | 71 edits · 0% median · 0.98% P90 | 68 edits · 0% median · 0.80% P90 |
| DSBI subset, 4 scans | 16 edits | 15 edits |
| Negative pages, 6 | 0 insertions | 0 insertions |
| Private, 32 pages | 0.75% median · 5.48% P90 | 0.86% median · 5.95% P90 |
| Guided repeats, 10 | 0% median · 2.32% P90 | 0% median · 2.82% P90 |

The new reader made fewer edits on both public sets. Private page error rose slightly, and 7 of the 10 guided reads were exact. These are historical replay results for the sparse epoch 128 checkpoint. Its SHA-256 is `f8a56bcd0d4ef5892cea808b06db75bd57ed46a41b12826dbd4ba98b1c42d057`. The private images, references, native reader and frozen evaluation rosters are outside this checkout.

## Signs

The [training recipe](TRAINING.md) calibrates on 34 signs, 105 Wikimedia regions, 215 close-up strips, 99 long strips and 43 negatives. Those views overlap. Stage 1 covered 93.03% of labeled cells on the signs. The ensemble measured 17.24% pooled CER on the signs, 6.02% on close-ups and 10.67% on long strips, with no text on the 43 negatives.

The following results come from the separate final evaluation. Oracle runs use annotated regions. End-to-end runs use detected regions. Pooled CER divides total edits by total reference length.

| Evaluation | v3.5 | v4-Clean |
| --- | ---: | ---: |
| NSCR test, 112 scenes · oracle CER | 7.90% | 6.28% |
| NSCR test · end-to-end CER | 14.18% | 13.01% |
| NSCR full, 546 scenes · oracle CER | 8.27% | 6.93% |
| NSCR full · end-to-end CER | 13.88% | 14.30% |
| BrailleBench Grade 1, 215 strips · CER with retry | 13.34% | 12.26% |
| Russian and Chinese, 320 strips · exact cells among matches | 96.16% | 97.16% |
| Exact cells among all labeled cells | 93.92% | 95.24% |
| Nonempty reads on sign headers / negative pages | 1/56 · 0/6 | 1/56 · 0/6 |

The full NSCR run produced more exact scenes (313 versus 307) but more errors overall. Its 546 scenes include the test subset. BrailleBench retry reads the whole strip when Stage 1 finds no region. Without retry, CER was 15.16%. The multilingual sample contained 62 of the 63 nonblank patterns.

[NSCR](https://doi.org/10.57760/sciencedb.j00188.00007) and [BrailleBench](https://arxiv.org/abs/2610.36195) were evaluation inputs. The benchmark data and locked evaluation harness are separate from the calibration scripts. These tables summarize recorded runs.

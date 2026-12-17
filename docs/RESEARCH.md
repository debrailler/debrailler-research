# Research notes

Debrailler reads six-dot Braille from photographs. **Document** reads a page
or book as a page: dot pitch, line order and the front and back faces matter.
**Signs** finds regions in a scene, then reads each crop. Missing a crop can
lose an entire line or sign. Both paths produce Unicode Braille; translation
to print is a separate step. This note summarizes historical evidence from
revision fb3a076, not the results of a new public run.

## Document: from dot candidates to pages

The early detector and fully convolutional reader produced local cell or dot
evidence. The first global lattice discarded colliding peaks and worsened the
private-photo median/P90, even as it reduced public negative insertions.
Later decoders repaired ownership and retained the global grid when local
spacing was ambiguous. Perspective correction helped on the guided stills
but hurt some automatically accepted ordinary photos. A short scale search
based on sheet width failed on a small sheet; correcting the outline did not
guarantee the right physical pitch.

The Phase 4 hybrid combined observed centers and dot maps. Sparse-site
training and explicit front/back evidence reduced the empty-page tail.
Phase 5 kept the original sparse-sites checkpoint and changed decoding:
light-direction selection, local binding correction, duplicate suppression
and reading order. Matched synthetic book fine-tuning did not replace those
weights. On 129 inputs, the 5% challenger made 423 edits versus the baseline's
374 with the same decoder and original references. Every tested 10% variant
emitted Braille on one ordinary-print control. The real-only fine-tune also
regressed on public controls; the study does not isolate a general harm
from synthetic data.

On the revised references, **the same stored baseline output** scored
282/48,214 instead of 374/48,202. Predictions flagged disagreements for a
single review. Accepted corrections were checked against visible dots, spacing
and available repeat views. This was prediction-informed rescoring, not
independent transcription or a model improvement. The 32 private photos
covered 19 groups; their per-photo median was 0.75% and P90 was 5.48%. All six
printed-book photos were above 2%. The ten guided stills were repeats from four
of those groups, not ten independent new trials. The 34 development inputs (including
six confirmed negatives) and 53 regression inputs are separate cohorts.
The six negatives stayed blank in that replay. These are aggregate
development observations; their inputs and transcripts are not included here.

## Capture, orientation and the port

Top lighting and a complete outline helped on known sheets. Opposite and
radial lighting can make indentations resemble raised dots. The reader
checks the physical pattern and side evidence rather than treating a
confidence score as correctness. Multiple frames were not a clear general
gain: one stationary clip had eight of ten reads with at most one edit,
and two with 50 and 52. Frames from one attempt are not independent samples.

Document Auto compares the supplied orientation with a half-turn only when
the first result is weak. It recovered the original transcript on all
123 positive inverted prepared rasters; the six negatives stayed blank.
Sideways reads are a separate failure case and need manual orientation.
This was a development replay, not an estimate of live-camera success.
The app has paths for an automatic frame or a manual still and can reopen
review on the same image. The final capture, rotation, retry and accessibility
behavior still needs its own signed-device pass.

The Document iOS path uses Swift/Apple image preparation, the existing
HybridBraille Core ML package, and C++/Rust decoding. The Linux native
port matched 129 prepared transcripts and 87 overlapping public controls
with the same FP32 PyTorch tile producer. It did not run Core ML or Vision.
An earlier signed iPhone 15 Pro build reduced automatic regression edits
from 97 to 68, concentrated on two views of one sheet; development stayed
at 75, above its gate of 63. That was a replay, not a camera or new-build
qualification. The historical Rust/tract example uses an older reader;
no current standalone CPU model is qualified in this snapshot.

## Signs: regions, cell recognition and negatives

A restricted [NSCR prototype](https://doi.org/10.57760/sciencedb.j00188.00007)
served as a separate research arm. A later path trained using other data,
including reviewed Commons labels. The restricted assistant was used for
draft labeling suggestions, not as the initialization or image source for
the selected later models. Do not equate that training history with
redistribution clearance for the weights, images or historical drafts.

The selected v3.5 recipe uses a v2 region detector, a v3 factorized
cell reader and a v2 hybrid verifier. It uses three separate FP16 Core ML
packages and Swift decoding; the v3.5 decoder changes did not retrain the
checkpoints. Repin the packages and settings before comparing runs. The
locked v4 synthetic experiment improved NSCR-112 raw-cell pooled CER from
14.18% to 13.19%, but worsened pooled print CER on both BrailleBench grades.
Neither v4 nor v4.1 replaced v3.5 in the iOS configuration.

In a later Python replay of the current routing, [BrailleBench](https://arxiv.org/abs/2610.36195)
Grade 1 had 125/215 exact print reads, 19 empty results and 15.58% pooled
print CER. Grade 2 had 19/44 exact, three empty and 25.88% pooled print CER.
Those are not raw-cell CER, oracle-crop results or Swift device measurements.
No-region scenes return no text; the experimental whole-image retry is not
the current route. On separate controls the route emitted text for one
of 56 sign headers, zero of six ordinary documents, and eight generated
speaker-grille negatives. Keep these populations separate.

## What this checkout can establish

The [evaluation procedure](EVALUATION.md) defines the first standalone
whole-page score, distinct from the original region-masked replays. The
synthetic smoke verifies the scoring path, not recognition. To produce a
public result, pin a rights-cleared dataset subset, model/export, runtime
settings and scorer, and repeat the run from a clean checkout. Report
attempts by connected group, median and P90 raw-cell CER, the fraction
at or below 2%, and empty positives. Count emissions on confirmed negatives
separately. Do not tune on that final cohort.

[AngelinaDataset](https://github.com/IlyaOvodov/AngelinaDataset) and
[DSBI](https://github.com/yeluo1994/DSBI) are credited sources in the training
and evaluation history. Linking them or an external benchmark does not
grant redistribution rights. This snapshot does not claim a reproduced
public score, approved model binaries or a release-ready phone build.

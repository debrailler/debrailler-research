# Debrailler research

Debrailler reads the physical dots in Braille photographs. This repo keeps the
[research story](docs/RESEARCH.md) and the first small piece of the reproduction
workflow: scoring whole-page Document reads. The dataset, inference library
and iOS app are separate. No real photos, labels, full predictions or model
weights are bundled here.

## Run the scorer without a model

From the repository root, with Python 3.10 or later and no packages to install:

```sh
python3 -B -m examples.demo create demo
python3 -B -m debrailler_eval.document prepare demo/manifest.json demo/synthetic.zip demo/bundle demo/inputs.json
python3 -B -m examples.demo predict demo/inputs.json demo/predictions.json
python3 -B -m debrailler_eval.document score demo/manifest.json demo/bundle/metadata.jsonl demo/inputs.json demo/predictions.json demo/report.json
python3 -B -m unittest discover -s tests
```

The fixture has generated 1×1 images and canned outputs. It tests the handoff
and scoring, including a failed positive and false-positive negative. It does
not test OCR. Use a new run directory on each attempt.

## Reproduce a Document result

[Evaluation](docs/EVALUATION.md) defines the pinned run manifest, image-only
handoff and raw Braille prediction format. The first real result still needs
an approved dataset subset, cleared sparse-sites model and runnable current
Document backend. A historical score on a different population or scorer is
not a result for this repo. **No clean public score has been reproduced yet.**

## What stayed private

The starting point was research snapshot
`fb3a076806d5e83047a11950a601e01addc7c611`. None of its 654 tracked research
Python/shell files (146,149 physical lines) is copied verbatim here. The
normalization behavior is carried forward, not the historical runners and
dependencies. The older data/database adapters, labeling, capture, training,
Signs sweeps, geometry audits and device receipts stay in the untouched
working repository. Dataset tooling belongs with the separate dataset.
Training recipes and additional experiments can follow once their exact
inputs, rights and working reproduction commands are available.

## License

The Debrailler research code, synthetic test fixtures, and associated
first-party documentation in this checkout are licensed under
[MIT-0](LICENSE). The evaluator and synthetic demo use Python 3.10+ and the
standard library; they do not bundle an inference backend or a model.

This license does not apply to datasets, annotations, photographs, external
benchmarks, weights, or the separate Debrailler Core and iOS repositories.
Check the corresponding artifact or project before reuse.

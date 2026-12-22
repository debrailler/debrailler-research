# Third-Party Notices

Debrailler Research code and documentation are licensed under [MIT](LICENSE). Upstream model architectures, pretrained weights, Python libraries, and training datasets retain their original licenses.

## Upstream models

The [v4-Clean training recipe](docs/TRAINING.md) starts from [two pinned checkpoints](scripts/download_init_weights.py). Document and the hybrid Signs reader use MobileNetV4. The Signs detectors use RTMDet-s. The released v4-Clean checkpoints have no Ultralytics pretrained weights in their recorded lineage. The [comparisons](docs/COMPARISON.md) include older readers with different dependencies.

| Component | Source | License |
| --- | --- | --- |
| OpenMMLab RTMDet-s (`CSPNeXt-s` + `CSPNeXtPAFPN`) | [open-mmlab/mmdetection](https://github.com/open-mmlab/mmdetection) (`rtmdet_s_8xb32-300e_coco`) | Apache-2.0 |
| `timm` MobileNetV4-Conv-Medium | [huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models) (`mobilenetv4_conv_medium.e500_r224_in1k`) | Apache-2.0 |
| Megvii YOLOX-s (optional baseline architecture) | [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | Apache-2.0 |

## Training and evaluation data

This repository includes no training photos or model binaries.

- **Angelina Braille Images Dataset** — Ilya G. Ovodov, [CC-BY-4.0](https://github.com/IlyaOvodov/AngelinaDataset/tree/e13038d483bb58e17046d640e078dc4768276e9b)
- **Double-Sided Braille Image Dataset (DSBI)** — Renqiang Li, Hong Liu, Xiangdong Wang, Yueliang Qian (ICT, CAS), [GitHub](https://github.com/yeluo1994/DSBI/tree/6937eb8973efe5ff337e5c018485cb626303f5c2)
- **Signs training inputs** — [Uradela](https://universe.roboflow.com/uradela/braille-grade-1-j3j6u/dataset/6), [Joans Workspace](https://universe.roboflow.com/joans-workspace-gerye/braille-natural-image-dataset/dataset/4) and [Fareehas Workspace](https://universe.roboflow.com/fareehas-workspace/braille-dataset-bjidm/dataset/12) on Roboflow, and Wikimedia Commons. Permissions vary by image. See `CREDITS.md` in the [dataset release](https://github.com/debrailler/debrailler-dataset/releases) for individual credits.
  - Christophe Moustier, [DSC 4050-MR-Braille.jpg](https://commons.wikimedia.org/wiki/File:DSC_4050-MR-Braille.jpg), Wikimedia Commons. Attribution-only permission.

We evaluated v4-Clean on [NSCR](https://doi.org/10.57760/sciencedb.j00188.00007) and [BrailleBench](https://arxiv.org/abs/2610.36195). An earlier NSCR-trained reader helped draft some Commons annotations. The extent of retained suggestions is unknown.

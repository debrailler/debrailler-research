# Third-Party Notices

Debrailler Research code and documentation are licensed under [MIT](LICENSE). Upstream model architectures, pretrained weights, Python libraries, and training datasets retain their original licenses.

## Upstream Pretrained Models (Apache-2.0)

Zero Ultralytics or copyleft model code or weights are used anywhere in this repository.

| Component | Source | License |
| --- | --- | --- |
| OpenMMLab RTMDet-s (`CSPNeXt-s` + `CSPNeXtPAFPN`) | [open-mmlab/mmdetection](https://github.com/open-mmlab/mmdetection) (`rtmdet_s_8xb32-300e_coco`) | Apache-2.0 |
| `timm` MobileNetV4-Conv-Medium | [huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models) (`mobilenetv4_conv_medium.e500_r224_in1k`) | Apache-2.0 |
| Megvii YOLOX-s (optional baseline architecture) | [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | Apache-2.0 |

## Training & Evaluation Datasets

No third-party images or model binaries are bundled in this repository:

- **Angelina Braille Images Dataset** — Ilya G. Ovodov, [CC-BY-4.0](https://github.com/IlyaOvodov/AngelinaDataset)
- **Double-Sided Braille Image Dataset (DSBI)** — Renqiang Li, Hong Liu, Xiangdong Wang, Yueliang Qian (ICT, CAS), [GitHub](https://github.com/yeluo1994/DSBI)
- **Signs training inputs** — Roboflow and Wikimedia Commons images and labels via [debrailler-dataset](https://github.com/debrailler/debrailler-dataset). Permissions vary by image. The dataset release includes individual credits in `CREDITS.md`.
  - Christophe Moustier, [DSC 4050-MR-Braille.jpg](https://commons.wikimedia.org/wiki/File:DSC_4050-MR-Braille.jpg), Wikimedia Commons. Attribution-only permission.

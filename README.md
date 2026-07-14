# CRC-ESD

Reproducible software for predicting metastatic risk after endoscopic submucosal dissection (ESD) for colorectal cancer from H&E whole-slide images. The released primary model is a gated attention multiple-instance learning (ABMIL) classifier trained from scratch on 1,536-dimensional UNI-2h patch embeddings.

## Scope and data governance

This repository contains source code, analysis notebooks, figure recipes, and documentation only. It does not contain whole-slide images, clinical metadata, cell coordinates, or patient-level intermediate results. These materials are restricted clinical research data and must remain under the permissions and ethics approval of the originating institution.

## Install

Create a Python 3.10+ environment, install the compatible local [TRIDENT](https://github.com/mahmoodlab/TRIDENT) package used to generate/load the MIL encoder, then install this package.

```bash
git clone https://github.com/zzz-pathology/CRC-ESD.git
cd CRC-ESD
pip install -e '.[visualization,cellular]'
```

## Released checkpoints

The five patient-level cross-validation checkpoints are hosted at [ybcy/CRC-ESD](https://huggingface.co/ybcy/CRC-ESD). `best_model_fold3.pth` is the selected checkpoint used for the reported Grad-CAM analyses. The package expects HDF5 files containing a `features` dataset (N patches × 1536 dimensions) and, for attention visualisation, a `coords` dataset in level-0 pixel coordinates.

```bash
huggingface-cli download ybcy/CRC-ESD best_model_fold3.pth --local-dir checkpoints
crc-esd-predict --features /path/to/slide.h5 --checkpoint checkpoints/best_model_fold3.pth
crc-esd-gradcam --features /path/to/slide.h5 --checkpoint checkpoints/best_model_fold3.pth --output results/slide_attention.npz
```

`crc-esd-gradcam` produces a compressed `.npz` with Grad-CAM (gradient × input), raw ABMIL attention, coordinates and slide-level risk probability. Heatmap rendering can then use the coordinates and scores with the WSI visualisation tools appropriate to the local image-access policy.

## Reproducibility workflow

The numbered notebooks cover training/inference, HoVer-Net cell segmentation, sc-MTOP feature extraction, Scanpy dimensionality reduction/clustering, Grad-CAM-to-cell linkage, and all main/supplementary figure recipes. Each notebook starts with an explicit input/output contract and leaves paths configurable through `ESCA_BASE`; no notebook assumes access to the original directory layout.

The reported 5-fold performance is AUC 0.918 ± 0.069, sensitivity 0.867 ± 0.109, specificity 0.920 ± 0.058, and F1 0.764 ± 0.141. These results are internal patient-level cross-validation and require independent external validation before clinical use. This research software is not a medical device and must not be used as the sole basis for patient care.

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md), [docs/CELLULAR_WORKFLOW.md](docs/CELLULAR_WORKFLOW.md), and [docs/FIGURES.md](docs/FIGURES.md).


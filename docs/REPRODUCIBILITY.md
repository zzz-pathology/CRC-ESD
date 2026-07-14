# Reproducibility guide

## Software environment

The model package targets Python 3.10+ and PyTorch. Patch embeddings must be generated with the same UNI-2h encoder configuration used in the study: 20× magnification, 256-pixel tiles without overlap, and 1,536 output features. The gated ABMIL encoder is supplied by TRIDENT; use the version paired with the project analysis rather than assuming checkpoint compatibility across arbitrary TRIDENT versions.

## Training protocol

The cohort contained 113 post-ESD colorectal cancer patients (21 metastasis and 92 non-metastasis). Splitting is patient-level, stratified five-fold, with random seed 42. Input CSV metadata must provide `slide_id`, binary `group`, and `fold_0` through `fold_4`, where values are `train` or `test`. The package draws 512 tiles per training slide, uses AdamW (learning rate 1e-4, weight decay 1e-2), cosine learning-rate decay, BCE-with-logits loss, 30 maximum epochs, and early stopping after seven unimproved validation epochs.

```bash
crc-esd-train \
  --metadata metadata/group2.csv \
  --feature-dir features_uni_v2 \
  --output-dir results/abmil_cv
```

## Inference and attention

For a complete slide, inference uses all available patch embeddings. Grad-CAM is implemented as gradient × input with respect to the positive-class logit, then min-max normalized within slide. Raw gated-ABMIL attention is included as an auxiliary score; it is not interchangeable with the primary gradient-based attention measure.

## Data exclusions

Three ultra-large slides were retained for ABMIL but excluded from cell-level HoVer-Net/sc-MTOP/Scanpy and cellular-neighborhood analyses. Any reconstruction of cell-level results should apply the same exclusion and document it in the run log. Do not upload images, patient metadata, or cell-level outputs without the relevant governance approval.


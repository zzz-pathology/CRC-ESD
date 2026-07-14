# Cellular workflow

The cellular branch is separate from model training and is intended for mechanistic interpretation of model attention.

1. Segment nuclei on H&E WSI with HoVer-Net in fast mode. Export JSON annotations with cell type, contour, centroid and bounding box. Large slides can use lower processing magnification and smaller chunks, but this must be logged because it changes runtime and potentially resolution.
2. Run sc-MTOP feature extraction for tumor (T), inflammatory (I), and stromal (S) cells. Preserve the source slide identifier and native cell identifier; both are required for later cellular-neighborhood joins.
3. Construct AnnData objects by cell type. Sample globally at the intended ratio, standardize feature processing, compute PCA/neighbors/UMAP, and derive Leiden clusters with a recorded Scanpy version and random seed.
4. Map each cell to the nearest WSI patch using a `cKDTree` built on level-0 patch coordinates. Attach gradient-based Grad-CAM and auxiliary ABMIL attention scores, and normalise scores only after recording the raw values.
5. Build cellular neighborhoods from local cell-type composition. Before joins, cast `cell_id` to a common type and join on `(sample_name, cell_id)`. The current analysis links 267,030/351,852 stromal cells; report such linkage coverage whenever neighborhood enrichment is interpreted.

The notebooks intentionally do not bundle HoVer-Net or sc-MTOP source trees. Install and cite their upstream repositories, then configure their paths through environment variables. This keeps third-party code and licenses separate from this repository.


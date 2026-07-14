#!/bin/bash
# v3 orchestrator: run all table + figure scripts in order.
# Uses the bioinfo conda env (Python 3.12 + scanpy / anndata).

set -e

source /data/software/miniforge3/etc/profile.d/conda.sh
conda activate bioinfo
cd "$(dirname "$0")"

echo "== Pre-compute sidecars =="
# Per-patch cell-type composition (used by Fig 3c, Fig 4g, Supp S3f)
COMP=/path/to/ESCA/2_result/celltype_gradcam_analysis/per_patch_composition.parquet
if [ ! -f "$COMP" ]; then
  python compute_patch_composition.py
else
  echo "  skip: $COMP exists"
fi
# Per-cell distance-to-tumor (used by Fig 5h, Supp S1h, Supp S2h)
DIST=/path/to/ESCA/2_result/7_scMTOP/4_scanpy_analysis/tables/stroma_distance_to_tumor.csv
if [ ! -f "$DIST" ]; then
  python compute_cell_spatial.py
else
  echo "  skip: $DIST exists"
fi
# Current Leiden × cellular-neighborhood overlap (used by Fig 5 and Supp S3).
python compute_current_cn_overlap.py

echo "== Tables =="
python table1_clinical.py
python table2_model_accuracy.py
python table3_ablation.py
python tables_supp_clusters.py

echo "== Figures =="
python figure1_study_design.py
python figure2_model_performance_and_ablation.py
python figure4_celltype_attention.py
python figure3_gradcam_interpretability.py
python figure5_stromal_subpopulations.py
python supp_figure_s1_tumor_subpopulations.py
python supp_figure_s2_inflam_subpopulations.py
python supp_figure_s3_cellular_neighborhoods.py
python supp_figure_s4_differential_features.py
python supp_figure_s5_patch_gallery.py

echo "== Verification =="
python verify_numbers.py

echo "== run_all.sh: done =="

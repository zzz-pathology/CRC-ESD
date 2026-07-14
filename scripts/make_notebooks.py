"""Generate lightweight, reviewable Jupyter notebooks from the analysis recipes.

The notebook sources are committed so that panel provenance is visible in a
browser. Run this generator after changing the figure/cellular recipe list.
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def cell(kind: str, source: str) -> dict:
    return {"cell_type": kind, "metadata": {}, "source": [line + "\n" for line in source.splitlines()], "outputs": [], "execution_count": None}


def write_notebook(path: Path, title: str, introduction: str, steps: list[tuple[str, str]]) -> None:
    cells = [
        cell("markdown", f"# {title}\n\n{introduction}"),
        cell("code", "import os\nfrom pathlib import Path\n\n# Set this to the governed analysis directory; it is never committed.\nESCA_BASE = Path(os.environ.get('ESCA_BASE', '/path/to/ESCA')).expanduser()\nREPO_ROOT = Path.cwd().resolve().parents[1]\nassert ESCA_BASE.exists(), 'Set ESCA_BASE before executing data-dependent cells.'"),
    ]
    for heading, body in steps:
        cells.append(cell("markdown", f"## {heading}\n\n{body}"))
        cells.append(cell("code", "# Fill or adapt this panel-level recipe in the governed analysis environment.\n# The matching source module is listed above; preserve its input/output contract."))
    payload = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.10"}}, "nbformat": 4, "nbformat_minor": 5}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def figure_steps(script: str, panels: str) -> list[tuple[str, str]]:
    return [(f"Panel {letter}", f"Reproduce panel {letter} using `scripts/figures/{script}`. Set `ESCA_BASE` and verify the declared sidecar inputs before rendering.") for letter in panels]


def main() -> None:
    write_notebook(ROOT / "notebooks/01_model/01_train_gated_abmil.ipynb", "Train gated ABMIL", "Patient-level five-fold training with UNI-2h embeddings. Use the installed `crc_esd` package; do not place clinical metadata in this repository.", [("Configure inputs", "Set metadata CSV and feature directory."), ("Train folds", "Run `crc-esd-train` with seed 42."), ("Audit outputs", "Check fold AUC and checkpoint hashes.")])
    write_notebook(ROOT / "notebooks/01_model/02_predict_and_gradcam.ipynb", "Predict and calculate Grad-CAM", "Inference and gradient × input attention for a feature HDF5 file.", [("Load checkpoint", "Download an approved checkpoint from Hugging Face."), ("Predict risk", "Run `crc-esd-predict`."), ("Patch attention", "Run `crc-esd-gradcam` and inspect score-coordinate alignment.")])
    write_notebook(ROOT / "notebooks/02_cellular/01_hovernet_segmentation.ipynb", "HoVer-Net cell segmentation", "Recipe: `scripts/cellular/7b.cell_segmentation_large.py`.", [("Inputs", "Configure governed WSI and output JSON paths."), ("Segment", "Run the large-slide-safe HoVer-Net recipe."), ("QC", "Inspect tissue/segmentation overlays and document failures.")])
    write_notebook(ROOT / "notebooks/02_cellular/02_scmtop_features.ipynb", "sc-MTOP feature extraction", "Recipe: `scripts/cellular/8b.feature_extraction_optimized.py`.", [("Inputs", "Set segmentation JSON and WSI locations."), ("Extract", "Run feature extraction by cell type."), ("QC", "Confirm T/I/S feature files and graph edges.")])
    write_notebook(ROOT / "notebooks/02_cellular/03_scanpy_clustering.ipynb", "Scanpy dimensionality reduction and clustering", "Recipe: `scripts/cellular/10b.scanpy_analysis_1pct_globalpool.py`.", [("Sample", "Apply the documented global 1% sampling rule."), ("Embed", "Perform scaling, PCA, neighborhood graph and UMAP."), ("Cluster", "Run Leiden clustering with recorded parameters.")])
    write_notebook(ROOT / "notebooks/02_cellular/04_link_gradcam_and_cn.ipynb", "Link Grad-CAM with cell states and neighborhoods", "Recipes: `11.scanpy_gradcam_link_1pct.py`, `build_cellular_neighborhoods.py`, and `link_scanpy_to_cn.py`.", [("Nearest-patch link", "Use level-0 coordinate KD-trees."), ("Cellular neighborhoods", "Fit the documented CN workflow."), ("Join audit", "Cast cell IDs consistently and report linkage coverage.")])
    figures = [
        ("figure_01_study_design.ipynb", "Figure 1: study design", "figure1_study_design.py", "a"),
        ("figure_02_performance.ipynb", "Figure 2: model performance", "figure2_model_performance_and_ablation.py", "abcdef"),
        ("figure_03_gradcam.ipynb", "Figure 3: Grad-CAM interpretability", "figure3_gradcam_interpretability.py", "abcd"),
        ("figure_04_celltype_attention.ipynb", "Figure 4: cell-type attention", "figure4_celltype_attention.py", "abcdefg"),
        ("figure_05_stromal_niche.ipynb", "Figure 5: stromal niche", "figure5_stromal_subpopulations.py", "abcdefgh"),
        ("supplementary_figure_s1.ipynb", "Supplementary Figure S1", "supp_figure_s1_tumor_subpopulations.py", "abcdefgh"),
        ("supplementary_figure_s2.ipynb", "Supplementary Figure S2", "supp_figure_s2_inflam_subpopulations.py", "abcdefgh"),
        ("supplementary_figure_s3.ipynb", "Supplementary Figure S3", "supp_figure_s3_cellular_neighborhoods.py", "abcdef"),
        ("supplementary_figure_s4.ipynb", "Supplementary Figure S4", "supp_figure_s4_differential_features.py", "abc"),
        ("supplementary_figure_s5.ipynb", "Supplementary Figure S5", "supp_figure_s5_patch_gallery.py", "ab"),
    ]
    for name, title, script, panels in figures:
        write_notebook(ROOT / "notebooks/03_figures" / name, title, "Panel-by-panel reproduction notebook. The production plotting recipe is versioned in this repository; paths and data remain external.", figure_steps(script, panels))


if __name__ == "__main__":
    main()


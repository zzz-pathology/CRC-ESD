# Figure notebooks

The notebooks in `notebooks/03_figures/` reproduce the source data checks and figure entry points for all main and supplementary figures. Each notebook contains one markdown/execution cell per panel, documenting its input artifact and the source plotting module. The plotting modules are copied into `scripts/figures/` without patient data; set `ESCA_BASE` to a governed analysis directory before execution.

| Notebook | Panels | Primary evidence |
| --- | --- | --- |
| `figure_01_study_design.ipynb` | a | Cohort and workflow schematic |
| `figure_02_performance.ipynb` | a–f | Patient-level OOF performance and MIL ablation |
| `figure_03_gradcam.ipynb` | a–d | WSI attention, patch composition and high-attention fields |
| `figure_04_celltype_attention.ipynb` | a–g | Segmentation, cell-type shifts and spatial validation |
| `figure_05_stromal_niche.ipynb` | a–h | Stromal clusters, distances and cellular neighborhoods |
| `supplementary_figure_s1.ipynb` – `supplementary_figure_s5.ipynb` | as labelled | Cell subpopulations, neighborhoods, differential features and patch gallery |

The figure notebooks are analysis recipes, not clinical inference interfaces. Run `scripts/figures/verify_numbers.py` after regenerating outputs to audit manuscript-facing values.


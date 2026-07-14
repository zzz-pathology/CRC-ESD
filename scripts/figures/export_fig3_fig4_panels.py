"""Export Figure 3 and Figure 4 as separate panel files.

This helper keeps the current composite figure scripts unchanged and reuses
their panel functions so panels can be manually assembled elsewhere.
Outputs are written to:
    3_paper/figure/version3/panels/
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt

import figure3_gradcam_interpretability as fig3
import figure4_celltype_attention as fig4
from figure_utils import FIG_FULL_WIDTH, savefig_paper, setup_paper_style


BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
OUT_DIR = os.path.join(BASE, "3_paper", "figure", "version3", "panels")
os.makedirs(OUT_DIR, exist_ok=True)


def _finish(fig, name):
    if hasattr(fig, "set_layout_engine"):
        fig.set_layout_engine("none")
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.12, top=0.88)
    savefig_paper(fig, os.path.join(OUT_DIR, name), disable_layout=True)
    plt.close(fig)


def export_figure3_panels():
    comp = fig3._load_composition_with_met()

    for letter, slide_id, label, color in [
        ("a", fig3.MET_SLIDE, "Metastasis case (true=1, pred=0.987)", "#C53030"),
        ("b", fig3.NONMET_SLIDE, "Non-metastasis case (true=0, pred=0.0003)", "#2C5282"),
    ]:
        fig = plt.figure(figsize=(FIG_FULL_WIDTH, 1.35), constrained_layout=False)
        gs = fig.add_gridspec(
            1, 7,
            width_ratios=[1.45, 1.45, 1, 1, 1, 1, 1],
            wspace=0.24,
        )
        fig3.fill_row(fig, gs, 0, slide_id, label, color, letter)
        _finish(fig, f"figure3{letter}")

    fig = plt.figure(figsize=(2.25, 2.25), constrained_layout=False)
    ax = fig.add_subplot(111)
    fig3.panel_c_composition(ax, comp)
    _finish(fig, "figure3c")

    fig = plt.figure(figsize=(3.7, 3.1), constrained_layout=False)
    gs = fig.add_gridspec(1, 1)
    fig3.panel_d_examples(fig, gs[0, 0], comp)
    _finish(fig, "figure3d")


def export_figure4_panels():
    pooled = fig4.load_pooled_cells()
    print(f"loaded pooled cells: {len(pooled):,}")

    panel_specs = [
        ("a", (4.65, 2.15), fig4.panel_a, ()),
        ("b", (2.15, 2.05), fig4.panel_b_composition, (pooled,)),
        ("c", (2.15, 2.05), fig4.panel_c_diagnostic, (pooled,)),
        ("d", (2.20, 2.15), fig4.panel_d_violin, (pooled,)),
        ("e", (2.20, 2.15), fig4.panel_e_scatter, ()),
        ("f", (2.05, 2.15), fig4.panel_f_lfc, (pooled,)),
        ("g", (4.95, 2.45), fig4.panel_g_patch_composition, ()),
    ]

    for letter, size, func, args in panel_specs:
        fig = plt.figure(figsize=size, constrained_layout=False)
        ax = fig.add_subplot(111)
        func(ax, *args)
        _finish(fig, f"figure4{letter}")


def main():
    setup_paper_style()
    export_figure3_panels()
    export_figure4_panels()


if __name__ == "__main__":
    main()

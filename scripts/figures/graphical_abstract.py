"""Editable vector graphical abstract for the corrected v3 manuscript."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt

from figure_utils import FIG_FULL_WIDTH, savefig_paper, setup_paper_style


BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
OUT = os.path.join(BASE, "3_paper", "figure", "version3", "graphical_abstract_v3")


def box(ax, x, y, width, height, text, color, edge="#263238"):
    ax.add_patch(plt.Rectangle((x, y), width, height, facecolor=color, edgecolor=edge, lw=0.7))
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=6)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=0.8, color="#37474F"))


def main():
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(FIG_FULL_WIDTH, 3.1), constrained_layout=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.94, "H&E computational pathology after ESD: a leakage-corrected, exploratory analysis", ha="center", fontsize=8, fontweight="bold")
    box(ax, 0.04, 0.53, 0.20, 0.23, "Image-feature cohort\n74 patients; 294 WSI\n14 metastasis", "#E6F0F7")
    box(ax, 0.32, 0.53, 0.20, 0.23, "Patient-level OOF\nGated ABMIL\ninner model selection", "#E8F5E9")
    box(ax, 0.60, 0.53, 0.17, 0.23, "Geometry-correct\npatch → cell\ncontainment", "#FFF3E0")
    box(ax, 0.84, 0.53, 0.12, 0.23, "Patient-level\ncomposition,\ncluster and CN", "#F3E8FF")
    arrow(ax, 0.24, 0.645, 0.32, 0.645); arrow(ax, 0.52, 0.645, 0.60, 0.645); arrow(ax, 0.77, 0.645, 0.84, 0.645)
    box(ax, 0.11, 0.16, 0.25, 0.20, "OOF patch attribution\ntracks stromal-rich fields\nand passes occlusion fidelity", "#EAF2F8")
    box(ax, 0.40, 0.16, 0.25, 0.20, "Top-attribution stromal\ncluster abundance differs\nby outcome (exploratory)", "#FDEDEC")
    box(ax, 0.69, 0.16, 0.25, 0.20, "Clinical prediction is NOT validated\nouter-fold AUROC: 0.54 ± 0.24\nNo clinical threshold claimed", "#FFF8E1", edge="#B7791F")
    arrow(ax, 0.50, 0.53, 0.235, 0.36); arrow(ax, 0.69, 0.53, 0.525, 0.36); arrow(ax, 0.90, 0.53, 0.815, 0.36)
    ax.text(0.5, 0.055, "Conclusion: the workflow generates hypotheses about H&E-visible stromal morphology; independent cohorts and molecular validation are required.", ha="center", fontsize=5.6)
    savefig_paper(fig, OUT, disable_layout=True)
    plt.close(fig)


if __name__ == "__main__":
    main()

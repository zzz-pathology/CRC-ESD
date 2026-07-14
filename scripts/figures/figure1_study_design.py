"""Figure 1 — Study design & pipeline schematic for the ESCA manuscript v3.

Vector cartoon with five panels:
  (a) Cohort flow (113 patients → 294 WSI → 291 post-QC)
  (b) Patch-level pipeline (WSI → 256x256 patches → UNI-2h → ABMIL → prediction)
  (c) Gated ABMIL block diagram
  (d) Cell-level pipeline (HoVer-Net → sc-MTOP → 1% pool → scanpy → CN)
  (e) Interpretability bridge: Grad-CAM × cell linking
"""

import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from figure_utils import (
    setup_paper_style, panel_label, savefig_paper,
    FIG_FULL_WIDTH, FIG_FULL_HEIGHT,
)

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
OUT = os.path.join(BASE, "3_paper", "figure", "version3", "figure1_study_design")


def box(ax, x, y, w, h, text, facecolor="#F7FAFC", edgecolor="#2D3748",
        fontsize=5.5, ha="center", va="center", textcolor="#1A202C", lw=0.5):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha=ha, va=va,
            fontsize=fontsize, color=textcolor, wrap=True)


def arrow(ax, x0, y0, x1, y1, color="#4A5568", lw=0.5, style="-|>", mut=6):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style,
                                  mutation_scale=mut, color=color, linewidth=lw))


def panel_a_cohort(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    panel_label(ax, "a", x=-0.02, y=1.04)
    ax.text(0.5, 0.98, "Patient cohort and slide-level QC",
            ha="center", va="top", fontsize=6.5, fontweight="bold")

    # Cohort flow boxes
    box(ax, 0.08, 0.78, 0.84, 0.10,
        "113 CRC patients after ESD (21 metastasis, 92 non-metastasis)",
        facecolor="#EBF8FF", edgecolor="#3182CE")
    arrow(ax, 0.5, 0.77, 0.5, 0.71)
    box(ax, 0.08, 0.60, 0.84, 0.10,
        "294 H&E-stained whole slide images (20× magnification, 0.5 µm/pixel)",
        facecolor="#F0FFF4", edgecolor="#38A169")
    arrow(ax, 0.5, 0.59, 0.5, 0.53)
    box(ax, 0.08, 0.42, 0.84, 0.10,
        "291 WSI after dual-pathologist QC and Macenko normalisation",
        facecolor="#FFFAF0", edgecolor="#D69E2E")
    arrow(ax, 0.5, 0.41, 0.5, 0.35)
    box(ax, 0.08, 0.22, 0.84, 0.12,
        "Stratified 5-fold cross-validation (seed = 42)\nat the patient level (no slide leakage)",
        facecolor="#FAF5FF", edgecolor="#805AD5")
    box(ax, 0.10, 0.04, 0.36, 0.12,
        "Train fold ≈ 80 %\n(~90 patients)", facecolor="#EDF2F7")
    box(ax, 0.54, 0.04, 0.36, 0.12,
        "Validation fold ≈ 20 %\n(~23 patients)", facecolor="#FFF5F5")


def panel_b_patch_pipeline(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    panel_label(ax, "b", x=-0.02, y=1.04)
    ax.text(0.5, 0.98, "Patch-level deep learning pipeline",
            ha="center", va="top", fontsize=6.5, fontweight="bold")
    items = [
        ("WSI", "20× H&E", "#FFE4E6"),
        ("256×256\npatches", "Otsu tissue mask", "#FED7D7"),
        ("UNI-2h\nViT encoder", "1536-d patch features", "#FEEBC8"),
        ("Gated\nABMIL", "Attention-weighted pooling", "#C6F6D5"),
        ("Metastasis\nprobability", "BCEWithLogits", "#BEE3F8"),
    ]
    n = len(items)
    box_w, box_h = 0.14, 0.34
    gap = (1.0 - n * box_w) / (n + 1)
    for i, (title, sub, color) in enumerate(items):
        x = gap + i * (box_w + gap)
        y = 0.32
        box(ax, x, y, box_w, box_h, title,
            facecolor=color, edgecolor="#1A202C", fontsize=6, lw=0.6)
        ax.text(x + box_w / 2, y - 0.04, sub, ha="center", va="top",
                fontsize=4.8, color="#4A5568", style="italic")
        if i < n - 1:
            arrow(ax, x + box_w + 0.005,
                  y + box_h / 2,
                  x + box_w + gap - 0.005,
                  y + box_h / 2)


def panel_c_abmil(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    panel_label(ax, "c", x=-0.02, y=1.04)
    ax.text(0.5, 0.98, "Gated ABMIL architecture",
            ha="center", va="top", fontsize=6.5, fontweight="bold")
    # Input
    box(ax, 0.06, 0.78, 0.30, 0.13,
        "Patch features\nN × 1536", facecolor="#FFE4E6")
    # Pre-attention
    box(ax, 0.40, 0.78, 0.30, 0.13,
        "Linear 1536→1536\n+ GELU + Dropout 0.1", facecolor="#FED7D7")
    arrow(ax, 0.36, 0.845, 0.40, 0.845)
    # Gated attention with two branches
    box(ax, 0.04, 0.50, 0.30, 0.16,
        "Tanh(W_a·h)\n[1536→512]", facecolor="#C6F6D5")
    box(ax, 0.36, 0.50, 0.30, 0.16,
        "Sigmoid(W_b·h)\n[1536→512]", facecolor="#FEEBC8")
    arrow(ax, 0.18, 0.78, 0.18, 0.66)
    arrow(ax, 0.50, 0.78, 0.50, 0.66)
    # Multiplied + softmax
    box(ax, 0.70, 0.55, 0.27, 0.13,
        "× then Softmax\n[512→N]", facecolor="#FAF5FF")
    arrow(ax, 0.34, 0.58, 0.70, 0.605)
    arrow(ax, 0.66, 0.58, 0.70, 0.605)
    # Aggregated
    box(ax, 0.30, 0.30, 0.40, 0.13,
        "Aggregated 1536-d\nz = Σ α · h", facecolor="#BEE3F8")
    arrow(ax, 0.83, 0.55, 0.50, 0.43)
    # Classifier
    box(ax, 0.04, 0.08, 0.42, 0.13,
        "Linear 1536→256\n+ ReLU + Dropout 0.5", facecolor="#EDF2F7")
    box(ax, 0.54, 0.08, 0.42, 0.13,
        "Linear 256→1\n→ σ(·) probability", facecolor="#FFF5F5")
    arrow(ax, 0.40, 0.30, 0.25, 0.21)
    arrow(ax, 0.46, 0.145, 0.54, 0.145)


def panel_d_cell_pipeline(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    panel_label(ax, "d", x=-0.02, y=1.04)
    ax.text(0.5, 0.98, "Single-cell morphological pipeline",
            ha="center", va="top", fontsize=6.5, fontweight="bold")
    items = [
        ("HoVer-Net", "Nuclear seg + 3-type\nclassification", "#FED7E2"),
        ("sc-MTOP", "Morph / GLCM / graph\nfeatures per cell", "#FEEBC8"),
        ("1 % global\nBernoulli pool", "T 1.35 M / S 352 k\nI 229 k cells", "#C6F6D5"),
        ("Scanpy\nLeiden", "T 32 / S 23 / I 22\nsubpopulations", "#BEE3F8"),
        ("CN (k=8)", "MiniBatchKMeans on\n5 M neighborhood windows", "#FAF5FF"),
    ]
    box_w, box_h = 0.16, 0.32
    n = len(items)
    gap = (1.0 - n * box_w) / (n + 1)
    for i, (title, sub, color) in enumerate(items):
        x = gap + i * (box_w + gap)
        y = 0.34
        box(ax, x, y, box_w, box_h, title,
            facecolor=color, edgecolor="#1A202C", fontsize=6, lw=0.6)
        ax.text(x + box_w / 2, y - 0.04, sub, ha="center", va="top",
                fontsize=4.8, color="#4A5568", style="italic")
        if i < n - 1:
            arrow(ax, x + box_w + 0.005,
                  y + box_h / 2,
                  x + box_w + gap - 0.005,
                  y + box_h / 2)


def panel_e_interp(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    panel_label(ax, "e", x=-0.02, y=1.04)
    ax.text(0.5, 0.98, "Interpretability bridge: Grad-CAM × single cell",
            ha="center", va="top", fontsize=6.5, fontweight="bold")
    # ABMIL → Grad-CAM patch scores
    box(ax, 0.04, 0.55, 0.26, 0.18,
        "Patch Grad-CAM\n(gradients × features)",
        facecolor="#FFE4E6")
    box(ax, 0.04, 0.18, 0.26, 0.18,
        "Cell centroids\n(HoVer-Net)",
        facecolor="#BEE3F8")
    box(ax, 0.36, 0.36, 0.28, 0.30,
        "Assign patch-level\nimportance to each cell\nby centroid containment",
        facecolor="#FEEBC8")
    arrow(ax, 0.30, 0.64, 0.36, 0.55)
    arrow(ax, 0.30, 0.27, 0.36, 0.45)
    box(ax, 0.72, 0.55, 0.26, 0.18,
        "Per-cluster mean\nGrad-CAM (z-score)",
        facecolor="#C6F6D5")
    box(ax, 0.72, 0.18, 0.26, 0.18,
        "Per-CN mean\nGrad-CAM",
        facecolor="#FAF5FF")
    arrow(ax, 0.64, 0.56, 0.72, 0.62)
    arrow(ax, 0.64, 0.45, 0.72, 0.27)


def main():
    setup_paper_style()
    fig = plt.figure(figsize=(FIG_FULL_WIDTH, FIG_FULL_HEIGHT * 0.95))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1.0, 1.0], wspace=0.10, hspace=0.42)

    ax_a = fig.add_subplot(gs[0, 0])
    panel_a_cohort(ax_a)
    ax_b = fig.add_subplot(gs[0, 1])
    panel_b_patch_pipeline(ax_b)
    ax_c = fig.add_subplot(gs[1, 0])
    panel_c_abmil(ax_c)
    ax_d = fig.add_subplot(gs[1, 1])
    panel_d_cell_pipeline(ax_d)
    ax_e = fig.add_subplot(gs[2, :])
    panel_e_interp(ax_e)

    fig.subplots_adjust(left=0.025, right=0.985, top=0.97, bottom=0.02)
    savefig_paper(fig, OUT)
    plt.close(fig)


if __name__ == "__main__":
    main()

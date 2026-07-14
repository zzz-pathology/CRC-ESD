"""Publication-ready matplotlib helpers for ESCA manuscript v3.

Inherits the version2 style: Nature/Cell-format, Arial sans-serif, 5-7pt text,
8pt bold panel labels, TrueType 42 fonts, 450 dpi raster export plus vector PDF.
Adds helpers used by v3 figures: top-K Grad-CAM KDE density panels, embedding
subsampling, consistent cell-type / cluster / CN palettes, and a small
significance-bracket annotation helper.
"""

from __future__ import annotations

import os

import matplotlib as mpl
import numpy as np
from scipy.stats import gaussian_kde

FIG_FULL_WIDTH = 7.20
FIG_FULL_HEIGHT = 6.99

MAX_TEXT_PT = 7
MIN_TEXT_PT = 5
PANEL_LABEL_PT = 8

_PAPER_RCPARAMS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6,
    "axes.titlesize": 7,
    "axes.labelsize": 6,
    "xtick.labelsize": 5,
    "ytick.labelsize": 5,
    "legend.fontsize": 5,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.figsize": (FIG_FULL_WIDTH / 5, FIG_FULL_HEIGHT / 5),
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "lines.linewidth": 1.0,
    "patch.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "figure.constrained_layout.use": True,
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    "savefig.dpi": 450,
    "savefig.bbox": "tight",
    "savefig.transparent": False,
    "savefig.format": "pdf",
}


def setup_paper_style():
    mpl.rcParams.update(_PAPER_RCPARAMS)


def panel_label(ax, letter, x=-0.18, y=1.06):
    ax.text(
        x, y, letter.lower(),
        transform=ax.transAxes,
        fontsize=PANEL_LABEL_PT, fontweight="bold",
        ha="left", va="bottom",
    )


def savefig_paper(fig, out_path_noext, formats=("pdf", "png"),
                  disable_layout=False):
    os.makedirs(os.path.dirname(out_path_noext) or ".", exist_ok=True)
    for fmt in formats:
        if disable_layout and hasattr(fig, "set_layout_engine"):
            fig.set_layout_engine("none")
        p = f"{out_path_noext}.{fmt}"
        fig.savefig(p, format=fmt)
        print(f"  saved {p}")


CELL_COLORS = {
    "Tumor": "#E53E3E", "Neopla": "#E53E3E", "tumor": "#E53E3E",
    "Inflammatory": "#48BB78", "Inflam": "#48BB78", "inflam": "#48BB78",
    "Stromal": "#4299E1", "Connec": "#4299E1", "stroma": "#4299E1",
}

MET_COLORS = {"metastasis": "#D9534F", "non_metastasis": "#5BC0DE",
              1: "#D9534F", 0: "#5BC0DE"}

# 8 cellular-neighborhood palette (Goltsev/Schürch-inspired)
CN_PALETTE = {
    "CN1": "#4299E1",  # stroma
    "CN2": "#E53E3E",  # tumor
    "CN3": "#9F7AEA",  # inflam-stroma
    "CN4": "#ED8936",  # tumor-stroma
    "CN5": "#C53030",  # dense-tumor
    "CN6": "#38B2AC",  # normal-epi
    "CN7": "#D69E2E",  # inflam-tumor
    "CN8": "#48BB78",  # inflam
}

GRADIENT_CMAP = "RdYlGn_r"
DENSITY_CMAP = "magma"


def get_cell_color(name):
    return CELL_COLORS.get(name, "#888888")


def plot_topk_gradcam_density(ax, embedding, gradcam_scores, k=0.05,
                              bg_color="lightgrey", bg_alpha=0.10,
                              bg_size=1.0, levels=20, gridsize=160):
    """Render a kernel-density heatmap of the top-K Grad-CAM-scoring points on
    an existing 2D embedding (e.g. UMAP).

    Parameters
    ----------
    ax : matplotlib axes
    embedding : (N, 2) array
    gradcam_scores : (N,) array, z-score normalised Grad-CAM per cell
    k : top-fraction (0 < k <= 1) of cells to keep for density
    """
    embedding = np.asarray(embedding)
    scores = np.asarray(gradcam_scores)
    assert embedding.shape[0] == scores.shape[0]

    ax.scatter(embedding[:, 0], embedding[:, 1], s=bg_size, c=bg_color,
               alpha=bg_alpha, linewidths=0, rasterized=True)

    n_top = max(int(round(scores.size * k)), 50)
    top_idx = np.argpartition(-scores, n_top - 1)[:n_top]
    top_xy = embedding[top_idx]

    if top_xy.shape[0] < 5:
        return

    try:
        kde = gaussian_kde(top_xy.T)
    except np.linalg.LinAlgError:
        # singular covariance — fall back to scatter
        ax.scatter(top_xy[:, 0], top_xy[:, 1], s=1.2, c="#B0306E",
                   alpha=0.6, linewidths=0, rasterized=True)
        return

    x_min, y_min = embedding.min(axis=0) - 0.5
    x_max, y_max = embedding.max(axis=0) + 0.5
    xx, yy = np.mgrid[x_min:x_max:complex(0, gridsize),
                      y_min:y_max:complex(0, gridsize)]
    grid = np.vstack([xx.ravel(), yy.ravel()])
    zz = kde(grid).reshape(xx.shape)

    ax.contourf(xx, yy, zz, levels=levels, cmap=DENSITY_CMAP, alpha=0.85)


def subsample_embedding(embedding, scores, max_cells=50000, seed=42):
    """Random sub-sample of (embedding, scores) to keep plots renderable."""
    n = embedding.shape[0]
    if n <= max_cells:
        return embedding, scores
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=max_cells, replace=False)
    return embedding[idx], scores[idx]


def add_significance_bracket(ax, x1, x2, y, p_text, h=None, color="k",
                             linewidth=0.7, text_offset=None):
    """Draw a flat bracket from x1 to x2 at height y and label p_text above it."""
    if h is None:
        h = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.02
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=linewidth, c=color)
    if text_offset is None:
        text_offset = h * 1.2
    ax.text((x1 + x2) * 0.5, y + h + text_offset, p_text,
            ha="center", va="bottom", fontsize=MIN_TEXT_PT)


def get_cluster_palette(n_clusters, base="tab20"):
    """Discrete cluster palette extended via tab20 + Set3 if n>20."""
    pool = []
    for name in (base, "Set3", "tab20b"):
        cmap = mpl.colormaps[name]
        if hasattr(cmap, "colors"):
            pool.extend(list(getattr(cmap, "colors")))
        else:
            pool.extend([cmap(i / 19) for i in range(20)])
    return [pool[i % len(pool)] for i in range(n_clusters)]


def format_pvalue(p, digits=2):
    """Format a p-value for compact figure labels."""
    if p is None or np.isnan(p):
        return "n.s."
    if p < 1e-300:
        return "p < 1e-300"
    if p < 1e-4:
        return f"p = {p:.{digits}e}"
    if p < 0.05:
        return f"p = {p:.3f}"
    return f"p = {p:.2f}"

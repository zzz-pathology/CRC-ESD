"""Supplementary Figure S4 — top-15 differential features for tumor / stromal /
inflammatory cells (291-WSI cohort)."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from figure_utils import (
    setup_paper_style, panel_label, savefig_paper,
    FIG_FULL_WIDTH, FIG_FULL_HEIGHT, CELL_COLORS,
)

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
STATS = os.path.join(BASE, "2_result", "7_scMTOP", "3_statistics", "tables")
OUT = os.path.join(BASE, "3_paper", "figure", "version3",
                   "supp_figure_s4_differential_features")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

PANELS = [
    ("tumor",  "Tumor",        "a"),
    ("stroma", "Stromal",      "b"),
    ("inflam", "Inflammatory", "c"),
]


def diff_panel(ax, ct_key, label, letter, n=15):
    df = pd.read_csv(os.path.join(STATS, f"{ct_key}_features_comparison.csv"))
    df = df.sort_values("u_pvalue").head(n).copy()
    df["delta"] = df["group1_mean"] - df["group0_mean"]   # met − non-met
    df = df.iloc[::-1]   # most-significant at top after barh
    y = np.arange(len(df))
    delta = df["delta"].values
    colors = ["#C53030" if d > 0 else "#2C5282" for d in delta]
    ax.barh(y, delta, color=colors, alpha=0.85, edgecolor="#1A202C", linewidth=0.3)
    ax.axvline(0, color="k", lw=0.4)
    for i, p in enumerate(df["u_pvalue"].values):
        mark = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        ax.text(delta[i] + np.sign(delta[i]) * (abs(delta).max() * 0.02), i,
                mark, fontsize=4.5, va="center",
                color="#1A202C" if p < 0.05 else "#999")
    ax.set_yticks(y)
    ax.set_yticklabels([f[:36] for f in df["feature"].values], fontsize=4.5)
    ax.set_xlabel("Mean diff (met − non-met)")
    ax.set_title(f"{label}: top-{n} differential features", fontsize=6.5,
                  color=CELL_COLORS[label])
    panel_label(ax, letter)


def main():
    setup_paper_style()
    fig = plt.figure(figsize=(FIG_FULL_WIDTH, FIG_FULL_HEIGHT * 0.75))
    gs = fig.add_gridspec(1, 3, wspace=0.85)
    for i, (key, label, letter) in enumerate(PANELS):
        ax = fig.add_subplot(gs[0, i])
        diff_panel(ax, key, label, letter)
    savefig_paper(fig, OUT)
    plt.close(fig)


if __name__ == "__main__":
    main()

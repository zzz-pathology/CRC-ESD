"""Supplementary Figure S3 — Cellular Neighborhood (CN) analysis.

Six panels:
  (a) CN × PanNuke cell-type profile heatmap (k=8 MiniBatchKMeans centroids)
  (b) Per-slide CN prevalence stacked bar across cohort (sorted by metastasis)
  (c) Per-CN Grad-CAM (mean Δ vs slide baseline) Wilcoxon-signed bar with FDR
  (d) CN × metastasis Grad-CAM split
  (e) Stromal-Leiden × CN overlap heatmap (fraction of each Leiden's cells in CN)
  (f) CN dominance of top-5% Grad-CAM patches vs all patches — independent
      spatial validation that high-attention patches are relatively enriched for
      peritumoral stromal / inflammatory-stromal CNs and depleted for dense-tumor CNs.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from figure_utils import (
    setup_paper_style, panel_label, savefig_paper,
    FIG_FULL_WIDTH, FIG_FULL_HEIGHT, CN_PALETTE, format_pvalue,
)

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
CN_DIR = os.path.join(BASE, "2_result", "7_scMTOP", "5_cellular_neighborhoods")
PER_CELL_DIR = os.path.join(CN_DIR, "per_cell")
PATCH_COMP_PATH = os.path.join(BASE, "2_result", "celltype_gradcam_analysis",
                                "per_patch_composition.parquet")
OUT = os.path.join(BASE, "3_paper", "figure", "version3",
                   "supp_figure_s3_cellular_neighborhoods")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

CN_LABEL = {
    "CN1": "CN1 stroma", "CN2": "CN2 tumor", "CN3": "CN3 inflam-stroma",
    "CN4": "CN4 tumor-stroma", "CN5": "CN5 dense-tumor", "CN6": "CN6 normal-epi",
    "CN7": "CN7 inflam-tumor", "CN8": "CN8 inflam",
}
CN_SHORT = {f"CN{i}": f"CN{i}" for i in range(1, 9)}


def panel_a_profile(ax):
    df = pd.read_csv(os.path.join(CN_DIR, "cn_profile_centers.csv"), index_col=0)
    im = ax.imshow(df.values, cmap="viridis", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(df.shape[1])); ax.set_xticklabels(df.columns, rotation=30, ha="right")
    ax.set_yticks(range(df.shape[0])); ax.set_yticklabels([CN_SHORT[c] for c in df.index])
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            v = df.iat[i, j]
            ax.text(j, i, f"{v:.2f}",
                    ha="center", va="center", fontsize=4,
                    color="white" if v > 0.5 else "#1A202C")
    ax.set_title("CN × PanNuke cell-type fraction\n(MiniBatchKMeans k=8)", fontsize=6)
    # Values are printed in each cell; omitting the colorbar keeps the top row legible.
    panel_label(ax, "a")


def panel_b_prevalence(ax):
    df = pd.read_csv(os.path.join(CN_DIR, "slide_cn_prevalence.csv"))
    df = df.sort_values(["metastasis", "CN1"], ascending=[True, False]).reset_index(drop=True)
    cn_cols = [f"CN{i}" for i in range(1, 9)]
    bottom = np.zeros(len(df))
    x = np.arange(len(df))
    for cn in cn_cols:
        ax.bar(x, df[cn].values, bottom=bottom, color=CN_PALETTE[cn], width=1.0,
               edgecolor="none", label=CN_LABEL[cn])
        bottom += df[cn].values
    # met / non-met separator
    n_non = (df["metastasis"] == "No").sum()
    ax.axvline(n_non - 0.5, color="k", lw=0.6)
    ax.text(n_non / 2, 1.02, "Non-met", ha="center", fontsize=5.5)
    ax.text((n_non + len(df)) / 2, 1.02, "Met", ha="center", fontsize=5.5)
    ax.set_ylim(0, 1.0); ax.set_xlim(-0.5, len(df) - 0.5)
    ax.set_xlabel(f"Slide (sorted by metastasis status, n={len(df)})")
    ax.set_ylabel("CN fraction")
    ax.set_xticks([])
    ax.legend(ncol=4, fontsize=4.2, loc="upper center", bbox_to_anchor=(0.5, -0.07),
              handlelength=0.8, columnspacing=0.6)
    ax.set_title("Per-slide CN prevalence", fontsize=6)
    panel_label(ax, "b")


def panel_c_gradcam_bar(ax):
    df = pd.read_csv(os.path.join(CN_DIR, "gradcam_link", "stats",
                                  "per_cn_vs_slide_baseline_grad_cam.csv"))
    df = df.sort_values("mean_delta", ascending=False).reset_index(drop=True)
    colors = [CN_PALETTE[c] for c in df["CN"]]
    y = np.arange(len(df))
    mean_delta = df["mean_delta"].to_numpy() * 1e6
    ax.barh(y, mean_delta, color=colors,
            edgecolor="#1A202C", linewidth=0.4, alpha=0.9)
    ax.axvline(0, color="k", lw=0.4)
    xmin = min(mean_delta.min() - 0.35, -1.55)
    xmax = max(mean_delta.max() + 0.60, 1.35)
    ax.set_xlim(xmin, xmax)
    p_x = xmax - 0.04
    for i, p in enumerate(df["p_bh"]):
        ax.text(p_x, i, format_pvalue(p), fontsize=4.2,
                va="center", ha="right")
    ax.set_yticks(y); ax.set_yticklabels([CN_SHORT[c] for c in df["CN"]])
    ax.set_xlabel("Mean delta Grad-CAM vs slide baseline (x10^-6)")
    ax.set_title("CN-level Grad-CAM lift\n(Wilcoxon, FDR-adjusted)", fontsize=6)
    ax.invert_yaxis()
    panel_label(ax, "c")


def panel_d_met_split(ax):
    df = pd.read_csv(os.path.join(CN_DIR, "gradcam_link", "cn_gradcam_by_metastasis.csv"))
    cns = [f"CN{i}" for i in range(1, 9)]
    width = 0.36
    x = np.arange(len(cns))
    non = df[df["metastasis"] == "No"].set_index("CN").reindex(cns)
    yes = df[df["metastasis"] == "Yes"].set_index("CN").reindex(cns)

    # convert raw Grad-CAM (e-7 magnitude) to z-score per CN for visualisation
    base_mean = non["grad_cam_mean"].values
    base_std = non["grad_cam_std"].values + 1e-12
    z_non = np.zeros_like(base_mean)
    z_yes = (yes["grad_cam_mean"].values - base_mean) / base_std

    ax.bar(x - width / 2, z_non, width=width, color="#5BC0DE", alpha=0.9,
           edgecolor="#1A202C", linewidth=0.4, label="Non-met (reference)")
    ax.bar(x + width / 2, z_yes, width=width, color="#D9534F", alpha=0.9,
           edgecolor="#1A202C", linewidth=0.4, label="Met (z vs non-met)")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xticks(x); ax.set_xticklabels(cns, rotation=0)
    ax.set_ylabel("Grad-CAM (met − non-met) / SD(non-met)")
    ax.set_title("CN × metastasis Grad-CAM separation", fontsize=6)
    ax.legend(fontsize=4.5, loc="lower left")
    panel_label(ax, "d")


def panel_e_overlap(ax):
    f = os.path.join(CN_DIR, "gradcam_link", "scanpy_link",
                     "current_stroma_cluster_cn_overlap.csv")
    df = pd.read_csv(f).set_index("leiden")
    # Current adata_stroma top/bottom Grad-CAM clusters.
    focus = [18, 19, 21, 8, 20, 16, 4, 7, 17, 2]
    rows = [r for r in focus if r in df.index]
    cn_cols = [f"CN{i}" for i in range(1, 9)]
    sub = df.loc[rows, [f"frac_{c}" for c in cn_cols]]
    im = ax.imshow(sub.values, cmap="YlGnBu", aspect="auto",
                   vmin=0, vmax=max(0.45, sub.values.max()))
    ax.set_xticks(range(sub.shape[1])); ax.set_xticklabels(cn_cols, rotation=30, ha="right")
    ax.set_yticks(range(sub.shape[0])); ax.set_yticklabels([f"L{r}" for r in rows])
    for i in range(sub.shape[0]):
        for j in range(sub.shape[1]):
            v = sub.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=4, color="white" if v > 0.28 else "#1A202C")
    for j, cn in enumerate(cn_cols):
        if cn in {"CN1", "CN3", "CN8"}:
            ax.add_patch(plt.Rectangle((j - 0.5, -0.5), 1, len(rows),
                                       fill=False, edgecolor="#1A202C",
                                       linewidth=0.7))
    ax.set_xlabel("Cellular Neighborhood")
    ax.set_ylabel("Stromal Leiden cluster")
    ax.set_title("Current stromal Leiden × CN fingerprint", fontsize=6)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cbar.set_label("fraction", fontsize=4.5); cbar.ax.tick_params(labelsize=4.2)
    panel_label(ax, "e")


def panel_f_top5_cn_dominance(ax):
    """For each top-5% Grad-CAM patch, identify the dominant CN of its cells
    and compare CN frequencies to the rest of patches.
    """
    import glob
    sidecar_path = os.path.join(os.path.dirname(OUT), "supp_s3_top5_cn_dominance.csv")
    if os.path.exists(sidecar_path):
        sidecar = pd.read_csv(sidecar_path)
        cns = [f"CN{i}" for i in range(1, 9)]
        sidecar = sidecar.set_index("CN").reindex(cns).reset_index()
        top_frac = sidecar["top5pct_frac"].to_numpy()
        rest_frac = sidecar["rest_frac"].to_numpy()
        x = np.arange(len(cns))
        w = 0.4
        ax.bar(x - w / 2, rest_frac * 100, width=w, color="#A0AEC0",
               edgecolor="#1A202C", linewidth=0.4, label="Rest patches")
        ax.bar(x + w / 2, top_frac * 100, width=w,
               color=[CN_PALETTE[c] for c in cns],
               edgecolor="#1A202C", linewidth=0.4, label="Top-5% Grad-CAM")
        for i, (r, t) in enumerate(zip(rest_frac, top_frac)):
            ax.text(i - w / 2, r * 100 + 0.4, f"{r * 100:.1f}", ha="center",
                    fontsize=4)
            ax.text(i + w / 2, t * 100 + 0.4, f"{t * 100:.1f}", ha="center",
                    fontsize=4)
        ax.set_xticks(x); ax.set_xticklabels(cns)
        ax.set_ylabel("Fraction of patches dominated by CN (%)")
        ax.set_title("Dominant CN of each patch:\ntop-5% Grad-CAM vs rest", fontsize=6)
        ax.legend(fontsize=4.5, loc="upper right")
        panel_label(ax, "f", x=-0.10)
        return

    comp = pd.read_parquet(PATCH_COMP_PATH)
    comp = comp[comp["n_total"] >= 30].copy()
    # we need per-patch dominant CN; iterate per slide
    cns = [f"CN{i}" for i in range(1, 9)]
    top_counts = {c: 0 for c in cns}
    rest_counts = {c: 0 for c in cns}
    n_top = 0; n_rest = 0
    for slide_id, sub in comp.groupby("slide_id"):
        pp = os.path.join(PER_CELL_DIR, slide_id + ".parquet")
        if not os.path.exists(pp):
            continue
        cells = pd.read_parquet(pp, columns=["x", "y", "CN"])
        cx = cells["x"].to_numpy(dtype=np.float32)
        cy = cells["y"].to_numpy(dtype=np.float32)
        cn = cells["CN"].to_numpy()
        order = np.argsort(cx)
        cx = cx[order]; cy = cy[order]; cn = cn[order]
        for _, row in sub.iterrows():
            px = float(row["x"]); py = float(row["y"])
            lo = np.searchsorted(cx, px); hi = np.searchsorted(cx, px + 1024)
            if hi <= lo:
                continue
            ys = cy[lo:hi]; cs = cn[lo:hi]
            mask = (ys >= py) & (ys < py + 1024)
            if not mask.any():
                continue
            kinds, counts = np.unique(cs[mask], return_counts=True)
            dom = str(kinds[counts.argmax()])
            if row["top5pct"]:
                top_counts[dom] = top_counts.get(dom, 0) + 1; n_top += 1
            else:
                rest_counts[dom] = rest_counts.get(dom, 0) + 1; n_rest += 1

    top_frac = np.array([top_counts.get(c, 0) / max(n_top, 1) for c in cns])
    rest_frac = np.array([rest_counts.get(c, 0) / max(n_rest, 1) for c in cns])

    x = np.arange(len(cns))
    w = 0.4
    ax.bar(x - w / 2, rest_frac * 100, width=w, color="#A0AEC0",
           edgecolor="#1A202C", linewidth=0.4, label="Rest patches")
    ax.bar(x + w / 2, top_frac * 100, width=w,
           color=[CN_PALETTE[c] for c in cns],
           edgecolor="#1A202C", linewidth=0.4, label="Top-5% Grad-CAM")
    for i, (r, t) in enumerate(zip(rest_frac, top_frac)):
        ax.text(i - w / 2, r * 100 + 0.4, f"{r * 100:.1f}", ha="center",
                fontsize=4)
        ax.text(i + w / 2, t * 100 + 0.4, f"{t * 100:.1f}", ha="center",
                fontsize=4)
    ax.set_xticks(x); ax.set_xticklabels(cns)
    ax.set_ylabel("Fraction of patches dominated by CN (%)")
    ax.set_title("Dominant CN of each patch:\ntop-5% Grad-CAM vs rest", fontsize=6)
    ax.legend(fontsize=4.5, loc="upper right")
    # save sidecar table
    sidecar = pd.DataFrame({"CN": cns,
                            "rest_frac": rest_frac, "top5pct_frac": top_frac,
                            "rest_n": [rest_counts.get(c, 0) for c in cns],
                            "top5_n": [top_counts.get(c, 0) for c in cns]})
    sidecar.to_csv(os.path.join(os.path.dirname(OUT),
                                "supp_s3_top5_cn_dominance.csv"), index=False)
    panel_label(ax, "f", x=-0.10)


def main():
    setup_paper_style()
    fig = plt.figure(figsize=(FIG_FULL_WIDTH, FIG_FULL_HEIGHT * 1.48))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.0, 1.08],
                          hspace=0.78, wspace=1.25)
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_c = fig.add_subplot(gs[0, 2:4])
    ax_d = fig.add_subplot(gs[0, 4:6])
    ax_b = fig.add_subplot(gs[1, 0:4])
    ax_e = fig.add_subplot(gs[1, 4:6])
    ax_f = fig.add_subplot(gs[2, 0:6])

    panel_a_profile(ax_a)
    panel_c_gradcam_bar(ax_c)
    panel_d_met_split(ax_d)
    panel_b_prevalence(ax_b)
    panel_e_overlap(ax_e)
    panel_f_top5_cn_dominance(ax_f)

    savefig_paper(fig, OUT)
    plt.close(fig)


if __name__ == "__main__":
    main()

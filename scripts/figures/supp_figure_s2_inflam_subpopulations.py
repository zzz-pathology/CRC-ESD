"""Supplementary Figure S2 — inflammatory cell subpopulations."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.lines import Line2D
from scipy import stats as sstats

from figure_utils import (
    setup_paper_style, panel_label, savefig_paper,
    FIG_FULL_WIDTH, FIG_FULL_HEIGHT, format_pvalue,
    plot_topk_gradcam_density, subsample_embedding,
)
from _celltype_figure_helpers import (
    load_adata, cluster_mean_gradcam, choose_top_bottom,
    per_sample_high_low_df, load_feature_comparison, select_top_differential,
    sample_high_attention_patches, umap_palette, add_distance_panel,
)

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
OUT = os.path.join(BASE, "3_paper", "figure", "version3",
                   "supp_figure_s2_inflam_subpopulations")
DIST_CSV = os.path.join(BASE, "2_result", "7_scMTOP", "4_scanpy_analysis",
                        "tables", "inflam_distance_to_tumor.csv")

CT_KEY = "inflam"
CT_DISPLAY = "Inflammatory"
MET_SLIDES = ["1079179-4-42025-06-14_04_04_28",
              "1034029-2-22025-06-14_04_13_35",
              "1004393-4-42025-06-13_22_24_56"]
NONMET_SLIDES = ["1227242-5-52025-07-01_04_51_22",
                 "771901-21-212025-06-13_18_34_11",
                 "1197164-8-82025-07-01_03_46_19"]


def short_feature_label(name):
    return (name.replace("Morph_", "M_")
                .replace("Texture_", "Tex_")
                .replace("Graph_", "G_")
                .replace("MajorAxisLength", "MajorAxis")
                .replace("CellEccentricities", "Eccentricity")
                .replace("ClusteringCoefficient", "ClusterCoef")
                .replace("HarmonicCentrality", "HarmCent")
                .replace("meanEdgeLength", "EdgeLen")
                .replace("minEdgeLength", "MinEdge")
                .replace("maxEdgeLength", "MaxEdge")
                .replace("Degrees", "Deg")
                .replace("Closeness", "Close")
                .replace("Coreness", "Core"))


def panel_a(ax, adata):
    palette = umap_palette(adata)
    umap = adata.obsm["X_umap"]
    labels = adata.obs["leiden"].astype(str).astype(int).values
    rng = np.random.default_rng(0)
    if umap.shape[0] > 80000:
        idx = rng.choice(umap.shape[0], 80000, replace=False)
        umap = umap[idx]; labels = labels[idx]
    order = rng.permutation(len(labels))
    ax.scatter(umap[order, 0], umap[order, 1], s=0.4,
               c=[palette[l] for l in labels[order]],
               alpha=0.65, linewidths=0, rasterized=True)
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
    ax.set_title(f"{CT_DISPLAY} cells – {labels.max() + 1} Leiden clusters\n(n = {adata.n_obs:,})")
    panel_label(ax, "a")
    handles = [Line2D([0], [0], marker="o", linestyle="", color=palette[i],
                      markersize=2.2, label=str(i))
               for i in range(int(labels.max() + 1))]
    ax.legend(handles=handles, ncol=6, fontsize=4.0, loc="lower right",
              handlelength=0.6, handletextpad=0.2,
              columnspacing=0.4, borderaxespad=0.2)


def panel_b(ax, adata):
    umap = adata.obsm["X_umap"]
    scores = adata.obs["patch_grad_cam_scores_normalized"].values
    emb, s = subsample_embedding(np.asarray(umap), np.asarray(scores), 150000)
    plot_topk_gradcam_density(ax, emb, s, k=0.05)
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
    ax.set_title("Top-5% Grad-CAM density")
    panel_label(ax, "b")


def panel_c(ax, adata, cluster_order):
    features = [
        "Morph_Elongation", "Morph_MajorAxisLength", "Morph_CellEccentricities",
        "Morph_CurvStd",
        "Texture_Contrast", "Texture_Entropy", "Texture_Homogeneity", "Texture_ASM",
        "Graph_I-I_Degrees", "Graph_I-I_Closeness",
        "Graph_I-I_ClusteringCoefficient", "Graph_I-I_Coreness",
        "Graph_T-I_Degrees", "Graph_T-I_Closeness",
        "Graph_I-I_Nsubgraph", "Graph_I-I_meanEdgeLength",
    ]
    available = [f for f in features if f in adata.var_names]
    df = adata.obs[["leiden"]].copy()
    df["leiden"] = df["leiden"].astype(str).astype(int)
    X = adata[:, available].X
    if hasattr(X, "toarray"):
        X = X.toarray()
    Xn = (X - np.nanmean(X, axis=0)) / (np.nanstd(X, axis=0) + 1e-9)

    n_feat = len(available); n_clu = len(cluster_order)
    means = np.zeros((n_feat, n_clu))
    fracs = np.zeros((n_feat, n_clu))
    for j, c in enumerate(cluster_order):
        mask = df["leiden"].values == c
        sub = Xn[mask]
        if sub.shape[0] == 0:
            continue
        means[:, j] = np.nanmean(sub, axis=0)
        fracs[:, j] = (sub > 0.5).mean(axis=0)

    for j in range(n_clu):
        for i in range(n_feat):
            ax.scatter(j, i, s=fracs[i, j] * 30 + 1,
                       c=[means[i, j]], cmap="RdBu_r",
                       vmin=-1.5, vmax=1.5, linewidths=0.15, edgecolors="#333")
    ax.set_xticks(range(n_clu))
    ax.set_xticklabels([str(c) for c in cluster_order], fontsize=4.2, rotation=0)
    ax.set_yticks(range(n_feat))
    ax.set_yticklabels([short_feature_label(f) for f in available], fontsize=4.5)
    ax.set_xlabel(f"{CT_DISPLAY} Leiden cluster (sorted by mean Grad-CAM)")
    ax.invert_yaxis()
    ax.set_title("Representative feature expression × cluster")
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    sm = ScalarMappable(norm=Normalize(-1.5, 1.5), cmap="RdBu_r"); sm.set_array([])
    cbar = ax.figure.colorbar(sm, ax=ax, fraction=0.018, pad=0.01)
    cbar.set_label("z-score", fontsize=4.5); cbar.ax.tick_params(labelsize=4.2)
    panel_label(ax, "c")


def panel_d(ax, samples_df, top_ids, bot_ids):
    long = samples_df.reset_index().melt(
        id_vars=["sample_name", "metastasis_binary"],
        value_vars=["mean_top", "mean_bot"], var_name="bin", value_name="grad_cam")
    bp_data = [long[long["bin"] == "mean_top"]["grad_cam"].values,
               long[long["bin"] == "mean_bot"]["grad_cam"].values]
    bp = ax.boxplot(bp_data, positions=[0, 1], widths=0.55, patch_artist=True,
                    showfliers=False,
                    medianprops=dict(color="#1A202C", lw=0.6))
    for patch, c in zip(bp["boxes"], ["#C53030", "#2C5282"]):
        patch.set_facecolor(c); patch.set_alpha(0.5)
        patch.set_edgecolor("#1A202C"); patch.set_linewidth(0.4)
    rng = np.random.default_rng(0)
    for i, vals in enumerate(bp_data):
        jitter = rng.normal(0, 0.06, size=len(vals))
        ax.scatter(i + jitter, vals, s=4, c="#2D3748", alpha=0.6,
                   linewidths=0, rasterized=True)
    for _, row in samples_df.iterrows():
        ax.plot([0, 1], [row["mean_top"], row["mean_bot"]], color="#A0AEC0",
                lw=0.18, alpha=0.5)
    p = sstats.mannwhitneyu(bp_data[0], bp_data[1], alternative="two-sided").pvalue
    yh = max(np.nanmax(bp_data[0]), np.nanmax(bp_data[1]))
    ax.plot([0, 0, 1, 1], [yh * 1.02, yh * 1.06, yh * 1.06, yh * 1.02], lw=0.5, c="k")
    ax.text(0.5, yh * 1.08, format_pvalue(p), ha="center", fontsize=5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Top-5\n{top_ids}", f"Bottom-5\n{bot_ids}"], fontsize=4.2)
    ax.set_ylabel("Per-sample mean Grad-CAM (z-score)")
    ax.set_title(f"High- vs low-attention {CT_DISPLAY.lower()} clusters")
    panel_label(ax, "d")


def panel_e(ax, feat_df):
    top = select_top_differential(feat_df, n=10).iloc[::-1]
    y = np.arange(len(top))
    delta = top["delta"].values
    colors = ["#C53030" if d > 0 else "#2C5282" for d in delta]
    ax.barh(y, delta, color=colors, alpha=0.85, edgecolor="#1A202C", linewidth=0.3)
    ax.axvline(0, color="k", lw=0.4)
    for i, p in enumerate(top["u_pvalue"].values):
        mark = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        ax.text(delta[i] + np.sign(delta[i]) * (abs(delta).max() * 0.02), i,
                mark, fontsize=4.5, va="center",
                color="#1A202C" if p < 0.05 else "#999")
    ax.set_yticks(y)
    ax.set_yticklabels([short_feature_label(f)[:22] for f in top["feature"].values],
                       fontsize=4.2)
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", labelleft=False, labelright=True, pad=1)
    ax.set_xlabel("Mean diff (met − non-met)")
    ax.set_title(f"Top-10 differential {CT_DISPLAY.lower()} features")
    panel_label(ax, "e")


def panel_patches(fig, gs_section, slides, label, color, letter):
    for r, slide in enumerate(slides):
        paths = sample_high_attention_patches([slide], k_per_slide=3)
        for c, path in enumerate(paths):
            ax = fig.add_subplot(gs_section[r, c])
            if path is not None and os.path.exists(path):
                ax.imshow(mpimg.imread(path))
            else:
                ax.text(0.5, 0.5, "(missing)", ha="center", va="center")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color(color); sp.set_linewidth(0.6)
            if r == 0 and c == 0:
                panel_label(ax, letter, x=-0.06, y=1.04)
            if r == 0 and c == 1:
                ax.set_title(label, fontsize=5.5, color=color)


def main():
    setup_paper_style()
    print(f"Loading {CT_KEY} adata…")
    adata = load_adata(CT_KEY)
    stats = cluster_mean_gradcam(adata)
    top, bot = choose_top_bottom(stats, k=5, min_cells=300)
    print(f"  top-5 clusters: {top}")
    print(f"  bot-5 clusters: {bot}")
    samples_df = per_sample_high_low_df(adata, top, bot)
    feat_df = load_feature_comparison(CT_KEY)
    cluster_order = stats.index.tolist()

    fig = plt.figure(figsize=(FIG_FULL_WIDTH, FIG_FULL_HEIGHT * 1.20))
    gs = fig.add_gridspec(4, 6, height_ratios=[1.0, 1.05, 0.95, 1.0],
                          hspace=0.55, wspace=0.78)
    ax_a = fig.add_subplot(gs[0, 0:2]); panel_a(ax_a, adata)
    ax_b = fig.add_subplot(gs[0, 2:4]); panel_b(ax_b, adata)
    ax_d = fig.add_subplot(gs[0, 4:6]); panel_d(ax_d, samples_df, top, bot)
    ax_c = fig.add_subplot(gs[1, 0:4]); panel_c(ax_c, adata, cluster_order)
    ax_e = fig.add_subplot(gs[1, 4:6]); panel_e(ax_e, feat_df)
    ax_h = fig.add_subplot(gs[2, 0:6])
    add_distance_panel(ax_h, DIST_CSV, top, bot,
                       xlabel="Inflammatory Leiden cluster",
                       ylabel="Median distance to nearest tumor cell (µm)",
                       title="Spatial proximity to tumor per inflammatory cluster",
                       letter="h")
    gs_met = gs[3, 0:3].subgridspec(3, 3, hspace=0.10, wspace=0.10)
    gs_non = gs[3, 3:6].subgridspec(3, 3, hspace=0.10, wspace=0.10)
    panel_patches(fig, gs_met, MET_SLIDES,
                  "High Grad-CAM patches – Metastasis", "#C53030", "f")
    panel_patches(fig, gs_non, NONMET_SLIDES,
                  "High Grad-CAM patches – Non-metastasis", "#2C5282", "g")

    savefig_paper(fig, OUT)
    plt.close(fig)


if __name__ == "__main__":
    main()

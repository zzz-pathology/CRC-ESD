"""Figure 5 — high-attention stromal niche and its cellular-neighborhood signature.

Eight panels:
  (a) Stromal UMAP colored by 23 Leiden clusters
  (b) Kernel-density heatmap of the top-5% Grad-CAM stromal cells on the same UMAP
  (c) Cluster evidence map: Grad-CAM vs distance-to-tumor, colored by high-GC CN fraction
  (d) Per-sample boxplot of top-5 vs bottom-5 high/low-attention clusters
  (e) Stromal Leiden × CN fingerprint heatmap for top/bottom clusters
  (f) Top-vs-bottom neighborhood composition summary
  (g) Dotplot of representative morphology / texture / graph features × clusters
  (h) Per-cluster median distance-to-nearest-tumor (peritumoral evidence)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats as sstats

from figure_utils import (
    setup_paper_style, panel_label, savefig_paper,
    FIG_FULL_WIDTH, FIG_FULL_HEIGHT,
    CN_PALETTE, format_pvalue,
    plot_topk_gradcam_density, subsample_embedding,
)
from _celltype_figure_helpers import (
    load_adata, cluster_mean_gradcam, choose_top_bottom,
    per_sample_high_low_df, umap_palette, add_distance_panel,
)

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
OUT = os.path.join(BASE, "3_paper", "figure", "version3",
                   "figure5_stromal_subpopulations")
DIST_CSV = os.path.join(BASE, "2_result", "7_scMTOP", "4_scanpy_analysis",
                        "tables", "stroma_distance_to_tumor.csv")
CN_OVERLAP_CSV = os.path.join(
    BASE, "2_result", "7_scMTOP", "5_cellular_neighborhoods",
    "gradcam_link", "scanpy_link", "current_stroma_cluster_cn_overlap.csv")
EVIDENCE_CSV = os.path.join(BASE, "3_paper", "figure", "version3",
                            "figure5_stromal_neighborhood_evidence.csv")
NEIGHBOR_SUMMARY_CSV = os.path.join(BASE, "3_paper", "figure", "version3",
                                    "figure5_top_bottom_neighborhood_summary.csv")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

CT_KEY = "stroma"
CT_DISPLAY = "Stromal"
CN_COLS = [f"CN{i}" for i in range(1, 9)]
HIGH_GC_CNS = ["CN1", "CN3", "CN8"]
TUMOR_CORE_CNS = ["CN2", "CN5"]
CN_LABEL_SHORT = {
    "CN1": "CN1\nstroma",
    "CN2": "CN2\ntumor",
    "CN3": "CN3\ninflam-\nstroma",
    "CN4": "CN4\ntumor-\nstroma",
    "CN5": "CN5\ndense\ntumor",
    "CN6": "CN6\nnormal\nepi",
    "CN7": "CN7\ninflam-\ntumor",
    "CN8": "CN8\ninflam",
}


def panel_a_umap(ax, adata):
    palette = umap_palette(adata)
    umap = adata.obsm["X_umap"]
    labels = adata.obs["leiden"].astype(str).astype(int).values
    rng = np.random.default_rng(0)
    if umap.shape[0] > 50000:
        idx = rng.choice(umap.shape[0], 50000, replace=False)
        umap = umap[idx]; labels = labels[idx]
    order = rng.permutation(len(labels))
    ax.scatter(umap[order, 0], umap[order, 1], s=0.6,
               c=[palette[l] for l in labels[order]],
               alpha=0.7, linewidths=0, rasterized=True)
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
    ax.set_title(f"{CT_DISPLAY} cells – Leiden clusters\n(n = {adata.n_obs:,}; {labels.max() + 1} clusters)")
    panel_label(ax, "a")
    # cluster legend split in two columns
    handles = [Line2D([0], [0], marker="o", linestyle="", color=palette[i],
                      markersize=2.4, label=str(i))
               for i in range(int(labels.max() + 1))]
    ax.legend(handles=handles, ncol=4, fontsize=4.2, loc="lower right",
              handlelength=0.6, handletextpad=0.2,
              columnspacing=0.4, borderaxespad=0.2)


def panel_b_density(ax, adata):
    umap = adata.obsm["X_umap"]
    scores = adata.obs["patch_grad_cam_scores_normalized"].values
    emb, s = subsample_embedding(np.asarray(umap), np.asarray(scores), 100000)
    plot_topk_gradcam_density(ax, emb, s, k=0.05)
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
    ax.set_title(f"Top-5% Grad-CAM density\n(magma; grey = all cells)")
    panel_label(ax, "b")


def load_neighborhood_evidence(adata, stats):
    """Merge current stromal cluster Grad-CAM, CN fingerprint, and distance."""
    if not os.path.exists(CN_OVERLAP_CSV):
        raise FileNotFoundError(
            f"{CN_OVERLAP_CSV} missing. Run compute_current_cn_overlap.py first.")
    cn = pd.read_csv(CN_OVERLAP_CSV)
    dist = pd.read_csv(DIST_CSV)
    ev = cn.merge(dist[["leiden", "median_um", "mean_um", "q25_um", "q75_um"]],
                  on="leiden", how="left")
    ev = ev[ev["leiden"].isin(stats.index)].copy()
    ev = ev.set_index("leiden")
    ev["cluster_n_total"] = stats["count"].reindex(ev.index).astype(int)
    ev["gc_norm_mean_current"] = stats["mean"].reindex(ev.index)
    ev["gc_rank_current"] = ev["gc_norm_mean_current"].rank(
        ascending=False, method="first").astype(int)

    # Representative feature means for audit and text support.
    features = [
        "Morph_Elongation", "Morph_MajorAxisLength", "Morph_CellEccentricities",
        "Texture_Contrast", "Texture_Entropy", "Texture_Homogeneity",
        "Graph_S-S_Degrees", "Graph_S-S_Coreness", "Graph_S-S_Closeness",
        "Graph_T-S_Degrees", "Graph_T-S_Closeness", "Graph_I-S_Degrees",
    ]
    available = [f for f in features if f in adata.var_names]
    X = adata[:, available].X
    if hasattr(X, "toarray"):
        X = X.toarray()
    labels = adata.obs["leiden"].astype(str).astype(int).values
    for i, feature in enumerate(available):
        means = pd.Series(X[:, i]).groupby(labels).mean()
        ev[f"mean_{feature}"] = means.reindex(ev.index)

    ev = ev.sort_values("gc_norm_mean_current", ascending=False)
    ev.reset_index().to_csv(EVIDENCE_CSV, index=False)
    return ev


def _top_bottom_flag(cluster_id, top_ids, bot_ids):
    if cluster_id in top_ids:
        return "Top-attention"
    if cluster_id in bot_ids:
        return "Bottom-attention"
    return "Other"


def panel_c_evidence_map(ax, ev, top_ids, bot_ids):
    """Map stromal clusters by physical distance, Grad-CAM and high-GC CN fraction."""
    df = ev.reset_index().copy()
    sizes = (np.sqrt(df["n_cells_joined"].clip(lower=1)) * 0.28).clip(6, 52)
    sc = ax.scatter(
        df["median_um"], df["gc_norm_mean_current"],
        s=sizes,
        c=df["frac_highGC"],
        cmap="viridis",
        vmin=df["frac_highGC"].min(),
        vmax=df["frac_highGC"].max(),
        alpha=0.86,
        edgecolors="#1A202C",
        linewidths=0.25,
        rasterized=True,
    )
    ax.axhline(0, color="#A0AEC0", lw=0.5, ls="--")
    ax.axvspan(45, 55, color="#F6E05E", alpha=0.25, zorder=0)
    for _, row in df.iterrows():
        cid = int(row["leiden"])
        if cid in top_ids or cid in bot_ids:
            ax.text(row["median_um"] + 0.5, row["gc_norm_mean_current"],
                    str(cid), fontsize=4.8, va="center", ha="left")
    ax.set_xlabel("Median distance to nearest tumor cell (µm)")
    ax.set_ylabel("Cluster mean Grad-CAM (z-score)")
    ax.set_title("Grad-CAM peaks in a 45-55 µm stromal band")
    cbar = ax.figure.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
    cbar.set_label("Fraction in CN1+CN3+CN8", fontsize=4.5)
    cbar.ax.tick_params(labelsize=4.2)
    ax.text(0.98, 0.03, "45-55 µm band", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=4.7)
    panel_label(ax, "c", x=-0.22, y=1.12)


def panel_c_dotplot(ax, adata, cluster_order):
    """Dotplot of representative features × clusters."""
    features = [
        "Morph_Elongation", "Morph_MajorAxisLength", "Morph_CellEccentricities",
        "Morph_CurvStd",
        "Texture_Contrast", "Texture_Entropy", "Texture_Homogeneity", "Texture_ASM",
        "Graph_S-S_Degrees", "Graph_S-S_Closeness",
        "Graph_S-S_ClusteringCoefficient", "Graph_S-S_Coreness",
        "Graph_T-S_Degrees", "Graph_T-S_Closeness",
        "Graph_I-S_Degrees", "Graph_S-S_meanEdgeLength",
    ]
    available = [f for f in features if f in adata.var_names]
    if len(available) < 6:
        ax.text(0.5, 0.5, "(insufficient feature columns in adata)",
                ha="center", va="center"); return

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

    # dot scatter
    for j in range(n_clu):
        for i in range(n_feat):
            ax.scatter(j, i, s=fracs[i, j] * 32 + 1,
                       c=[means[i, j]], cmap="RdBu_r",
                       vmin=-1.5, vmax=1.5, linewidths=0.2, edgecolors="#333")
    ax.set_xticks(range(n_clu))
    ax.set_xticklabels([str(c) for c in cluster_order], fontsize=4.5, rotation=0)
    ax.set_yticks(range(n_feat))
    ax.set_yticklabels([f.replace("Morph_", "M_").replace("Texture_", "Tex_")
                        .replace("Graph_", "G_")
                        for f in available], fontsize=4.5)
    ax.set_xlabel("Stromal Leiden cluster (sorted by mean Grad-CAM)")
    ax.invert_yaxis()
    ax.set_title("Morphology / graph feature fingerprint")
    # colorbar legend (manual)
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    sm = ScalarMappable(norm=Normalize(-1.5, 1.5), cmap="RdBu_r")
    sm.set_array([])
    cbar = ax.figure.colorbar(sm, ax=ax, fraction=0.02, pad=0.01)
    cbar.set_label("z-score", fontsize=4.5)
    cbar.ax.tick_params(labelsize=4.2)
    panel_label(ax, "g")


def panel_d_boxplot(ax, samples_df, top_ids, bot_ids):
    """Per-sample boxplot: mean Grad-CAM in TOP vs BOTTOM clusters."""
    long = samples_df.reset_index().melt(
        id_vars=["sample_name", "metastasis_binary"],
        value_vars=["mean_top", "mean_bot"],
        var_name="bin", value_name="grad_cam")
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
    # paired lines
    pivot = samples_df.copy()
    for _, row in pivot.iterrows():
        ax.plot([0, 1], [row["mean_top"], row["mean_bot"]], color="#A0AEC0",
                lw=0.18, alpha=0.5)

    # Mann-Whitney U test
    p = sstats.mannwhitneyu(bp_data[0], bp_data[1], alternative="two-sided").pvalue
    yh = max(np.nanmax(bp_data[0]), np.nanmax(bp_data[1]))
    ax.plot([0, 0, 1, 1], [yh * 1.02, yh * 1.06, yh * 1.06, yh * 1.02],
            lw=0.5, c="k")
    ax.text(0.5, yh * 1.08, format_pvalue(p), ha="center", fontsize=5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Top-5\n{top_ids}", f"Bottom-5\n{bot_ids}"], fontsize=4.5)
    ax.set_ylabel("Per-sample mean Grad-CAM (z-score)")
    ax.set_title("High- vs low-attention stromal clusters")
    panel_label(ax, "d")


def panel_e_cn_fingerprint(ax, ev, top_ids, bot_ids):
    rows = top_ids + bot_ids
    sub = ev.loc[rows, [f"frac_{c}" for c in CN_COLS]]
    im = ax.imshow(sub.values * 100, cmap="YlGnBu", aspect="auto",
                   vmin=0, vmax=max(45, float((sub.values * 100).max())))
    ax.set_xticks(range(len(CN_COLS)))
    ax.set_xticklabels([CN_LABEL_SHORT[c] for c in CN_COLS], fontsize=4.1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"L{r} {'↑' if r in top_ids else '↓'}" for r in rows],
                       fontsize=4.5)
    for i in range(sub.shape[0]):
        for j in range(sub.shape[1]):
            v = sub.iat[i, j] * 100
            ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                    fontsize=4.0, color="white" if v > 30 else "#1A202C")
    for j, cn in enumerate(CN_COLS):
        if cn in HIGH_GC_CNS:
            ax.add_patch(plt.Rectangle((j - 0.5, -0.5), 1, len(rows),
                                       fill=False, edgecolor="#1A202C",
                                       linewidth=0.7))
    ax.set_title("Current stromal Leiden × CN fingerprint")
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.035, pad=0.01)
    cbar.set_label("cells in CN (%)", fontsize=4.5)
    cbar.ax.tick_params(labelsize=4.2)
    panel_label(ax, "e")


def panel_f_neighborhood_summary(ax, ev, top_ids, bot_ids):
    metrics = [
        ("High-GC\nCN1+3+8", "frac_highGC"),
        ("Tumor-core\nCN2+5", "frac_tumor_core"),
        ("CN1\nstroma", "frac_CN1"),
        ("CN5\ndense tumor", "frac_CN5"),
    ]
    records = []
    x = np.arange(len(metrics))
    w = 0.36
    top_vals = []
    bot_vals = []
    pvals = []
    for label, col in metrics:
        a = ev.loc[top_ids, col].astype(float)
        b = ev.loc[bot_ids, col].astype(float)
        top_vals.append(a.mean() * 100)
        bot_vals.append(b.mean() * 100)
        p = sstats.mannwhitneyu(a, b, alternative="two-sided").pvalue
        pvals.append(p)
        records.append({
            "metric": col,
            "top_mean_percent": a.mean() * 100,
            "bottom_mean_percent": b.mean() * 100,
            "mw_pvalue": p,
            "top_clusters": ",".join(map(str, top_ids)),
            "bottom_clusters": ",".join(map(str, bot_ids)),
        })
    pd.DataFrame(records).to_csv(NEIGHBOR_SUMMARY_CSV, index=False)

    ax.bar(x - w / 2, top_vals, width=w, color="#C53030", alpha=0.72,
           edgecolor="#1A202C", linewidth=0.4, label="Top-attention")
    ax.bar(x + w / 2, bot_vals, width=w, color="#2C5282", alpha=0.72,
           edgecolor="#1A202C", linewidth=0.4, label="Bottom-attention")
    for i, p in enumerate(pvals):
        y = max(top_vals[i], bot_vals[i]) + 2.0
        ax.plot([i - w / 2, i - w / 2, i + w / 2, i + w / 2],
                [y, y + 1, y + 1, y], color="k", lw=0.4)
        ax.text(i, y + 1.4, format_pvalue(p), ha="center", fontsize=4.2)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=4.2)
    ax.set_ylabel("")
    ax.set_ylim(0, max(top_vals + bot_vals) + 10)
    ax.set_title("Top clusters are CN1/3/8-enriched")
    ax.legend(fontsize=4.5, loc="upper left")
    panel_label(ax, "f")


def main():
    setup_paper_style()
    print("Loading stromal adata…")
    adata = load_adata(CT_KEY)
    print(f"  shape: {adata.shape}")

    stats = cluster_mean_gradcam(adata)
    top, bot = choose_top_bottom(stats, k=5, min_cells=300)
    print(f"  top-5 clusters: {top}")
    print(f"  bot-5 clusters: {bot}")

    samples_df = per_sample_high_low_df(adata, top, bot)
    ev = load_neighborhood_evidence(adata, stats)
    cluster_order = stats.index.tolist()  # sorted desc by mean

    fig = plt.figure(figsize=(FIG_FULL_WIDTH, FIG_FULL_HEIGHT * 1.34),
                     constrained_layout=False)
    if hasattr(fig, "set_layout_engine"):
        fig.set_layout_engine("none")
    gs = fig.add_gridspec(4, 6, height_ratios=[1.0, 0.95, 1.05, 0.9],
                          hspace=0.72, wspace=0.82)
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2:4])
    ax_c = fig.add_subplot(gs[0, 4:6])
    ax_d = fig.add_subplot(gs[1, 0:2])
    ax_e = fig.add_subplot(gs[1, 2:4])
    ax_f = fig.add_subplot(gs[1, 4:6])
    ax_g = fig.add_subplot(gs[2, 0:6])
    ax_h = fig.add_subplot(gs[3, 0:6])

    panel_a_umap(ax_a, adata)
    panel_b_density(ax_b, adata)
    panel_c_evidence_map(ax_c, ev, top, bot)
    panel_d_boxplot(ax_d, samples_df, top, bot)
    panel_e_cn_fingerprint(ax_e, ev, top, bot)
    panel_f_neighborhood_summary(ax_f, ev, top, bot)
    panel_c_dotplot(ax_g, adata, cluster_order)
    add_distance_panel(ax_h, DIST_CSV, top, bot,
                       xlabel="Stromal Leiden cluster",
                       ylabel="Median distance to nearest tumor cell (µm)",
                       title="Spatial proximity to tumor per stromal cluster",
                       letter="h")

    if hasattr(fig, "set_layout_engine"):
        fig.set_layout_engine("none")
    savefig_paper(fig, OUT, disable_layout=True)
    plt.close(fig)


if __name__ == "__main__":
    main()


"""Shared helpers for Figure 5 / Supp S1 / Supp S2 (per-cell-type sub-population
analysis). Each main figure differs only in (a) cell-type and (b) hard-coded patch
choices, so logic is centralised here.

Public API:
  - load_adata(ct_key)
  - get_cluster_order_by_gradcam(adata)
  - choose_top_bottom(adata, k=5)
  - per_sample_high_low_df(adata, top, bottom)
  - load_feature_comparison(ct_key)
  - sample_patches_for_high_clusters(ct_key, top_clusters, met_label, n_slides=3, k_per_slide=3)
"""
from __future__ import annotations

import os
import glob
import anndata as ad
import numpy as np
import pandas as pd

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
SCANPY_DIR = os.path.join(BASE, "2_result", "7_scMTOP", "4_scanpy_analysis")
STATS_DIR = os.path.join(BASE, "2_result", "7_scMTOP", "3_statistics", "tables")
HEATMAP_DIR = os.path.join(BASE, "2_result", "5_Advanced_Heatmaps", "heatmaps")


def load_adata(ct_key):
    path = os.path.join(SCANPY_DIR, "adata", f"adata_{ct_key}.h5ad")
    return ad.read_h5ad(path)


def cluster_mean_gradcam(adata, score_col="patch_grad_cam_scores_normalized"):
    df = adata.obs[["leiden", score_col]].copy()
    df["leiden"] = df["leiden"].astype(str).astype(int)
    grp = df.groupby("leiden")[score_col]
    return grp.agg(["mean", "median", "count"]).sort_values("mean", ascending=False)


def choose_top_bottom(cluster_stats, k=5, min_cells=300):
    """Return top-k and bottom-k cluster IDs (ints), filtering by min_cells."""
    valid = cluster_stats[cluster_stats["count"] >= min_cells]
    top = valid.head(k).index.tolist()
    bot = valid.tail(k).index.tolist()
    return top, bot


def per_sample_high_low_df(adata, top, bottom,
                            score_col="patch_grad_cam_scores_normalized"):
    """For each sample, compute mean Grad-CAM in TOP clusters vs BOTTOM clusters.

    Returns DataFrame: sample_name, metastasis_binary, mean_top, mean_bot.
    """
    df = adata.obs[["sample_name", "metastasis_binary", "leiden", score_col]].copy()
    df["leiden"] = df["leiden"].astype(str).astype(int)
    df[score_col] = pd.to_numeric(df[score_col], errors="coerce")

    is_top = df["leiden"].isin(top)
    is_bot = df["leiden"].isin(bottom)

    g_top = df[is_top].groupby(
        "sample_name", observed=True)[score_col].mean().rename("mean_top")
    g_bot = df[is_bot].groupby(
        "sample_name", observed=True)[score_col].mean().rename("mean_bot")
    met = df.drop_duplicates(subset="sample_name").set_index("sample_name")[
        "metastasis_binary"]
    out = pd.concat([g_top, g_bot, met], axis=1).dropna(how="any")
    return out


def load_feature_comparison(ct_key):
    path = os.path.join(STATS_DIR, f"{ct_key}_features_comparison.csv")
    return pd.read_csv(path)


def select_top_differential(df, n=10):
    df = df.copy()
    df = df.sort_values("u_pvalue", ascending=True).head(n)
    df["delta"] = df["group1_mean"] - df["group0_mean"]   # met - non-met
    return df


def umap_palette(adata):
    from figure_utils import get_cluster_palette
    n = adata.obs["leiden"].astype(str).astype(int).max() + 1
    return get_cluster_palette(int(n))


def add_distance_panel(ax, csv_path, top_ids, bot_ids, xlabel, ylabel,
                       title, letter):
    """Reusable panel-h style bar chart: per-cluster median distance + IQR.

    Used by Fig 5 (stroma → tumor), Supp S1 (tumor → stroma), Supp S2
    (inflam → tumor).
    """
    import os
    import numpy as np
    from scipy import stats as sstats
    from matplotlib.patches import Patch
    from figure_utils import format_pvalue, panel_label

    if not os.path.exists(csv_path):
        ax.text(0.5, 0.5, "(distance CSV missing)",
                ha="center", va="center"); return
    df = pd.read_csv(csv_path).sort_values("leiden").reset_index(drop=True)
    x = np.arange(len(df))
    bars = ax.bar(x, df["median_um"], width=0.78, color="#A0AEC0",
                  edgecolor="#1A202C", linewidth=0.3)
    for cid, bar in zip(df["leiden"], bars):
        if cid in top_ids:
            bar.set_color("#C53030"); bar.set_edgecolor("#1A202C")
        elif cid in bot_ids:
            bar.set_color("#2C5282"); bar.set_edgecolor("#1A202C")
    err_lo = (df["median_um"] - df["q25_um"]).clip(lower=0)
    err_hi = (df["q75_um"] - df["median_um"]).clip(lower=0)
    ax.errorbar(x, df["median_um"], yerr=[err_lo, err_hi],
                fmt="none", color="#1A202C", lw=0.3, capsize=1)
    top_med = df[df["leiden"].isin(top_ids)]["median_um"].values
    bot_med = df[df["leiden"].isin(bot_ids)]["median_um"].values
    if len(top_med) and len(bot_med):
        p = sstats.mannwhitneyu(top_med, bot_med, alternative="two-sided").pvalue
        ax.text(0.04, 0.96, f"top vs bottom MW {format_pvalue(p)}",
                transform=ax.transAxes, fontsize=4.8, va="top")
    ax.set_xticks(x)
    ax.set_xticklabels(df["leiden"].astype(int).astype(str), fontsize=4.5)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=6)
    ax.legend(handles=[Patch(facecolor="#C53030", label="Top-attention"),
                       Patch(facecolor="#2C5282", label="Bottom-attention"),
                       Patch(facecolor="#A0AEC0", label="Other")],
              fontsize=4.5, loc="upper right")
    panel_label(ax, letter, x=-0.10)


def sample_high_attention_patches(slide_ids, k_per_slide=3, subtype="grad_cam"):
    """Pick top-k Grad-CAM patches from each slide's heatmaps dir."""
    out = []
    for s in slide_ids:
        d = os.path.join(HEATMAP_DIR, s, subtype, "topk_patches")
        if not os.path.isdir(d):
            out.extend([None] * k_per_slide)
            continue
        files = sorted(glob.glob(os.path.join(d, "top_*.png")))
        def _score(f):
            try:
                return float(f.split("_score_")[-1].rsplit(".", 1)[0])
            except Exception:
                return 0.0
        files.sort(key=_score, reverse=True)
        picked = files[:k_per_slide] + [None] * max(0, k_per_slide - len(files))
        out.extend(picked)
    return out

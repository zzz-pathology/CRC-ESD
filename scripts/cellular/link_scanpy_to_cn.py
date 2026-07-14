"""Link scanpy per-cell Leiden clusters (stroma / tumor / inflam) to
the global cellular neighborhood (CN) assignment, and rank clusters by
overlap with the high Grad-CAM CNs (CN1 > CN3 > CN8 > CN6).

For each of the three cell-type adata files:
  1. Pull obs[sample_name, cell_id, leiden, patch_grad_cam_scores]
  2. Join against per_cell/{sample}.parquet on (sample_name, cell_id)
  3. Cross-tab leiden × CN, row-normalize to fractions
  4. Rank clusters by frac_in_highGC_CN = sum(CN1+CN3+CN8 fractions) and
     compute a weighted "CN Grad-CAM concordance score" using each CN's
     slide-baseline-adjusted Δ Grad-CAM as weight.
  5. Output a wide table + heatmap per category; plus a summary table of
     top clusters per category.
"""
from __future__ import annotations

import os
from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(os.environ.get("ESCA_BASE", "/path/to/ESCA"))
SCANPY_DIR = BASE / "2_result/7_scMTOP/4_scanpy_analysis"
CN_DIR = BASE / "2_result/7_scMTOP/5_cellular_neighborhoods"
PER_CELL = CN_DIR / "per_cell"
GC_STATS = CN_DIR / "gradcam_link/stats/per_cn_vs_slide_baseline_grad_cam.csv"
OUT = CN_DIR / "gradcam_link/scanpy_link"
OUT.mkdir(parents=True, exist_ok=True)

CN_ORDER = [f"CN{i}" for i in range(1, 9)]
CATEGORIES = ["stroma", "tumor", "inflam"]

# ---------------------------- figure styling ----------------------------
mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 6,
    'axes.titlesize': 7,
    'axes.labelsize': 6,
    'xtick.labelsize': 5,
    'ytick.labelsize': 5,
    'legend.fontsize': 5,
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'axes.linewidth': 0.5,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'xtick.major.size': 3,
    'ytick.major.size': 3,
    'figure.constrained_layout.use': True,
    'savefig.dpi': 450,
    'savefig.bbox': 'tight',
})


def load_cn_table(samples):
    """Concatenate per_cell parquets for the given sample names."""
    dfs = []
    for s in samples:
        f = PER_CELL / f"{s}.parquet"
        if not f.exists():
            continue
        df = pd.read_parquet(f, columns=["cell_id", "CN"])
        df["cell_id"] = df["cell_id"].astype(np.int64)
        df["sample_name"] = s
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def join_category(cat: str) -> pd.DataFrame:
    a = ad.read_h5ad(SCANPY_DIR / f"adata/adata_{cat}.h5ad")
    obs = a.obs[["sample_name", "cell_id", "leiden",
                 "patch_grad_cam_scores_normalized",
                 "patch_grad_cam_scores"]].copy()
    obs["cell_id"] = obs["cell_id"].astype(np.int64)
    samples = obs["sample_name"].unique().tolist()
    cn = load_cn_table(samples)
    merged = obs.merge(cn, on=["sample_name", "cell_id"], how="left")
    missing = merged["CN"].isna().sum()
    print(f"[{cat}] n_cells={len(obs):,}, samples={len(samples)}, "
          f"CN-unlinked={missing:,} ({missing/len(obs)*100:.1f}%)")
    merged = merged.dropna(subset=["CN"]).copy()
    merged["leiden"] = merged["leiden"].astype(str)
    merged["CN"] = pd.Categorical(merged["CN"], categories=CN_ORDER, ordered=True)
    return merged


def cross_frac(merged: pd.DataFrame) -> pd.DataFrame:
    """Row-normalized leiden × CN fraction table."""
    tab = pd.crosstab(merged["leiden"], merged["CN"]).reindex(columns=CN_ORDER, fill_value=0)
    tab = tab.reindex(sorted(tab.index, key=lambda x: int(x)))
    frac = tab.div(tab.sum(axis=1), axis=0)
    return tab, frac


def rank_clusters(frac: pd.DataFrame, cn_weights: pd.Series,
                  high_gc_cns=("CN1", "CN3", "CN8")) -> pd.DataFrame:
    r = pd.DataFrame(index=frac.index)
    r["n_cells"] = frac.sum(axis=1).rename("row_norm_check")  # should be 1
    for cn in CN_ORDER:
        r[f"frac_{cn}"] = frac[cn]
    r["frac_highGC"] = frac[list(high_gc_cns)].sum(axis=1)
    # 加权和：每 CN 乘以它的 Δ Grad-CAM 基线（正值表示 GC 高于 slide 均值）
    weights = cn_weights.reindex(CN_ORDER).fillna(0).values
    r["gc_concordance"] = frac[CN_ORDER].values @ weights
    r = r.drop(columns=["n_cells"])
    r.index.name = "leiden"
    return r


def per_cluster_gradcam(merged: pd.DataFrame) -> pd.DataFrame:
    """Per-cluster mean/median of cell-level patch Grad-CAM score."""
    agg = merged.groupby("leiden").agg(
        n_cells=("cell_id", "size"),
        gc_mean=("patch_grad_cam_scores", "mean"),
        gc_median=("patch_grad_cam_scores", "median"),
        gc_norm_mean=("patch_grad_cam_scores_normalized", "mean"),
    )
    agg.index = agg.index.astype(str)
    agg = agg.reindex(sorted(agg.index, key=lambda x: int(x)))
    return agg


BASELINE_HIGH_GC = 0.205  # 全数据集 CN1+CN3+CN8 比例


def plot_category(cat, frac, rank, gc_per_cluster, ax_heat, ax_bar, top_n=15):
    # 按 gc_concordance 降序取 top_n
    ordered = rank["gc_concordance"].sort_values(ascending=False)
    if len(ordered) > top_n:
        ordered = ordered.head(top_n)
    order = ordered.index.tolist()
    F = frac.loc[order]

    im = ax_heat.imshow(F.values, aspect="auto", cmap="Reds",
                        vmin=0, vmax=min(1.0, F.values.max()))
    ax_heat.set_yticks(range(len(order)))
    ax_heat.set_yticklabels([f"c{c}" for c in order])
    ax_heat.set_xticks(range(len(CN_ORDER)))
    ax_heat.set_xticklabels(CN_ORDER, rotation=45, ha="right")
    ax_heat.set_title(f"{cat}: top-{top_n} cluster × CN fraction")
    cb = plt.colorbar(im, ax=ax_heat, shrink=0.7, pad=0.02)
    cb.set_label("cell fraction", fontsize=5)
    cb.ax.tick_params(labelsize=4)
    # 标注 high-GC CNs
    for j, cn in enumerate(CN_ORDER):
        if cn in ("CN1", "CN3", "CN8"):
            ax_heat.axvline(j - 0.5, color="#1f77b4", lw=0.3, alpha=0.5)
            ax_heat.axvline(j + 0.5, color="#1f77b4", lw=0.3, alpha=0.5)

    # 柱状：top-N 的 frac_highGC，颜色编码 gc_concordance
    fh = rank.loc[order, "frac_highGC"].values
    gcc = rank.loc[order, "gc_concordance"].values
    cmap = plt.cm.RdBu_r
    vmax = max(abs(gcc.min()), abs(gcc.max()), 0.3)
    norm = mpl.colors.Normalize(vmin=-vmax, vmax=vmax)
    colors = cmap(norm(gcc))
    ax_bar.barh(range(len(order)), fh, color=colors, edgecolor="black", lw=0.3)
    ax_bar.axvline(BASELINE_HIGH_GC, color="gray", ls="--", lw=0.6)
    ax_bar.text(BASELINE_HIGH_GC, -0.5, "baseline\n20.5%",
                ha="center", va="bottom", fontsize=4, color="gray")
    ax_bar.set_yticks(range(len(order)))
    ax_bar.set_yticklabels([f"c{c}" for c in order])
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("fraction in high-GC CNs (CN1+CN3+CN8)")
    ax_bar.set_title(f"{cat}: cluster enrichment in high-GC CNs")
    # colorbar
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb2 = plt.colorbar(sm, ax=ax_bar, shrink=0.7, pad=0.02)
    cb2.set_label("GC concordance (z-weighted)", fontsize=5)
    cb2.ax.tick_params(labelsize=4)


def main():
    # CN 权重：用 samples-level Δ Grad-CAM 基线 z-score，便于跨 CN 比较
    raw = pd.read_csv(GC_STATS).set_index("CN")["mean_delta"].reindex(CN_ORDER)
    gc_base = (raw - raw.mean()) / raw.std()
    print("[info] CN weights (z-scored Δ Grad-CAM):")
    print(gc_base.round(2).to_dict())

    fig, axes = plt.subplots(3, 2, figsize=(7.20, 8.4),
                             gridspec_kw={"width_ratios": [1.05, 1.0]})
    results = {}
    for i, cat in enumerate(CATEGORIES):
        merged = join_category(cat)
        tab, frac = cross_frac(merged)
        gc = per_cluster_gradcam(merged)
        rank = rank_clusters(frac, gc_base)
        rank = rank.join(gc)

        # 过滤掉很小的 cluster（< 500 cells）避免稀疏噪声
        rank = rank[rank["n_cells"] >= 500]
        rank_sorted = rank.sort_values("gc_concordance", ascending=False)
        rank_sorted.to_csv(OUT / f"{cat}_cluster_cn_overlap.csv")
        tab.to_csv(OUT / f"{cat}_leiden_x_CN_counts.csv")
        frac.to_csv(OUT / f"{cat}_leiden_x_CN_fraction.csv")
        print(f"[save] {OUT}/{cat}_cluster_cn_overlap.csv")
        print(rank_sorted.head(5).round(3).to_string())

        plot_category(cat, frac, rank, gc, axes[i, 0], axes[i, 1])
        results[cat] = rank_sorted

    fig.savefig(OUT / "scanpy_cluster_vs_CN_overlap.pdf")
    fig.savefig(OUT / "scanpy_cluster_vs_CN_overlap.png", dpi=450)
    plt.close(fig)
    print(f"[save] {OUT/'scanpy_cluster_vs_CN_overlap.pdf'}")

    # top-5 per category, 加基线富集倍数
    summary_rows = []
    for cat, r in results.items():
        r = r.reset_index()
        for rank_i in range(min(5, len(r))):
            row = {
                "category": cat, "rank": rank_i + 1,
                "leiden": r.loc[rank_i, "leiden"],
                "gc_concordance_z": r.loc[rank_i, "gc_concordance"],
                "frac_highGC_CN1_3_8": r.loc[rank_i, "frac_highGC"],
                "fold_vs_baseline": r.loc[rank_i, "frac_highGC"] / BASELINE_HIGH_GC,
                "frac_CN1": r.loc[rank_i, "frac_CN1"],
                "frac_CN3": r.loc[rank_i, "frac_CN3"],
                "frac_CN8": r.loc[rank_i, "frac_CN8"],
                "cell_gc_norm_mean": r.loc[rank_i, "gc_norm_mean"],
                "n_cells": int(r.loc[rank_i, "n_cells"]),
            }
            summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "top_clusters_summary.csv", index=False)
    print(f"\n[save] {OUT/'top_clusters_summary.csv'}")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

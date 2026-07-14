#!/usr/bin/env python
# coding: utf-8
"""
1% 全局池化 scanpy 结果 × Grad-CAM 注意力关联分析

按"之前的思路"（旧 10.scanpy_analysis.py 的 add_patch_scores_to_adata）：
  - 每个细胞按质心匹配最近 patch，赋予该 patch 的 Grad-CAM / attention 评分
  - z-score 标准化后写回 adata.obs
  - 按 leiden 簇聚合统计，识别与模型注意力高度相关的亚群

输入：4_scanpy_analysis_1pct/adata/adata_{tumor,inflam,stroma}.h5ad
      5_Advanced_Heatmaps/patch_scores/{slide}_scores.npy（best_model_fold3）
输出：写回 adata.obs；4_scanpy_analysis_1pct/tables/ 下
      {name}_grad_cam_scores_by_leiden_stats.csv
      {name}_attention_scores_by_leiden_stats.csv
      {name}_cluster_stats.csv
      {name}_gradcam_subpop_report.csv
      gradcam_subpop_summary.md

环境：conda activate bioinfo
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import anndata as ad
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu, spearmanr, kruskal
from tqdm import tqdm

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
SCAN_DIR = f"{BASE}/2_result/7_scMTOP/4_scanpy_analysis_1pct"
ADATA_DIR = f"{SCAN_DIR}/adata"
TBL_DIR = f"{SCAN_DIR}/tables"
PATCH_DIR = f"{BASE}/2_result/5_Advanced_Heatmaps/patch_scores"
os.makedirs(TBL_DIR, exist_ok=True)

SCORE_TYPES = ["grad_cam_scores", "attention_scores"]  # 主 + 辅
CELLTYPES = [("tumor", "T"), ("inflam", "I"), ("stroma", "S")]


def find_score_file(sample_name):
    f = Path(PATCH_DIR) / f"{sample_name}_scores.npy"
    if f.exists():
        return f
    cand = list(Path(PATCH_DIR).glob(f"*{sample_name}*_scores.npy"))
    if cand:
        return cand[0]
    pref = sample_name.split("-")[0] if "-" in sample_name else sample_name[:8]
    cand = list(Path(PATCH_DIR).glob(f"{pref}*_scores.npy"))
    return cand[0] if cand else None


def add_patch_scores(adata, score_type):
    """每个细胞 → 最近 patch（KD-tree）→ 赋该 patch 的 score。z-score 标准化。"""
    n = adata.n_obs
    scores = np.full(n, np.nan, dtype=float)
    samples = adata.obs["sample_name"].astype(str).to_numpy()
    xs = adata.obs["x_coord"].to_numpy(dtype=float)
    ys = adata.obs["y_coord"].to_numpy(dtype=float)

    for s in tqdm(pd.unique(samples), desc=f"  {score_type}"):
        sf = find_score_file(s)
        if sf is None:
            continue
        d = np.load(sf, allow_pickle=True).item()
        if score_type not in d:
            continue
        pc = np.asarray(d["coords"], dtype=float).reshape(-1, 2)
        ps = np.asarray(d[score_type], dtype=float)
        if len(pc) == 0:
            continue
        mask = samples == s
        cell_xy = np.column_stack([xs[mask], ys[mask]])
        tree = cKDTree(pc)
        _, idx = tree.query(cell_xy, k=1)
        scores[mask] = ps[idx]

    col = f"patch_{score_type}"
    adata.obs[col] = scores
    valid = scores[~np.isnan(scores)]
    if valid.size and valid.std() > 0:
        z = scores.copy()
        z[~np.isnan(z)] = (valid - valid.mean()) / valid.std()
        adata.obs[f"{col}_normalized"] = z
    else:
        adata.obs[f"{col}_normalized"] = scores
    matched = int((~np.isnan(scores)).sum())
    print(f"    匹配 {matched}/{n} ({matched/n*100:.1f}%)")
    return adata


def per_leiden_stats(adata, score_col):
    g = adata.obs.groupby("leiden", observed=True)[score_col]
    return g.agg(["count", "mean", "std", "min", "max", "median"]).round(6)


def subpop_report(adata, name):
    """识别与 Grad-CAM 注意力高度相关的亚群。
    用 z-score 标准化分（patch_grad_cam_scores_normalized），与 figure5/手稿惯例一致。"""
    obs = adata.obs.copy()
    obs["leiden"] = obs["leiden"].astype(str)
    gc = pd.to_numeric(obs["patch_grad_cam_scores_normalized"], errors="coerce")
    obs = obs.assign(gc=gc).dropna(subset=["gc"])

    cl_mean = obs.groupby("leiden", observed=True)["gc"].mean().sort_values(ascending=False)
    order = cl_mean.index.tolist()
    k = max(1, len(order) // 3)
    high_cl, low_cl = order[:k], order[-k:]
    hi = obs[obs["leiden"].isin(high_cl)]["gc"]
    lo = obs[obs["leiden"].isin(low_cl)]["gc"]

    # 高 vs 低三分位 Mann-Whitney
    u, p_mw = mannwhitneyu(hi, lo, alternative="two-sided")
    # 跨簇 Kruskal-Wallis
    groups = [obs[obs["leiden"] == c]["gc"].to_numpy() for c in order]
    groups = [g for g in groups if len(g) > 0]
    h, p_kw = kruskal(*groups) if len(groups) > 1 else (np.nan, np.nan)
    # 细胞级：簇平均秩 vs Grad-CAM 的 Spearman（簇内一致性）
    rho, p_sp = spearmanr(obs["leiden"].map(cl_mean.rank(ascending=False)).to_numpy(),
                          obs["gc"].to_numpy())

    rep = cl_mean.reset_index()
    rep.columns = ["leiden", "mean_gradcam"]
    rep["n_cells"] = rep["leiden"].map(obs["leiden"].value_counts())
    rep["rank"] = range(1, len(rep) + 1)
    rep["group"] = np.where(rep["leiden"].isin(high_cl), "high_attention",
                            np.where(rep["leiden"].isin(low_cl), "low_attention", "mid"))
    rep.to_csv(f"{TBL_DIR}/{name}_gradcam_subpop_report.csv", index=False)

    return {
        "name": name,
        "n_clusters": len(order),
        "high_clusters": high_cl,
        "low_clusters": low_cl,
        "high_mean": float(hi.mean()),
        "low_mean": float(lo.mean()),
        "mw_U": float(u),
        "mw_p": float(p_mw),
        "kw_H": float(h),
        "kw_p": float(p_kw),
        "spearman_rho": float(rho),
        "spearman_p": float(p_sp),
        "top3": cl_mean.head(3).round(4).to_dict(),
        "bottom3": cl_mean.tail(3).round(4).to_dict(),
    }


def main():
    summaries = []
    for name, _ in CELLTYPES:
        h5 = f"{ADATA_DIR}/adata_{name}.h5ad"
        if not os.path.exists(h5):
            print(f"⚠️ 缺 {h5}，跳过")
            continue
        print(f"\n{'='*60}\n{name}: 读取 {h5}")
        adata = ad.read_h5ad(h5)
        print(f"  {adata.shape}, leiden 簇数 {adata.obs['leiden'].nunique()}")

        for st in SCORE_TYPES:
            adata = add_patch_scores(adata, st)
            stats = per_leiden_stats(adata, f"patch_{st}")
            stats.to_csv(f"{TBL_DIR}/{name}_{st}_by_leiden_stats.csv")

        # 簇基本统计（细胞数 + 转移占比）
        cs = adata.obs.groupby("leiden", observed=True).agg(
            n_cells=("leiden", "size"),
            n_samples=("sample_name", "nunique"),
            metastasis_rate=("metastasis_binary",
                             lambda s: (pd.to_numeric(s, errors="coerce") == 1).mean()),
        ).round(4)
        cs.to_csv(f"{TBL_DIR}/{name}_cluster_stats.csv")

        summaries.append(subpop_report(adata, name))
        adata.write(h5)
        print(f"  ✓ 写回 {h5} + tables")

    # 汇总 markdown
    lines = ["# 1% 全局池化 scanpy × Grad-CAM 注意力关联汇总\n"]
    for s in summaries:
        lines += [
            f"\n## {s['name']}  (leiden {s['n_clusters']} 簇)\n",
            f"- 高注意力簇 (top tertile): {', '.join(s['high_clusters'])} "
            f"(mean Grad-CAM = {s['high_mean']:.4f})",
            f"- 低注意力簇 (bottom tertile): {', '.join(s['low_clusters'])} "
            f"(mean Grad-CAM = {s['low_mean']:.4f})",
            f"- 高 vs 低 Mann-Whitney U: U={s['mw_U']:.0f}, p={s['mw_p']:.3e}",
            f"- 跨簇 Kruskal-Wallis: H={s['kw_H']:.1f}, p={s['kw_p']:.3e}",
            f"- 簇排名×Grad-CAM Spearman: rho={s['spearman_rho']:.3f}, p={s['spearman_p']:.3e}",
            f"- Top3 簇 (mean Grad-CAM): {s['top3']}",
            f"- Bottom3 簇: {s['bottom3']}",
        ]
    md = "\n".join(lines)
    with open(f"{TBL_DIR}/gradcam_subpop_summary.md", "w") as f:
        f.write(md)
    print("\n" + md)
    print(f"\n✓ 全部完成，输出在 {TBL_DIR}")


if __name__ == "__main__":
    main()

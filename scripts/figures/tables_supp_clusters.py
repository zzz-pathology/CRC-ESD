"""Supplementary tables S1/S2/S3 (cluster Grad-CAM per cell type) and S4 (top-20
stromal differential features). Reads 1%-canonical h5ad obs + sc-MTOP comparison
CSVs."""

import os
import anndata as ad
import numpy as np
import pandas as pd

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
OUT_DIR = os.path.join(BASE, "3_paper", "figure", "version3")
SCANPY_DIR = os.path.join(BASE, "2_result", "7_scMTOP", "4_scanpy_analysis")
STATS_DIR = os.path.join(BASE, "2_result", "7_scMTOP", "3_statistics", "tables")
os.makedirs(OUT_DIR, exist_ok=True)

CT_INFO = [
    ("stroma", "s1", "Stromal"),
    ("tumor",  "s2", "Tumor"),
    ("inflam", "s3", "Inflammatory"),
]


def cluster_table(ct):
    h5 = os.path.join(SCANPY_DIR, "adata", f"adata_{ct}.h5ad")
    a = ad.read_h5ad(h5, backed="r")
    obs = a.obs[["leiden", "patch_grad_cam_scores_normalized",
                 "patch_attention_scores_normalized"]].copy()
    a.file.close()
    obs["leiden"] = obs["leiden"].astype(str).astype(int)
    grp = obs.groupby("leiden")
    summary = pd.DataFrame({
        "Cluster": grp.size().index,
        "N_cells": grp.size().values,
        "Mean_GradCAM_norm": grp["patch_grad_cam_scores_normalized"].mean().values,
        "Median_GradCAM_norm": grp["patch_grad_cam_scores_normalized"].median().values,
        "SD_GradCAM_norm": grp["patch_grad_cam_scores_normalized"].std().values,
        "Mean_Attention_norm": grp["patch_attention_scores_normalized"].mean().values,
    })
    summary = summary.sort_values("Mean_GradCAM_norm", ascending=False).reset_index(drop=True)
    return summary


def write_cluster_md(ct, label, summary, supp_id):
    csv_path = os.path.join(OUT_DIR, f"table_{supp_id}_{ct}_cluster_gradcam.csv")
    md_path = os.path.join(OUT_DIR, f"table_{supp_id}_{ct}_cluster_gradcam.md")
    summary.to_csv(csv_path, index=False)
    md = [
        f"# Supplementary Table {supp_id.upper()} – {label} Leiden cluster Grad-CAM (z-score)",
        "",
        f"All cells from the 1% global Bernoulli subsample (n = {int(summary['N_cells'].sum()):,}). Sorted by mean normalised Grad-CAM (high → low).",
        "",
        "| Cluster | N cells | Mean Grad-CAM | Median Grad-CAM | SD Grad-CAM | Mean Attention |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in summary.iterrows():
        md.append(f"| {int(r['Cluster'])} | {int(r['N_cells']):,} | "
                  f"{r['Mean_GradCAM_norm']:.3f} | {r['Median_GradCAM_norm']:.3f} | "
                  f"{r['SD_GradCAM_norm']:.3f} | {r['Mean_Attention_norm']:.3f} |")
    with open(md_path, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote {csv_path}\nwrote {md_path}")


def diff_features_stroma_table():
    src = os.path.join(STATS_DIR, "stroma_features_comparison.csv")
    df = pd.read_csv(src)
    # Expected columns include feature, met mean / non-met mean, p-value etc.
    # Find best columns
    cols = df.columns.tolist()
    feat_col = next((c for c in cols if c.lower() in ("feature", "name", "feature_name")), cols[0])
    p_col = next((c for c in cols if "u_pvalue" in c.lower() or "p_value" in c.lower()
                  or c.lower() == "p" or c.lower().endswith("_p")), None)
    if p_col is None:
        # fallback: any column starting with 'p'
        p_col = [c for c in cols if c.lower().startswith("p") and df[c].dtype.kind == "f"][0]
    df_sorted = df.sort_values(p_col, ascending=True).head(20).copy()

    out_csv = os.path.join(OUT_DIR, "table_s4_stromal_differential_features.csv")
    df_sorted.to_csv(out_csv, index=False)

    md_path = os.path.join(OUT_DIR, "table_s4_stromal_differential_features.md")
    md = [
        "# Supplementary Table S4 – Top-20 stromal differential features (metastasis vs non-metastasis)",
        "",
        f"Per-sample comparison across 291 WSIs (45 metastasis, 246 non-metastasis). Sorted by Mann-Whitney U p-value.",
        "",
        "| Rank | Feature | " + " | ".join(c for c in df_sorted.columns if c != feat_col) + " |",
        "|---|---|" + "---|" * (len(df_sorted.columns) - 1),
    ]
    for i, (_, r) in enumerate(df_sorted.iterrows(), start=1):
        row_cells = []
        for c in df_sorted.columns:
            if c == feat_col:
                continue
            v = r[c]
            if isinstance(v, float):
                row_cells.append(f"{v:.3g}" if abs(v) < 1e-3 or abs(v) >= 1000 else f"{v:.3f}")
            else:
                row_cells.append(str(v))
        md.append(f"| {i} | {r[feat_col]} | " + " | ".join(row_cells) + " |")
    with open(md_path, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote {out_csv}\nwrote {md_path}")


def cn_table():
    src_dir = os.path.join(BASE, "2_result", "7_scMTOP", "5_cellular_neighborhoods")
    centers = pd.read_csv(os.path.join(src_dir, "cn_profile_centers.csv"))
    cn_sum = pd.read_csv(os.path.join(src_dir, "gradcam_link", "cn_gradcam_summary.csv"))
    cn_met = pd.read_csv(os.path.join(src_dir, "gradcam_link", "cn_gradcam_by_metastasis.csv"))
    out_csv = os.path.join(OUT_DIR, "table_s5_cn_summary.csv")
    centers.to_csv(out_csv, index=False)
    cn_sum.to_csv(os.path.join(OUT_DIR, "table_s5_cn_gradcam_summary.csv"), index=False)
    cn_met.to_csv(os.path.join(OUT_DIR, "table_s5_cn_gradcam_by_metastasis.csv"), index=False)

    md_path = os.path.join(OUT_DIR, "table_s5_cn_summary.md")
    md = [
        "# Supplementary Table S5 – Cellular Neighborhood (CN) profiles and Grad-CAM",
        "",
        "## CN cell-type composition (k=8 MiniBatchKMeans centroids)",
        "",
        "| CN | " + " | ".join(c for c in centers.columns if c != centers.columns[0]) + " |",
        "|---|" + "---|" * (len(centers.columns) - 1),
    ]
    for _, r in centers.iterrows():
        cells = []
        for c in centers.columns[1:]:
            v = r[c]
            cells.append(f"{v:.3f}" if isinstance(v, float) else str(v))
        md.append(f"| {r[centers.columns[0]]} | " + " | ".join(cells) + " |")
    md += ["", "## CN × Grad-CAM (per-cell mean) and metastasis stratification", "",
           "| " + " | ".join(cn_sum.columns) + " |",
           "|" + "---|" * len(cn_sum.columns)]
    for _, r in cn_sum.iterrows():
        cells = [f"{v:.3g}" if isinstance(v, float) else str(v) for v in r.tolist()]
        md.append("| " + " | ".join(cells) + " |")
    with open(md_path, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote {out_csv}\nwrote {md_path}")


def main():
    for ct, supp_id, label in CT_INFO:
        s = cluster_table(ct)
        write_cluster_md(ct, label, s, supp_id)
    diff_features_stroma_table()
    cn_table()


if __name__ == "__main__":
    main()

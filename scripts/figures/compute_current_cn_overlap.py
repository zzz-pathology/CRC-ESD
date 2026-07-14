"""Recompute current Leiden-cluster × Cellular-Neighborhood overlap tables.

The original scanpy × CN overlap tables were produced during an earlier
intermediate run and may contain Leiden IDs that no longer exist in the current
`adata_{stroma,tumor,inflam}.h5ad` files. This script joins the current 1%
Scanpy cells back to the per-cell CN parquet outputs by
`(sample_name, cell_id)` and writes drift-free overlap tables for Fig. 5 and
Supp. Fig. S3.
"""

from __future__ import annotations

import os
from typing import Dict, List

import anndata as ad
import numpy as np
import pandas as pd

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
SCANPY_ADATA = os.path.join(BASE, "2_result", "7_scMTOP", "4_scanpy_analysis", "adata")
CN_DIR = os.path.join(BASE, "2_result", "7_scMTOP", "5_cellular_neighborhoods")
PER_CELL_DIR = os.path.join(CN_DIR, "per_cell")
OUT_DIR = os.path.join(CN_DIR, "gradcam_link", "scanpy_link")

CT_KEYS = [
    x.strip()
    for x in os.environ.get("ESCA_CT_KEYS", "stroma").split(",")
    if x.strip()
]
CN_COLS = [f"CN{i}" for i in range(1, 9)]
HIGH_GC_CNS = ["CN1", "CN3", "CN8"]
TUMOR_CORE_CNS = ["CN2", "CN5"]
INTERFACE_CNS = ["CN4", "CN7"]


def _cn_weights() -> Dict[str, float]:
    """Return z-scored CN Grad-CAM lift weights from slide-baseline statistics."""
    stats_path = os.path.join(
        CN_DIR, "gradcam_link", "stats", "per_cn_vs_slide_baseline_grad_cam.csv"
    )
    df = pd.read_csv(stats_path)
    vals = df.set_index("CN").reindex(CN_COLS)["mean_delta"].astype(float)
    z = (vals - vals.mean()) / (vals.std(ddof=0) + 1e-12)
    return z.to_dict()


def _load_current_obs(ct_key: str) -> pd.DataFrame:
    h5 = os.path.join(SCANPY_ADATA, f"adata_{ct_key}.h5ad")
    a = ad.read_h5ad(h5, backed="r")
    obs = a.obs[
        [
            "sample_name",
            "cell_id",
            "leiden",
            "patch_grad_cam_scores",
            "patch_grad_cam_scores_normalized",
        ]
    ].copy()
    a.file.close()
    obs["sample_name"] = obs["sample_name"].astype(str)
    obs["cell_id_join"] = obs["cell_id"].astype(str)
    obs["leiden"] = obs["leiden"].astype(str).astype(int)
    obs["patch_grad_cam_scores"] = pd.to_numeric(
        obs["patch_grad_cam_scores"], errors="coerce"
    )
    obs["patch_grad_cam_scores_normalized"] = pd.to_numeric(
        obs["patch_grad_cam_scores_normalized"], errors="coerce"
    )
    return obs


def _join_current_cn(obs: pd.DataFrame) -> pd.DataFrame:
    joined: List[pd.DataFrame] = []
    missing = []

    grouped = list(obs.groupby("sample_name", sort=False))
    for i, (sample_name, sub) in enumerate(grouped, start=1):
        parquet_path = os.path.join(PER_CELL_DIR, f"{sample_name}.parquet")
        if not os.path.exists(parquet_path):
            missing.append(sample_name)
            continue
        cn = pd.read_parquet(parquet_path, columns=["cell_id", "CN"])
        cn["cell_id_join"] = cn["cell_id"].astype(str)
        merged = sub.merge(cn[["cell_id_join", "CN"]], on="cell_id_join", how="left")
        joined.append(merged)
        if i == 1 or i % 25 == 0 or i == len(grouped):
            print(f"    joined {i}/{len(grouped)} slides", flush=True)

    if not joined:
        raise RuntimeError("No current Scanpy cells could be joined to CN labels.")

    out = pd.concat(joined, ignore_index=True)
    out = out.dropna(subset=["CN"]).copy()
    out["CN"] = out["CN"].astype(str)
    if missing:
        print(f"  warning: {len(missing)} samples missing CN parquet", flush=True)
    return out


def _cluster_overlap(joined: pd.DataFrame, weights: Dict[str, float]) -> pd.DataFrame:
    counts = (
        joined.groupby(["leiden", "CN"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=CN_COLS, fill_value=0)
    )
    frac = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    records = []
    for leiden, row in frac.iterrows():
        sub = joined[joined["leiden"] == leiden]
        record = {"leiden": int(leiden)}
        for cn in CN_COLS:
            record[f"frac_{cn}"] = float(row[cn])
            record[f"n_{cn}"] = int(counts.loc[leiden, cn])
        record["frac_highGC"] = float(row[HIGH_GC_CNS].sum())
        record["frac_tumor_core"] = float(row[TUMOR_CORE_CNS].sum())
        record["frac_interface"] = float(row[INTERFACE_CNS].sum())
        record["gc_concordance_z"] = float(
            sum(row[cn] * weights.get(cn, 0.0) for cn in CN_COLS)
        )
        record["n_cells_joined"] = int(counts.loc[leiden].sum())
        record["gc_mean"] = float(sub["patch_grad_cam_scores"].mean())
        record["gc_norm_mean"] = float(sub["patch_grad_cam_scores_normalized"].mean())
        record["gc_norm_median"] = float(sub["patch_grad_cam_scores_normalized"].median())
        records.append(record)

    return pd.DataFrame(records).sort_values("gc_norm_mean", ascending=False)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    weights = _cn_weights()
    all_top = []

    for ct_key in CT_KEYS:
        print(f"== {ct_key}: current Leiden × CN overlap ==", flush=True)
        obs = _load_current_obs(ct_key)
        joined = _join_current_cn(obs)
        unlinked = 1.0 - len(joined) / max(len(obs), 1)
        print(
            f"  joined {len(joined):,}/{len(obs):,} cells; unlinked={unlinked:.1%}",
            flush=True,
        )

        overlap = _cluster_overlap(joined, weights)
        overlap["cell_type"] = ct_key
        overlap["unlinked_fraction"] = unlinked
        out_path = os.path.join(OUT_DIR, f"current_{ct_key}_cluster_cn_overlap.csv")
        overlap.to_csv(out_path, index=False)
        print(f"  saved {out_path}", flush=True)

        top = overlap.head(8).copy()
        top["rank_by_gradcam"] = np.arange(1, len(top) + 1)
        all_top.append(top)

    summary = pd.concat(all_top, ignore_index=True)
    summary_path = os.path.join(OUT_DIR, "current_top_cluster_cn_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"== saved {summary_path} ==", flush=True)


if __name__ == "__main__":
    main()

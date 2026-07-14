"""For each (subsampled) stromal / inflammatory / tumor cell, compute the
distance to the nearest cell of the reference type and aggregate per Leiden
cluster.

  - stroma → distance to nearest tumor cell (peritumoral evidence)
  - inflam → distance to nearest tumor cell (immune-tumor proximity)
  - tumor  → distance to nearest stroma cell (T-S coupling, S1 panel)

The query cells come from the 1%-subsampled `adata_*.h5ad`; the reference cell
positions come from the FULL `per_cell/{slide}.parquet` so the nearest-neighbour
search is not biased by the random subsample.

Outputs (under `2_result/7_scMTOP/4_scanpy_analysis/tables/`):
  stroma_distance_to_tumor.csv  — per stroma Leiden cluster: n_cells, median,
                                  q25, q75, mean (µm).
  inflam_distance_to_tumor.csv
  tumor_distance_to_stroma.csv
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy.spatial import KDTree
import anndata as ad
from tqdm import tqdm

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
ADATA_DIR = os.path.join(BASE, "2_result", "7_scMTOP",
                         "4_scanpy_analysis", "adata")
PERCELL_DIR = os.path.join(BASE, "2_result", "7_scMTOP",
                           "5_cellular_neighborhoods", "per_cell")
OUT_DIR = os.path.join(BASE, "2_result", "7_scMTOP",
                       "4_scanpy_analysis", "tables")
os.makedirs(OUT_DIR, exist_ok=True)

MPP = 0.246  # µm per pixel at level 0


def per_cell_distances(query_kind: str, ref_class: str,
                       out_csv: str) -> None:
    a = ad.read_h5ad(os.path.join(ADATA_DIR, f"adata_{query_kind}.h5ad"))
    obs = pd.DataFrame(a.obs).reset_index(drop=True)
    obs["x_coord"] = obs["x_coord"].astype(np.float32)
    obs["y_coord"] = obs["y_coord"].astype(np.float32)
    obs["leiden"] = obs["leiden"].astype(str)
    obs["sample_name"] = obs["sample_name"].astype(str)
    obs["dist_um"] = np.nan

    for sname, gdf in tqdm(obs.groupby("sample_name", observed=True),
                           desc=f"{query_kind}→{ref_class}"):
        pp = os.path.join(PERCELL_DIR, f"{sname}.parquet")
        if not os.path.exists(pp):
            continue
        ref = pd.read_parquet(pp, columns=["x", "y", "cell_type"])
        ref = ref[ref["cell_type"] == ref_class]
        if ref.empty:
            continue
        tree = KDTree(ref[["x", "y"]].to_numpy(dtype=np.float32))
        qx = gdf["x_coord"].to_numpy(dtype=np.float32)
        qy = gdf["y_coord"].to_numpy(dtype=np.float32)
        d, _ = tree.query(np.column_stack([qx, qy]), k=1)
        obs.loc[gdf.index, "dist_um"] = d * MPP

    keep = obs.dropna(subset=["dist_um"]).copy()
    print(f"  {query_kind}: {len(keep):,}/{len(obs):,} cells with valid distance")

    rep = (keep.groupby("leiden")["dist_um"]
                .agg(n_cells="size",
                     median_um="median",
                     mean_um="mean",
                     q25_um=lambda s: float(np.quantile(s, 0.25)),
                     q75_um=lambda s: float(np.quantile(s, 0.75)))
                .reset_index()
                .sort_values("median_um")
                .reset_index(drop=True))
    rep["leiden"] = rep["leiden"].astype(int)
    rep = rep.sort_values("leiden").reset_index(drop=True)
    rep.to_csv(out_csv, index=False)
    print(f"  wrote {out_csv}")


def main():
    per_cell_distances("stroma", "neopla",
                       os.path.join(OUT_DIR, "stroma_distance_to_tumor.csv"))
    per_cell_distances("inflam", "neopla",
                       os.path.join(OUT_DIR, "inflam_distance_to_tumor.csv"))
    per_cell_distances("tumor", "connec",
                       os.path.join(OUT_DIR, "tumor_distance_to_stroma.csv"))


if __name__ == "__main__":
    main()

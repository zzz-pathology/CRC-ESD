"""Build a per-patch cell-type composition + Grad-CAM table.

For each WSI we have:
  - `2_result/5_Advanced_Heatmaps/patch_scores/{slide}_scores.npy` →
        coords (P, 2) at level 0 and grad_cam_scores (P,).
  - `2_result/7_scMTOP/5_cellular_neighborhoods/per_cell/{slide}.parquet` →
        every HoVer-Net cell with (x, y, cell_type) at level 0.

Each TRIDENT patch is 1024 × 1024 pixels at level 0. For each (slide, patch) we
count cells of each PanNuke class whose centroid falls inside the patch box,
then mark the per-slide top-5% patches by Grad-CAM. The output parquet is the
single source of truth for the peritumoral-stroma claim in Figs 3-4.
"""

from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd
from tqdm import tqdm

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
SCORES_DIR = os.path.join(BASE, "2_result", "5_Advanced_Heatmaps", "patch_scores")
PERCELL_DIR = os.path.join(BASE, "2_result", "7_scMTOP",
                           "5_cellular_neighborhoods", "per_cell")
OUT_DIR = os.path.join(BASE, "2_result", "celltype_gradcam_analysis")
OUT_PATH = os.path.join(OUT_DIR, "per_patch_composition.parquet")
os.makedirs(OUT_DIR, exist_ok=True)

PATCH = 1024  # level-0 patch size
CLASS_TO_BUCKET = {"neopla": "n_tumor",
                   "connec": "n_stroma",
                   "inflam": "n_inflam"}


def compute_slide(slide_id: str) -> pd.DataFrame | None:
    sp = os.path.join(SCORES_DIR, slide_id + "_scores.npy")
    pp = os.path.join(PERCELL_DIR, slide_id + ".parquet")
    if not (os.path.exists(sp) and os.path.exists(pp)):
        return None
    obj = np.load(sp, allow_pickle=True).item()
    coords = obj["coords"].astype(np.int64)
    gc = obj["grad_cam_scores"].astype(np.float32)
    df = pd.read_parquet(pp, columns=["x", "y", "cell_type"])
    if df.empty:
        return None

    order = np.argsort(df["x"].to_numpy(dtype=np.float32))
    cx = df["x"].to_numpy(dtype=np.float32)[order]
    cy = df["y"].to_numpy(dtype=np.float32)[order]
    ct = df["cell_type"].to_numpy()[order]

    P = coords.shape[0]
    n_tumor = np.zeros(P, dtype=np.int32)
    n_stroma = np.zeros(P, dtype=np.int32)
    n_inflam = np.zeros(P, dtype=np.int32)
    n_total = np.zeros(P, dtype=np.int32)

    for i in range(P):
        px, py = coords[i]
        lo = np.searchsorted(cx, px, side="left")
        hi = np.searchsorted(cx, px + PATCH, side="left")
        if hi <= lo:
            continue
        ys = cy[lo:hi]
        ts = ct[lo:hi]
        mask = (ys >= py) & (ys < py + PATCH)
        if not mask.any():
            continue
        kinds = ts[mask]
        n_total[i] = kinds.size
        # vectorised counting of three classes
        n_tumor[i] = np.count_nonzero(kinds == "neopla")
        n_stroma[i] = np.count_nonzero(kinds == "connec")
        n_inflam[i] = np.count_nonzero(kinds == "inflam")

    thr = float(np.quantile(gc, 0.95)) if len(gc) >= 20 else float("inf")
    out = pd.DataFrame({
        "slide_id": slide_id,
        "patch_idx": np.arange(P, dtype=np.int32),
        "x": coords[:, 0].astype(np.int32),
        "y": coords[:, 1].astype(np.int32),
        "grad_cam": gc,
        "n_tumor": n_tumor,
        "n_stroma": n_stroma,
        "n_inflam": n_inflam,
        "n_total": n_total,
        "top5pct": gc >= thr,
    })
    return out


def main():
    files = sorted(f[:-len("_scores.npy")]
                   for f in os.listdir(SCORES_DIR) if f.endswith("_scores.npy"))
    print(f"Found {len(files)} slides with patch_scores", flush=True)
    parts = []
    for slide_id in tqdm(files, desc="slides"):
        df = compute_slide(slide_id)
        if df is not None:
            parts.append(df)
    if not parts:
        sys.exit("no slides processed — check paths")
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(OUT_PATH, index=False)
    print(f"wrote {len(out):,} rows → {OUT_PATH}", flush=True)
    print(f"slides covered: {out['slide_id'].nunique()}")
    print(f"top5pct fraction: {out['top5pct'].mean():.4f}")


if __name__ == "__main__":
    main()

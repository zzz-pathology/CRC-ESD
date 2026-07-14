"""Cellular neighborhood (CN) clustering on HoVer-Net cell-type annotations.

Method (Goltsev/Schürch "window capturing"):
  1. For each cell, take its k nearest neighbors (KNN window, including self).
  2. Represent the window as a 6-dim cell-type frequency vector (PanNuke classes:
     nolabe, neopla, inflam, connec, necros, no-neo).
  3. Pool window vectors across all slides, cluster via
     sklearn MiniBatchKMeans(n_clusters=N_CN, batch_size=100, random_state=0).
  4. Assign each cell the CN label of its window.
  5. Per slide: normalize CN prevalence to sum 1.0; z-score across slides.
"""
import argparse
import json
import os
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
JSON_DIR = Path(BASE) / "2_result/7_scMTOP/1_segmentation/json"
META_TSV = Path(BASE) / "0_rawData/metadata.tsv"
OUT_DIR = Path(BASE) / "2_result/7_scMTOP/5_cellular_neighborhoods"
CACHE_DIR = OUT_DIR / "cache_windows"

TYPE_NAMES = ["nolabe", "neopla", "inflam", "connec", "necros", "no-neo"]
N_TYPES = len(TYPE_NAMES)


# ---------------------------------------------------------------------------
# Step 1: per-slide window vectors
# ---------------------------------------------------------------------------
def compute_window_vectors_one(args):
    json_path, k, cache_dir = args
    cache_file = cache_dir / f"{json_path.stem}.npz"
    if cache_file.exists():
        data = np.load(cache_file)
        return json_path.stem, data["windows"].shape[0]

    with open(json_path) as f:
        data = json.load(f)
    nuc = data.get("nuc", {})
    if not nuc:
        return json_path.stem, 0

    ids, cents, types = [], [], []
    for nid, v in nuc.items():
        c = v.get("centroid")
        if c is None:
            continue
        ids.append(nid)
        cents.append(c)
        t = int(v.get("type", 0))
        if t < 0 or t >= N_TYPES:
            t = 0
        types.append(t)
    cents = np.asarray(cents, dtype=np.float32)
    types = np.asarray(types, dtype=np.int8)
    n = len(cents)
    if n == 0:
        return json_path.stem, 0
    kk = min(k, n)

    nn = NearestNeighbors(n_neighbors=kk, algorithm="ball_tree")
    nn.fit(cents)
    _, idx = nn.kneighbors(cents)  # (n, kk), includes self

    # frequency vector per cell: count neighbor types then divide by kk
    neighbor_types = types[idx]  # (n, kk)
    windows = np.zeros((n, N_TYPES), dtype=np.float32)
    for t in range(N_TYPES):
        windows[:, t] = (neighbor_types == t).sum(axis=1)
    windows /= float(kk)

    np.savez_compressed(
        cache_file,
        windows=windows,
        cell_ids=np.asarray(ids),
        types=types,
        centroids=cents,
    )
    return json_path.stem, n


def build_all_windows(k: int, n_workers: int):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    jsons = sorted(JSON_DIR.glob("*.json"))
    args = [(p, k, CACHE_DIR) for p in jsons]

    total = 0
    with Pool(n_workers) as pool:
        for stem, n in tqdm(pool.imap_unordered(compute_window_vectors_one, args),
                            total=len(args), desc="window vectors"):
            total += n
    print(f"[info] {len(jsons)} slides, {total:,} cells total")
    return [p.stem for p in jsons]


# ---------------------------------------------------------------------------
# Step 2: fit MiniBatchKMeans
# ---------------------------------------------------------------------------
def fit_kmeans(stems, n_cn: int, seed: int = 0, subsample: int = 5_000_000):
    """Fit MiniBatchKMeans(batch_size=100, random_state=0) on a random subsample.

    Sklearn's ``partial_fit`` treats the passed array as a single minibatch
    (ignoring ``batch_size``), which causes cluster collapse when per-slide
    arrays are large. Subsampling a few million rows and calling ``fit()``
    keeps the paper's ``batch_size=100`` semantics and fits in <200 MB.
    """
    rng = np.random.default_rng(seed)
    sizes = {}
    for s in stems:
        f = CACHE_DIR / f"{s}.npz"
        if f.exists():
            with np.load(f) as z:
                sizes[s] = int(z["windows"].shape[0])
    total = sum(sizes.values())
    print(f"[info] total window matrix: ({total:,}, {N_TYPES})")

    n_sample = min(subsample, total)
    print(f"[info] subsampling {n_sample:,} rows for fit")
    per_slide_quota = {s: max(1, int(round(n / total * n_sample))) for s, n in sizes.items()}

    sampled = []
    for s in tqdm(list(sizes.keys()), desc="sample"):
        f = CACHE_DIR / f"{s}.npz"
        with np.load(f) as z:
            w = z["windows"]
            n = w.shape[0]
            k = min(per_slide_quota[s], n)
            idx = rng.choice(n, size=k, replace=False)
            sampled.append(np.asarray(w[np.sort(idx)], dtype=np.float32))
    X = np.concatenate(sampled, axis=0)
    print(f"[info] fit matrix: {X.shape}")

    km = MiniBatchKMeans(n_clusters=n_cn, batch_size=100,
                         random_state=seed, n_init=10, max_iter=200)
    km.fit(X)
    print("[info] cluster centers (CN profile):")
    print(pd.DataFrame(km.cluster_centers_, columns=TYPE_NAMES,
                       index=[f"CN{i+1}" for i in range(n_cn)]))
    print("[info] row sums (should be ~1):",
          km.cluster_centers_.sum(axis=1))
    return km, sizes


# ---------------------------------------------------------------------------
# Step 3: predict and aggregate per slide
# ---------------------------------------------------------------------------
def predict_and_aggregate(stems, km, n_cn, sizes):
    per_cell_dir = OUT_DIR / "per_cell"
    per_cell_dir.mkdir(parents=True, exist_ok=True)

    prevalence_rows = []
    for s in tqdm(stems, desc="predict"):
        f = CACHE_DIR / f"{s}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        windows = d["windows"]
        labels = km.predict(windows).astype(np.int16) + 1  # CN1..CN_N
        cell_ids = d["cell_ids"]
        types = d["types"]
        cents = d["centroids"]

        pd.DataFrame({
            "cell_id": cell_ids,
            "x": cents[:, 0].astype(np.float32),
            "y": cents[:, 1].astype(np.float32),
            "cell_type": [TYPE_NAMES[t] for t in types],
            "CN": [f"CN{l}" for l in labels],
        }).to_parquet(per_cell_dir / f"{s}.parquet", index=False)

        # prevalence
        cnt = Counter(int(v) for v in labels)
        total = sum(cnt.values())
        row = {"slide": s, "n_cells": total}
        for i in range(1, n_cn + 1):
            row[f"CN{i}"] = cnt.get(i, 0) / total if total else 0.0
        prevalence_rows.append(row)

    prev = pd.DataFrame(prevalence_rows)
    prev["patient"] = prev["slide"].str.split("-").str[0]

    meta = pd.read_csv(META_TSV, sep="\t")
    meta["病理号"] = meta["病理号"].astype(str)
    meta["ESD病理号"] = meta["ESD病理号"].astype(str)
    id2met = {}
    for _, r in meta.iterrows():
        id2met[r["病理号"]] = r["metastasis"]
        id2met[r["ESD病理号"]] = r["metastasis"]
    prev["metastasis"] = prev["patient"].map(id2met)

    # z-score across slides per CN
    cn_cols = [f"CN{i}" for i in range(1, n_cn + 1)]
    z = prev[cn_cols].apply(lambda c: (c - c.mean()) / (c.std(ddof=0) + 1e-12))
    zdf = pd.concat([prev[["slide", "patient", "metastasis", "n_cells"]], z], axis=1)

    prev.to_csv(OUT_DIR / "slide_cn_prevalence.csv", index=False)
    zdf.to_csv(OUT_DIR / "slide_cn_zscore.csv", index=False)
    print(f"[save] {OUT_DIR/'slide_cn_prevalence.csv'}")
    print(f"[save] {OUT_DIR/'slide_cn_zscore.csv'}")
    return prev


# ---------------------------------------------------------------------------
# Step 4: CN profile heatmap and CN-vs-metastasis comparison
# ---------------------------------------------------------------------------
def save_cn_profile(km, n_cn):
    centers = pd.DataFrame(km.cluster_centers_, columns=TYPE_NAMES,
                           index=[f"CN{i+1}" for i in range(n_cn)])
    centers.to_csv(OUT_DIR / "cn_profile_centers.csv")
    print(f"[save] {OUT_DIR/'cn_profile_centers.csv'}")

    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(centers, cmap="RdBu_r", center=centers.values.mean(),
                annot=True, fmt=".2f", cbar_kws={"label": "mean frequency"}, ax=ax)
    ax.set_xlabel("cell type")
    ax.set_ylabel("cellular neighborhood")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "cn_profile_heatmap.pdf")
    fig.savefig(OUT_DIR / "cn_profile_heatmap.png", dpi=300)
    plt.close(fig)
    print(f"[save] {OUT_DIR/'cn_profile_heatmap.pdf'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n_cn", type=int, default=8)
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    ap.add_argument("--skip_windows", action="store_true",
                    help="reuse cached window vectors")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stems = sorted(p.stem for p in JSON_DIR.glob("*.json"))
    print(f"[info] {len(stems)} slides")

    if not args.skip_windows:
        build_all_windows(args.k, args.workers)

    km, sizes = fit_kmeans(stems, args.n_cn)
    save_cn_profile(km, args.n_cn)
    predict_and_aggregate(stems, km, args.n_cn, sizes)

    print("done")


if __name__ == "__main__":
    main()

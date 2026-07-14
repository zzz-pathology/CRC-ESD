"""Recompute Fig. 3–5 evidence with correct geometry and patient-level inference.

Key corrections
---------------
1. Read the true level-0 patch size from each TRIDENT HDF5 file (512 px).
2. Map nuclei by patch containment rather than nearest patch top-left corner.
3. Use out-of-fold gradient×input scores from the leakage-free patient models.
4. Treat ESD id as the inferential unit; patch/cell rows are measurements only.
5. Retain all six PanNuke classes in composition denominators.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
from tqdm import tqdm

from _patient_level_utils import (
    BASE,
    SEED,
    bh_fdr,
    bootstrap_mean_ci,
    build_patient_cv,
    cliffs_delta,
)


PATCH_H5_DIR = BASE / "2_result/1_embedding/20x_256px_0px_overlap/patches"
OOF_SCORE_DIR = BASE / "2_result/5_Advanced_Heatmaps/patient_oof_v3/patch_scores"
PER_CELL_DIR = BASE / "2_result/7_scMTOP/5_cellular_neighborhoods/per_cell"
ADATA_DIR = BASE / "2_result/7_scMTOP/4_scanpy_analysis/adata"
OUT_DIR = BASE / "2_result/patient_level_v3"
CELL_ATTR_DIR = OUT_DIR / "cell_attribution"
STATS_DIR = OUT_DIR / "stats"

PATCH_COMP_PATH = OUT_DIR / "per_patch_composition_oof.parquet"
PER_SLIDE_CN_PATH = OUT_DIR / "per_slide_cn_oof.csv"
MPP = 0.246021

CELLTYPE_KEYS = {
    "neopla": "tumor",
    "connec": "stroma",
    "inflam": "inflammatory",
    "no-neo": "non_neoplastic_epithelial",
    "necros": "necrotic",
    "nolabe": "unlabelled",
}
COUNT_COLS = [f"n_{name}" for name in CELLTYPE_KEYS.values()]
PRIMARY_TYPES = ["tumor", "stroma", "inflammatory"]
PERCENTILES = [20, 10, 5, 2, 1]


def patch_h5_path(slide_id: str) -> Path:
    """Return the coordinate HDF5 path for a slide."""

    direct = PATCH_H5_DIR / f"{slide_id}_patches.h5"
    if direct.exists():
        return direct
    fallback = PATCH_H5_DIR / f"{slide_id}.h5"
    if fallback.exists():
        return fallback
    raise FileNotFoundError(slide_id)


def load_patch_geometry(slide_id: str) -> tuple[int, np.ndarray]:
    """Load true level-0 patch size and coordinates from TRIDENT output."""

    with h5py.File(patch_h5_path(slide_id), "r") as handle:
        coords = handle["coords"][:].astype(np.int64)
        patch_size = int(handle["coords"].attrs["patch_size_level0"])
    return patch_size, coords


def _coord_indexer(coords: np.ndarray, query_xy: np.ndarray) -> np.ndarray:
    coord_index = pd.MultiIndex.from_arrays([coords[:, 0], coords[:, 1]])
    query_index = pd.MultiIndex.from_arrays([query_xy[:, 0], query_xy[:, 1]])
    return coord_index.get_indexer(query_index)


def process_full_slide(slide_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build patch composition and per-CN OOF attribution for one WSI."""

    score_path = OOF_SCORE_DIR / f"{slide_id}_scores.npz"
    cell_path = PER_CELL_DIR / f"{slide_id}.parquet"
    if not score_path.exists() or not cell_path.exists():
        raise FileNotFoundError(f"Missing score/cell data for {slide_id}")

    patch_size, h5_coords = load_patch_geometry(slide_id)
    with np.load(score_path) as stored:
        coords = stored["coords"].astype(np.int64)
        score = stored["gradient_x_input"].astype(np.float64)
        score_z = stored["gradient_x_input_z"].astype(np.float64)
    if not np.array_equal(coords, h5_coords):
        raise AssertionError(f"Coordinate mismatch for {slide_id}")

    cells = pd.read_parquet(cell_path, columns=["x", "y", "cell_type", "CN"])
    qx = (np.floor(cells["x"].to_numpy(dtype=float) / patch_size) * patch_size).astype(np.int64)
    qy = (np.floor(cells["y"].to_numpy(dtype=float) / patch_size) * patch_size).astype(np.int64)
    idx = _coord_indexer(coords, np.column_stack([qx, qy]))
    valid = idx >= 0

    mapped = cells.loc[valid, ["cell_type", "CN"]].copy()
    mapped["patch_idx"] = idx[valid]
    mapped["score_z"] = score_z[idx[valid]]

    counts = (
        mapped.groupby(["patch_idx", "cell_type"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=list(CELLTYPE_KEYS), fill_value=0)
    )
    patch = pd.DataFrame(
        {
            "slide_id": slide_id,
            "patch_idx": np.arange(len(coords), dtype=np.int32),
            "x": coords[:, 0].astype(np.int32),
            "y": coords[:, 1].astype(np.int32),
            "patch_size_level0": patch_size,
            "gradient_x_input": score.astype(np.float32),
            "gradient_x_input_z": score_z.astype(np.float32),
        }
    ).set_index("patch_idx")
    for raw_name, display_name in CELLTYPE_KEYS.items():
        patch[f"n_{display_name}"] = counts.get(raw_name, pd.Series(dtype=int)).reindex(
            patch.index, fill_value=0
        ).astype(np.int32)
    patch["n_total"] = patch[COUNT_COLS].sum(axis=1).astype(np.int32)
    for q in PERCENTILES:
        threshold = np.quantile(score, 1 - q / 100)
        patch[f"top{q}pct"] = score >= threshold
    patch = patch.reset_index()

    slide_baseline = float(mapped["score_z"].mean())
    cn = (
        mapped.groupby("CN", observed=True)
        .agg(n_cells=("CN", "size"), mean_score_z=("score_z", "mean"))
        .reset_index()
    )
    cn.insert(0, "slide_id", slide_id)
    cn["delta_vs_slide_cells"] = cn["mean_score_z"] - slide_baseline
    cn["mapped_fraction"] = float(valid.mean())
    return patch, cn


def build_full_patch_and_cn(slides: pd.DataFrame, workers: int, force: bool) -> None:
    """Parallel full-cell remapping for patch composition and CN attribution."""

    if PATCH_COMP_PATH.exists() and PER_SLIDE_CN_PATH.exists() and not force:
        return
    patch_parts = []
    cn_parts = []
    slide_ids = slides.loc[slides.slide_id.map(lambda x: (PER_CELL_DIR / f"{x}.parquet").exists()), "slide_id"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_full_slide, slide_id): slide_id for slide_id in slide_ids}
        for future in tqdm(as_completed(futures), total=len(futures), desc="full-cell remap"):
            patch, cn = future.result()
            patch_parts.append(patch)
            cn_parts.append(cn)
    patch_df = pd.concat(patch_parts, ignore_index=True)
    cn_df = pd.concat(cn_parts, ignore_index=True)
    patch_df = patch_df.merge(
        slides[["slide_id", "ESD_id", "group", "patient_fold"]],
        on="slide_id",
        how="left",
        validate="many_to_one",
    )
    cn_df = cn_df.merge(
        slides[["slide_id", "ESD_id", "group", "patient_fold"]],
        on="slide_id",
        how="left",
        validate="many_to_one",
    )
    patch_df.to_parquet(PATCH_COMP_PATH, index=False)
    cn_df.to_csv(PER_SLIDE_CN_PATH, index=False)


def build_corrected_cell_attribution(slides: pd.DataFrame, force: bool) -> None:
    """Write corrected OOF attribution sidecars for the 1% AnnData cells."""

    CELL_ATTR_DIR.mkdir(parents=True, exist_ok=True)
    meta = slides.set_index("slide_id")[["ESD_id", "group", "patient_fold"]]
    for display, key in [("tumor", "tumor"), ("stroma", "stroma"), ("inflammatory", "inflam")]:
        out_path = CELL_ATTR_DIR / f"{display}.parquet"
        if out_path.exists() and not force:
            continue
        a = ad.read_h5ad(ADATA_DIR / f"adata_{key}.h5ad", backed="r")
        obs = a.obs[
            ["sample_name", "cell_id", "x_coord", "y_coord", "leiden", "metastasis_binary"]
        ].copy()
        obs["obs_name"] = a.obs_names.astype(str)
        a.file.close()
        obs = obs.reset_index(drop=True)
        obs["gradient_x_input"] = np.nan
        obs["gradient_x_input_z"] = np.nan
        obs["patch_idx"] = -1
        for q in PERCENTILES:
            obs[f"top{q}pct_patch"] = False

        for slide_id, sub in tqdm(obs.groupby("sample_name", observed=True), desc=f"map {display}"):
            score_path = OOF_SCORE_DIR / f"{slide_id}_scores.npz"
            if not score_path.exists():
                continue
            patch_size, _ = load_patch_geometry(str(slide_id))
            with np.load(score_path) as stored:
                coords = stored["coords"].astype(np.int64)
                raw = stored["gradient_x_input"].astype(np.float64)
                z = stored["gradient_x_input_z"].astype(np.float64)
            qx = (np.floor(pd.to_numeric(sub.x_coord).to_numpy() / patch_size) * patch_size).astype(np.int64)
            qy = (np.floor(pd.to_numeric(sub.y_coord).to_numpy() / patch_size) * patch_size).astype(np.int64)
            idx = _coord_indexer(coords, np.column_stack([qx, qy]))
            valid = idx >= 0
            target = sub.index.to_numpy()[valid]
            obs.loc[target, "patch_idx"] = idx[valid]
            obs.loc[target, "gradient_x_input"] = raw[idx[valid]]
            obs.loc[target, "gradient_x_input_z"] = z[idx[valid]]
            for q in PERCENTILES:
                threshold = np.quantile(raw, 1 - q / 100)
                obs.loc[target, f"top{q}pct_patch"] = raw[idx[valid]] >= threshold

        obs["cell_type"] = display
        obs = obs.rename(columns={"sample_name": "slide_id"})
        obs = obs.merge(meta, left_on="slide_id", right_index=True, how="left", validate="many_to_one")
        obs = obs[obs.patch_idx >= 0].copy()
        obs.to_parquet(out_path, index=False)


def summarize_composition() -> None:
    """Create patient-level composition effect tables for Fig. 3–4."""

    patch = pd.read_parquet(PATCH_COMP_PATH)
    records = []
    for q in PERCENTILES:
        flag = f"top{q}pct"
        for top_value, subset in patch.groupby(flag, observed=True):
            agg = subset.groupby(["ESD_id", "group"], observed=True)[COUNT_COLS].sum()
            frac = agg.div(agg.sum(axis=1).replace(0, np.nan), axis=0)
            # Only strip the leading count prefix.  A global string replace
            # corrupts ``n_non_neoplastic_epithelial`` into
            # ``frac_nofrac_neoplastic_epithelial``.
            frac.columns = [f"frac_{c.removeprefix('n_')}" for c in frac.columns]
            tmp = frac.reset_index()
            tmp["top"] = bool(top_value)
            tmp["percentile"] = q
            records.append(tmp)
    long = pd.concat(records, ignore_index=True)
    value_cols = [c for c in long.columns if c.startswith("frac_")]
    wide = long.pivot(index=["ESD_id", "group", "percentile"], columns="top", values=value_cols)
    wide.columns = [f"{name}_{'top' if top else 'rest'}" for name, top in wide.columns]
    wide = wide.reset_index()
    for cell_type in CELLTYPE_KEYS.values():
        wide[f"delta_{cell_type}"] = wide[f"frac_{cell_type}_top"] - wide[f"frac_{cell_type}_rest"]
    wide.to_csv(STATS_DIR / "patient_percentile_composition.csv", index=False)

    summary_rows = []
    for (q, group), sub in wide.groupby(["percentile", "group"], observed=True):
        for cell_type in CELLTYPE_KEYS.values():
            delta = sub[f"delta_{cell_type}"].dropna().to_numpy()
            mean, lo, hi = bootstrap_mean_ci(delta)
            p = stats.wilcoxon(delta, alternative="two-sided").pvalue if np.any(delta != 0) else 1.0
            summary_rows.append(
                {
                    "percentile": q,
                    "group": int(group),
                    "cell_type": cell_type,
                    "n_patients": len(delta),
                    "mean_delta": mean,
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "paired_wilcoxon_p": p,
                }
            )
    summary = pd.DataFrame(summary_rows)
    summary["p_bh"] = bh_fdr(summary["paired_wilcoxon_p"])
    summary.to_csv(STATS_DIR / "patient_percentile_composition_summary.csv", index=False)

    interaction_rows = []
    for q, sub in wide.groupby("percentile", observed=True):
        for cell_type in CELLTYPE_KEYS.values():
            met = sub.loc[sub.group == 1, f"delta_{cell_type}"].dropna().to_numpy()
            non = sub.loc[sub.group == 0, f"delta_{cell_type}"].dropna().to_numpy()
            interaction_rows.append(
                {
                    "percentile": q,
                    "cell_type": cell_type,
                    "met_mean_delta": float(met.mean()),
                    "nonmet_mean_delta": float(non.mean()),
                    "mean_difference": float(met.mean() - non.mean()),
                    "cliffs_delta": cliffs_delta(met, non),
                    "mannwhitney_p": stats.mannwhitneyu(met, non, alternative="two-sided").pvalue,
                }
            )
    interaction = pd.DataFrame(interaction_rows)
    interaction["p_bh"] = bh_fdr(interaction["mannwhitney_p"])
    interaction.to_csv(STATS_DIR / "patient_percentile_group_interaction.csv", index=False)


def summarize_clusters(slides: pd.DataFrame) -> tuple[list[int], list[int]]:
    """Patient-balanced stromal cluster attribution and abundance summaries."""

    stroma = pd.read_parquet(CELL_ATTR_DIR / "stroma.parquet")
    stroma["leiden"] = stroma.leiden.astype(str).astype(int)
    patient_cluster = (
        stroma.groupby(["ESD_id", "group", "leiden"], observed=True)
        .agg(
            mean_score_z=("gradient_x_input_z", "mean"),
            top5_cell_fraction=("top5pct_patch", "mean"),
            n_cells=("leiden", "size"),
        )
        .reset_index()
    )
    baseline = (
        stroma.groupby(["ESD_id", "group"], observed=True)["top5pct_patch"]
        .mean()
        .rename("patient_top5_baseline")
        .reset_index()
    )
    patient_cluster = patient_cluster.merge(baseline, on=["ESD_id", "group"], how="left")
    patient_cluster["top5_log2_enrichment"] = np.log2(
        (patient_cluster.top5_cell_fraction + 1e-4)
        / (patient_cluster.patient_top5_baseline + 1e-4)
    )
    patient_cluster.to_csv(STATS_DIR / "patient_stromal_cluster_scores.csv", index=False)

    rows = []
    for leiden, sub in patient_cluster.groupby("leiden", observed=True):
        score_mean, score_lo, score_hi = bootstrap_mean_ci(sub.mean_score_z)
        enrich_mean, enrich_lo, enrich_hi = bootstrap_mean_ci(sub.top5_log2_enrichment)
        rows.append(
            {
                "leiden": int(leiden),
                "n_patients": sub.ESD_id.nunique(),
                "n_cells": int(sub.n_cells.sum()),
                "mean_score_z": score_mean,
                "score_ci95_low": score_lo,
                "score_ci95_high": score_hi,
                "mean_top5_log2_enrichment": enrich_mean,
                "enrichment_ci95_low": enrich_lo,
                "enrichment_ci95_high": enrich_hi,
            }
        )
    cluster = pd.DataFrame(rows).sort_values("mean_score_z", ascending=False)
    eligible = cluster[cluster.n_patients >= 50]
    top_ids = eligible.head(5).leiden.astype(int).tolist()
    bottom_ids = eligible.tail(5).leiden.astype(int).tolist()
    cluster["attention_group"] = np.select(
        [cluster.leiden.isin(top_ids), cluster.leiden.isin(bottom_ids)],
        ["top", "bottom"],
        default="other",
    )
    cluster.to_csv(STATS_DIR / "stromal_cluster_summary.csv", index=False)

    patient_abundance = (
        stroma.assign(is_top=stroma.leiden.isin(top_ids), is_bottom=stroma.leiden.isin(bottom_ids))
        .groupby(["ESD_id", "group"], observed=True)
        .agg(top_fraction=("is_top", "mean"), bottom_fraction=("is_bottom", "mean"))
        .reset_index()
    )
    patient_abundance.to_csv(STATS_DIR / "patient_stromal_cluster_abundance.csv", index=False)
    abundance_stats = []
    for metric in ["top_fraction", "bottom_fraction"]:
        met = patient_abundance.loc[patient_abundance.group == 1, metric]
        non = patient_abundance.loc[patient_abundance.group == 0, metric]
        abundance_stats.append(
            {
                "metric": metric,
                "met_mean": met.mean(),
                "nonmet_mean": non.mean(),
                "mean_difference": met.mean() - non.mean(),
                "cliffs_delta": cliffs_delta(met, non),
                "mannwhitney_p": stats.mannwhitneyu(met, non, alternative="two-sided").pvalue,
            }
        )
    abundance_stats = pd.DataFrame(abundance_stats)
    abundance_stats["p_bh"] = bh_fdr(abundance_stats.mannwhitney_p)
    abundance_stats.to_csv(STATS_DIR / "patient_stromal_abundance_stats.csv", index=False)
    return top_ids, bottom_ids


def map_stromal_spatial_and_cn(top_ids: list[int], bottom_ids: list[int], force: bool) -> None:
    """Map stromal 1% cells to tumor distance and CN using exact coordinates."""

    out_path = OUT_DIR / "stromal_spatial_cn_cells.parquet"
    if out_path.exists() and not force:
        spatial = pd.read_parquet(out_path)
    else:
        stroma = pd.read_parquet(CELL_ATTR_DIR / "stroma.parquet")
        stroma["leiden"] = stroma.leiden.astype(str).astype(int)
        parts = []
        for slide_id, sub in tqdm(stroma.groupby("slide_id", observed=True), desc="stroma spatial/CN"):
            full = pd.read_parquet(
                PER_CELL_DIR / f"{slide_id}.parquet",
                columns=["x", "y", "cell_type", "CN"],
            )
            tumor = full[full.cell_type == "neopla"][["x", "y"]].to_numpy(dtype=np.float32)
            connective = full[full.cell_type == "connec"][["x", "y", "CN"]].copy()
            qxy = sub[["x_coord", "y_coord"]].to_numpy(dtype=np.float32)
            if len(tumor):
                distance, _ = cKDTree(tumor).query(qxy, k=1)
            else:
                distance = np.full(len(sub), np.nan)
            coord_to_cn = {
                (int(round(x)), int(round(y))): cn
                for x, y, cn in connective.itertuples(index=False, name=None)
            }
            cn = [coord_to_cn.get((int(round(x)), int(round(y))), np.nan) for x, y in qxy]
            tmp = sub[
                ["obs_name", "slide_id", "ESD_id", "group", "leiden", "gradient_x_input_z"]
            ].copy()
            tmp["distance_um"] = distance * MPP
            tmp["CN"] = cn
            parts.append(tmp)
        spatial = pd.concat(parts, ignore_index=True)
        spatial.to_parquet(out_path, index=False)

    spatial["leiden"] = spatial.leiden.astype(int)
    spatial["attention_group"] = np.select(
        [spatial.leiden.isin(top_ids), spatial.leiden.isin(bottom_ids)],
        ["top", "bottom"],
        default="other",
    )
    patient_distance = (
        spatial.groupby(["ESD_id", "group", "leiden"], observed=True)
        .agg(median_distance_um=("distance_um", "median"), n_cells=("distance_um", "size"))
        .reset_index()
    )
    patient_distance.to_csv(STATS_DIR / "patient_stromal_cluster_distance.csv", index=False)
    distance_summary = (
        patient_distance.groupby("leiden", observed=True)
        .agg(
            n_patients=("ESD_id", "nunique"),
            median_of_patient_medians=("median_distance_um", "median"),
            mean_of_patient_medians=("median_distance_um", "mean"),
            q25=("median_distance_um", lambda x: x.quantile(0.25)),
            q75=("median_distance_um", lambda x: x.quantile(0.75)),
        )
        .reset_index()
    )
    distance_summary.to_csv(STATS_DIR / "stromal_cluster_distance_summary.csv", index=False)

    linked = spatial.dropna(subset=["CN"]).copy()
    linked["CN"] = linked.CN.astype(str)
    missing = (
        spatial.assign(linked=spatial.CN.notna())
        .groupby(["ESD_id", "group", "leiden"], observed=True)
        .linked.agg(["size", "mean"])
        .reset_index()
        .rename(columns={"size": "n_cells", "mean": "linked_fraction"})
    )
    missing.to_csv(STATS_DIR / "stromal_cn_linkage_qc.csv", index=False)

    counts = (
        linked.groupby(["ESD_id", "group", "leiden", "CN"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=[f"CN{i}" for i in range(1, 9)], fill_value=0)
    )
    fractions = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).reset_index()
    fractions.to_csv(STATS_DIR / "patient_stromal_cluster_cn_fraction.csv", index=False)
    cluster_cn = (
        fractions.groupby("leiden", observed=True)[[f"CN{i}" for i in range(1, 9)]]
        .mean()
        .reset_index()
    )
    cluster_cn.to_csv(STATS_DIR / "stromal_cluster_cn_patient_weighted.csv", index=False)


def summarize_cn_lift() -> None:
    """Patient-level within-slide CN attribution lift with FDR correction."""

    slide = pd.read_csv(PER_SLIDE_CN_PATH)
    patient = (
        slide.groupby(["ESD_id", "group", "CN"], observed=True)
        .agg(
            mean_delta=("delta_vs_slide_cells", "mean"),
            mean_score_z=("mean_score_z", "mean"),
            n_slides=("slide_id", "nunique"),
        )
        .reset_index()
    )
    patient.to_csv(STATS_DIR / "patient_cn_lift.csv", index=False)
    rows = []
    for cn, sub in patient.groupby("CN", observed=True):
        mean, lo, hi = bootstrap_mean_ci(sub.mean_delta)
        p = stats.wilcoxon(sub.mean_delta, alternative="two-sided").pvalue
        rows.append(
            {
                "CN": cn,
                "n_patients": sub.ESD_id.nunique(),
                "mean_delta": mean,
                "ci95_low": lo,
                "ci95_high": hi,
                "wilcoxon_p": p,
            }
        )
    summary = pd.DataFrame(rows).sort_values("mean_delta", ascending=False)
    summary["p_bh"] = bh_fdr(summary.wilcoxon_p)
    summary.to_csv(STATS_DIR / "patient_cn_lift_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    slides = build_patient_cv()
    expected = set(slides.loc[slides.slide_id.map(lambda x: (PER_CELL_DIR / f"{x}.parquet").exists()), "slide_id"])
    present = {p.name.removesuffix("_scores.npz") for p in OOF_SCORE_DIR.glob("*_scores.npz")}
    missing = expected - present
    if missing:
        raise FileNotFoundError(f"Missing OOF scores for {len(missing)} cell-level slides")

    build_full_patch_and_cn(slides, workers=args.workers, force=args.force)
    build_corrected_cell_attribution(slides, force=args.force)
    summarize_composition()
    top_ids, bottom_ids = summarize_clusters(slides)
    map_stromal_spatial_and_cn(top_ids, bottom_ids, force=args.force)
    summarize_cn_lift()

    manifest = {
        "n_slides_model": int(slides.slide_id.nunique()),
        "n_patients": int(slides.ESD_id.nunique()),
        "n_positive_patients": int(slides.loc[slides.group == 1, "ESD_id"].nunique()),
        "n_cell_level_slides": len(expected),
        "patch_size_level0": 512,
        "mpp_level0": MPP,
        "top_stromal_clusters": top_ids,
        "bottom_stromal_clusters": bottom_ids,
        "inferential_unit": "ESD_id",
        "attribution": "out-of-fold feature-level gradient×input",
    }
    with open(OUT_DIR / "revision_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

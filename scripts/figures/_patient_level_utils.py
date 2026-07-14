"""Shared helpers for the patient-level v3 revision.

The legacy pipeline assigned folds at slide level even though several slides can
belong to the same ESD specimen.  This module rebuilds the cohort at the ESD-id
level and provides small statistical helpers used by the revised figures.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


BASE = Path(os.environ.get("ESCA_BASE", "/path/to/ESCA"))
LEGACY_GROUP_CSV = BASE / "2_result/2_data_preprocess/group2.csv"
PATIENT_GROUP_CSV = BASE / "2_result/2_data_preprocess/group2_patient_cv.csv"
FEATURE_DIR = BASE / "2_result/1_embedding/20x_256px_0px_overlap/features_uni_v2"

SEED = 42


def build_patient_cv(force: bool = False) -> pd.DataFrame:
    """Create leakage-free five-fold splits at the ESD-id level.

    Parameters
    ----------
    force:
        Rebuild the table even if the output already exists.

    Returns
    -------
    pandas.DataFrame
        One row per WSI with ``patient_fold`` and ``fold_0`` ... ``fold_4``.
    """

    if PATIENT_GROUP_CSV.exists() and not force:
        return pd.read_csv(PATIENT_GROUP_CSV, index_col=0)

    slides = pd.read_csv(LEGACY_GROUP_CSV, index_col=0).copy()
    available = {p.stem for p in FEATURE_DIR.glob("*.h5")}
    slides = slides[slides["slide_id"].astype(str).isin(available)].copy()
    slides["slide_id"] = slides["slide_id"].astype(str)
    slides["ESD_id"] = slides["ESD_id"].astype(str)
    slides["group"] = pd.to_numeric(slides["group"], errors="raise").astype(int)

    label_counts = slides.groupby("ESD_id", observed=True)["group"].nunique()
    if (label_counts != 1).any():
        bad = label_counts[label_counts != 1].index.tolist()
        raise ValueError(f"Conflicting labels within ESD_id: {bad[:5]}")

    patients = (
        slides.groupby("ESD_id", observed=True)
        .agg(group=("group", "first"), n_slides=("slide_id", "size"))
        .reset_index()
        .sort_values("ESD_id")
        .reset_index(drop=True)
    )
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    patients["patient_fold"] = -1
    for fold, (_, test_idx) in enumerate(splitter.split(patients, patients["group"])):
        patients.loc[test_idx, "patient_fold"] = fold

    slides = slides.drop(columns=[c for c in slides.columns if c.startswith("fold_")])
    slides = slides.merge(
        patients[["ESD_id", "patient_fold", "n_slides"]],
        on="ESD_id",
        how="left",
        validate="many_to_one",
    )
    for fold in range(5):
        slides[f"fold_{fold}"] = np.where(
            slides["patient_fold"] == fold, "test", "train"
        )

    # 硬性防泄漏检查：同一 ESD_id 在每折只能属于 train 或 test 一侧。
    for fold in range(5):
        train_ids = set(slides.loc[slides[f"fold_{fold}"] == "train", "ESD_id"])
        test_ids = set(slides.loc[slides[f"fold_{fold}"] == "test", "ESD_id"])
        overlap = train_ids & test_ids
        if overlap:
            raise AssertionError(f"Patient leakage in fold {fold}: {sorted(overlap)[:5]}")

    PATIENT_GROUP_CSV.parent.mkdir(parents=True, exist_ok=True)
    slides.to_csv(PATIENT_GROUP_CSV)
    return slides


def patient_table(slides: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return one row per ESD id from the leakage-free slide table."""

    slides = build_patient_cv() if slides is None else slides
    return (
        slides.groupby("ESD_id", observed=True)
        .agg(
            group=("group", "first"),
            patient_fold=("patient_fold", "first"),
            n_slides=("slide_id", "size"),
        )
        .reset_index()
    )


def bh_fdr(pvalues: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values preserving input order."""

    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    n = len(ranked)
    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.clip(adjusted, 0.0, 1.0)
    return out


def bootstrap_mean_ci(
    values: Iterable[float],
    n_boot: int = 5_000,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """Return mean and percentile bootstrap 95% CI."""

    x = np.asarray(list(values), dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    boot = x[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(x.mean()), float(lo), float(hi)


def cliffs_delta(x: Iterable[float], y: Iterable[float]) -> float:
    """Cliff's delta for two independent samples."""

    a = np.asarray(list(x), dtype=float)
    b = np.asarray(list(y), dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if not len(a) or not len(b):
        return np.nan
    # 数据量仅为患者级，显式广播可读且稳定。
    return float((np.greater.outer(a, b).sum() - np.less.outer(a, b).sum()) / (len(a) * len(b)))


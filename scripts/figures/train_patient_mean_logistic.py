"""Nested-CV patient-level linear UNI-feature benchmark.

This deliberately low-capacity comparator tests whether any patient-level
signal remains after correcting the legacy slide-level data leakage.  Each ESD
is represented by the equal-weighted mean of its WSI mean UNI-2h embeddings.
Regularisation strength is selected only inside each outer training fold.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from _patient_level_utils import BASE, FEATURE_DIR, SEED, build_patient_cv, patient_table


OUT_DIR = BASE / "2_result/3_ABMIL_train/patient_level_v3_linear_benchmark"
MODEL_DIR = OUT_DIR / "models"
PRED_DIR = OUT_DIR / "predictions"
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]


def load_patient_means(slides: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Return patient metadata and an equal-WSI-weighted UNI feature mean."""

    cache = OUT_DIR / "patient_mean_features.npz"
    prior_cache = BASE / "2_result/3_ABMIL_train/patient_level_v3/patient_mean_features.npz"
    if cache.exists():
        stored = np.load(cache, allow_pickle=True)
        patient = pd.DataFrame(
            {
                "ESD_id": stored["ESD_id"].astype(str),
                "group": stored["group"].astype(int),
                "patient_fold": stored["patient_fold"].astype(int),
                "n_slides": stored["n_slides"].astype(int),
            }
        )
        return patient, stored["X"].astype(np.float32)
    if prior_cache.exists():
        stored = np.load(prior_cache, allow_pickle=True)
        patient = pd.DataFrame(
            {
                "ESD_id": stored["ids"].astype(str),
                "group": stored["y"].astype(int),
                "patient_fold": stored["folds"].astype(int),
            }
        )
        patient["n_slides"] = patient.ESD_id.map(
            slides.groupby("ESD_id", observed=True).slide_id.size()
        ).astype(int)
        X = stored["X"].astype(np.float32)
        np.savez_compressed(
            cache,
            ESD_id=patient.ESD_id.to_numpy(),
            group=patient.group.to_numpy(),
            patient_fold=patient.patient_fold.to_numpy(),
            n_slides=patient.n_slides.to_numpy(),
            X=X,
        )
        return patient, X

    means = {}
    for slide_id in slides.slide_id.astype(str):
        with h5py.File(FEATURE_DIR / f"{slide_id}.h5", "r") as handle:
            means[slide_id] = np.asarray(handle["features"][:], dtype=np.float32).mean(axis=0)
    patient = patient_table(slides).copy()
    patient["ESD_id"] = patient.ESD_id.astype(str)
    X = np.stack(
        [
            np.stack([means[s] for s in slides.loc[slides.ESD_id == pid, "slide_id"]]).mean(axis=0)
            for pid in patient.ESD_id
        ]
    ).astype(np.float32)
    np.savez_compressed(
        cache,
        ESD_id=patient.ESD_id.to_numpy(),
        group=patient.group.to_numpy(),
        patient_fold=patient.patient_fold.to_numpy(),
        n_slides=patient.n_slides.to_numpy(),
        X=X,
    )
    return patient, X


def choose_c(X: np.ndarray, y: np.ndarray, seed: int) -> tuple[float, pd.DataFrame]:
    """Select C by inner patient-level mean AUC."""

    inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    rows = []
    for c in C_GRID:
        scores = []
        for tr, va in inner.split(X, y):
            scaler = StandardScaler().fit(X[tr])
            clf = LogisticRegression(
                C=c,
                class_weight="balanced",
                max_iter=10_000,
                solver="liblinear",
                random_state=seed,
            ).fit(scaler.transform(X[tr]), y[tr])
            scores.append(roc_auc_score(y[va], clf.predict_proba(scaler.transform(X[va]))[:, 1]))
        rows.append({"C": c, "inner_auc_mean": float(np.mean(scores)), "inner_auc_sd": float(np.std(scores))})
    table = pd.DataFrame(rows)
    selected = float(table.sort_values(["inner_auc_mean", "C"], ascending=[False, True]).iloc[0].C)
    return selected, table


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    slides = build_patient_cv()
    slides["ESD_id"] = slides.ESD_id.astype(str)
    patient, X = load_patient_means(slides)
    y = patient.group.to_numpy(dtype=int)
    folds = patient.patient_fold.to_numpy(dtype=int)

    pred_rows = []
    summary = []
    for fold in range(5):
        tr = folds != fold
        te = ~tr
        c, inner = choose_c(X[tr], y[tr], SEED + fold)
        inner.assign(outer_fold=fold).to_csv(PRED_DIR / f"inner_selection_fold{fold}.csv", index=False)
        scaler = StandardScaler().fit(X[tr])
        clf = LogisticRegression(
            C=c,
            class_weight="balanced",
            max_iter=10_000,
            solver="liblinear",
            random_state=SEED + fold,
        ).fit(scaler.transform(X[tr]), y[tr])
        probability = clf.predict_proba(scaler.transform(X[te]))[:, 1]
        for idx, p in zip(np.flatnonzero(te), probability):
            pred_rows.append(
                {
                    "ESD_id": patient.ESD_id.iloc[idx],
                    "y_true": int(y[idx]),
                    "fold": fold,
                    "n_slides": int(patient.n_slides.iloc[idx]),
                    "probability": float(p),
                    "logit": float(np.log(p / (1 - p))),
                }
            )
        np.savez_compressed(
            MODEL_DIR / f"linear_mean_uni_fold{fold}.npz",
            scaler_mean=scaler.mean_,
            scaler_scale=scaler.scale_,
            coefficient=clf.coef_.ravel(),
            intercept=clf.intercept_,
            C=np.asarray(c),
        )
        summary.append(
            {
                "fold": fold,
                "selected_C": c,
                "outer_auc": float(roc_auc_score(y[te], probability)),
                "outer_auprc": float(average_precision_score(y[te], probability)),
            }
        )

    pred = pd.DataFrame(pred_rows).sort_values(["fold", "ESD_id"])
    pred.to_csv(PRED_DIR / "oof_patient_predictions.csv", index=False)
    fold_table = pd.DataFrame(summary)
    fold_table.to_csv(PRED_DIR / "oof_fold_performance.csv", index=False)
    output = {
        "n_patients": int(len(pred)),
        "n_positive": int(pred.y_true.sum()),
        "oof_auc": float(roc_auc_score(pred.y_true, pred.probability)),
        "oof_auprc": float(average_precision_score(pred.y_true, pred.probability)),
        "mean_fold_auc": float(fold_table.outer_auc.mean()),
        "sd_fold_auc": float(fold_table.outer_auc.std(ddof=1)),
        "feature_aggregation": "equal-weighted mean of WSI mean UNI-2h embeddings",
        "model_selection": "nested patient-level four-fold CV in each outer training fold",
    }
    with open(PRED_DIR / "benchmark_summary.json", "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()

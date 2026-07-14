"""Summarise leakage-free patient-level OOF performance with uncertainty."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from _patient_level_utils import BASE, SEED


PRED_PATH = (
    BASE / "2_result/3_ABMIL_train/patient_level_v3/predictions/oof_patient_predictions.csv"
)
OUT_DIR = BASE / "2_result/patient_level_v3/stats"


def youden_threshold(y_true: np.ndarray, score: np.ndarray) -> float:
    """Return the threshold that maximises Youden's J."""

    fpr, tpr, thresholds = roc_curve(y_true, score)
    finite = np.isfinite(thresholds)
    idx = np.argmax((tpr - fpr)[finite])
    return float(thresholds[finite][idx])


def metric_bundle(y_true: np.ndarray, score: np.ndarray, pred: np.ndarray) -> dict:
    """Compute patient-level discrimination and classification metrics."""

    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "auc": float(roc_auc_score(y_true, score)),
        "auprc": float(average_precision_score(y_true, score)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else np.nan,
        "specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, score)),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def stratified_bootstrap(
    frame: pd.DataFrame,
    n_boot: int = 10_000,
) -> pd.DataFrame:
    """Bootstrap metrics while preserving positive/negative sample counts."""

    rng = np.random.default_rng(SEED)
    pos = frame.index[frame.y_true == 1].to_numpy()
    neg = frame.index[frame.y_true == 0].to_numpy()
    rows = []
    for _ in range(n_boot):
        idx = np.concatenate(
            [rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)]
        )
        sub = frame.loc[idx]
        rows.append(
            metric_bundle(
                sub.y_true.to_numpy(),
                sub.probability.to_numpy(),
                sub.crossfit_prediction.to_numpy(),
            )
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(PRED_PATH, dtype={"ESD_id": str}).reset_index(drop=True)
    if pred.ESD_id.nunique() != len(pred):
        raise AssertionError("OOF predictions must contain one row per ESD_id")
    if set(pred.fold.unique()) != set(range(5)):
        raise AssertionError("All five outer folds are required")

    pred["crossfit_threshold"] = np.nan
    pred["crossfit_prediction"] = 0
    threshold_rows = []
    for fold in range(5):
        reference = pred[pred.fold != fold]
        threshold = youden_threshold(
            reference.y_true.to_numpy(), reference.probability.to_numpy()
        )
        mask = pred.fold == fold
        pred.loc[mask, "crossfit_threshold"] = threshold
        pred.loc[mask, "crossfit_prediction"] = (
            pred.loc[mask, "probability"] >= threshold
        ).astype(int)
        threshold_rows.append({"fold": fold, "threshold": threshold})

    observed = metric_bundle(
        pred.y_true.to_numpy(),
        pred.probability.to_numpy(),
        pred.crossfit_prediction.to_numpy(),
    )
    boot = stratified_bootstrap(pred)
    ci_rows = []
    for metric in ["auc", "auprc", "sensitivity", "specificity", "f1", "brier"]:
        lo, hi = boot[metric].quantile([0.025, 0.975])
        ci_rows.append(
            {
                "metric": metric,
                "estimate": observed[metric],
                "ci95_low": float(lo),
                "ci95_high": float(hi),
            }
        )
    pd.DataFrame(ci_rows).to_csv(OUT_DIR / "oof_performance_ci.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(OUT_DIR / "crossfit_thresholds.csv", index=False)
    pred.to_csv(OUT_DIR / "oof_patient_predictions_audited.csv", index=False)

    fold_rows = []
    for fold, sub in pred.groupby("fold", observed=True):
        fold_rows.append(
            {
                "fold": int(fold),
                "n_patients": len(sub),
                "n_positive": int(sub.y_true.sum()),
                "auc": float(roc_auc_score(sub.y_true, sub.probability)),
                "auprc": float(average_precision_score(sub.y_true, sub.probability)),
            }
        )
    pd.DataFrame(fold_rows).to_csv(OUT_DIR / "oof_fold_performance.csv", index=False)

    fpr, tpr, roc_threshold = roc_curve(pred.y_true, pred.probability)
    pd.DataFrame(
        {"fpr": fpr, "tpr": tpr, "threshold": roc_threshold}
    ).to_csv(OUT_DIR / "oof_roc_curve.csv", index=False)
    precision, recall, pr_threshold = precision_recall_curve(
        pred.y_true, pred.probability
    )
    pd.DataFrame(
        {
            "recall": recall,
            "precision": precision,
            "threshold": np.r_[pr_threshold, np.nan],
        }
    ).to_csv(OUT_DIR / "oof_pr_curve.csv", index=False)

    # Five quantile bins are more defensible than ten bins for n=74.
    pred["calibration_bin"] = pd.qcut(
        pred.probability, q=5, duplicates="drop", labels=False
    )
    calibration = (
        pred.groupby("calibration_bin", observed=True)
        .agg(
            n=("ESD_id", "size"),
            mean_probability=("probability", "mean"),
            observed_fraction=("y_true", "mean"),
        )
        .reset_index()
    )
    calibration.to_csv(OUT_DIR / "oof_calibration_bins.csv", index=False)

    rng = np.random.default_rng(SEED)
    permutation_auc = np.empty(10_000, dtype=float)
    y = pred.y_true.to_numpy()
    score = pred.probability.to_numpy()
    for i in range(len(permutation_auc)):
        permutation_auc[i] = roc_auc_score(rng.permutation(y), score)
    auc_p = float((1 + np.sum(permutation_auc >= observed["auc"])) / 10_001)

    summary = {
        "n_patients": int(len(pred)),
        "n_positive": int(pred.y_true.sum()),
        "positive_prevalence": float(pred.y_true.mean()),
        **observed,
        "auc_permutation_p_one_sided": auc_p,
        "threshold_rule": "Youden threshold estimated from the other four OOF folds",
        "bootstrap_replicates": 10_000,
    }
    with open(OUT_DIR / "oof_performance_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

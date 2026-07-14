"""Figure 2 — model performance + MIL architecture ablation.

Six panels:
  (a) Per-fold ROC + mean
  (b) Per-fold PR + mean
  (c) Confusion matrix at Youden J threshold (aggregated)
  (d) Calibration curve (raw vs temperature-scaled vs Platt)
  (e) AUC / Sens / Spec / F1 bar chart across 6 MIL architectures
  (f) AUC-vs-F1 scatter highlighting gated ABMIL
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from figure_utils import (
    setup_paper_style, panel_label, savefig_paper,
    FIG_FULL_WIDTH, FIG_FULL_HEIGHT,
)

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
EVAL = os.path.join(BASE, "2_result", "3_ABMIL_train", "eval_export")
ABLATION_CSV = os.path.join(BASE, "2_result", "3_ABMIL_train",
                             "ablation_decoder", "ablation_decoder_results.csv")
OUT = os.path.join(BASE, "3_paper", "figure", "version3",
                   "figure2_model_performance_and_ablation")

MODEL_LABEL = {
    "transformer_mil": "TransformerMIL",
    "abmil_gated": "ABMIL\n(gated)",
    "abmil_ungated": "ABMIL\n(ungated)",
    "mean_pooling": "Mean",
    "max_pooling": "Max",
    "feather": "Feather",
}


def load_roc_per_fold():
    tprs, aucs = [], []
    mean_fpr = np.linspace(0, 1, 100)
    for fold in range(5):
        df = pd.read_csv(os.path.join(EVAL, "roc", f"roc_fold{fold}.csv"))
        tpr = np.interp(mean_fpr, df["fpr"].values, df["tpr"].values)
        tpr[0] = 0
        tprs.append(tpr)
        aucs.append(np.trapz(tpr, mean_fpr))
    return mean_fpr, tprs, aucs


def load_pr_per_fold():
    precs, recs = [], []
    for fold in range(5):
        df = pd.read_csv(os.path.join(EVAL, "pr", f"pr_fold{fold}.csv"))
        precs.append(df["precision"].values)
        recs.append(df["recall"].values)
    return precs, recs


def youden_threshold(y_true, probs):
    order = np.argsort(probs)[::-1]
    p = probs[order]; y = y_true[order]
    n_pos = y.sum(); n_neg = len(y) - n_pos
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    tpr = tp / max(n_pos, 1); fpr = fp / max(n_neg, 1)
    j = tpr - fpr
    return p[np.argmax(j)]


def panel_roc(ax, mean_fpr, tprs, aucs):
    for i, tpr in enumerate(tprs):
        ax.plot(mean_fpr, tpr, alpha=0.45, lw=0.6,
                label=f"Fold {i + 1} (AUC={aucs[i]:.2f})")
    mean_tpr = np.mean(tprs, axis=0); std_tpr = np.std(tprs, axis=0)
    ax.plot(mean_fpr, mean_tpr, color="#1A365D", lw=1.4,
            label=f"Mean ROC (AUC={np.mean(aucs):.3f}±{np.std(aucs):.3f})")
    ax.fill_between(mean_fpr, np.maximum(mean_tpr - std_tpr, 0),
                    np.minimum(mean_tpr + std_tpr, 1),
                    color="#1A365D", alpha=0.15, lw=0)
    ax.plot([0, 1], [0, 1], "--", color="#A0AEC0", lw=0.5)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=4.5)
    panel_label(ax, "a")


def panel_pr(ax, precs, recs):
    common_rec = np.linspace(0, 1, 100)
    interp_precs = []
    for p, r in zip(precs, recs):
        order = np.argsort(r)
        interp = np.interp(common_rec, r[order], p[order])
        interp_precs.append(interp)
        ax.plot(r, p, alpha=0.45, lw=0.6)
    mean_p = np.mean(interp_precs, axis=0)
    ax.plot(common_rec, mean_p, color="#742A2A", lw=1.4,
            label=f"Mean PR (AUPRC={np.trapz(mean_p, common_rec):.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", fontsize=4.5)
    panel_label(ax, "b")


def panel_cm(ax):
    pred_csv = os.path.join(EVAL, "val_predictions_all_calibrated.csv")
    df = pd.read_csv(pred_csv)
    y_true = df["y_true"].values
    y_pred = np.zeros_like(y_true)
    thresh_used = []
    for fold, sub in df.groupby("fold"):
        t = youden_threshold(sub["y_true"].values, sub["y_pred_proba"].values)
        mask = df["fold"].values == fold
        y_pred[mask] = (df.loc[mask, "y_pred_proba"].values >= t).astype(int)
        thresh_used.append(t)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    cm = np.array([[tn, fp], [fn, tp]])
    im = ax.imshow(cm, cmap="Blues", aspect="equal")
    for i in range(2):
        for j in range(2):
            txt_color = "white" if cm[i, j] > cm.max() / 2 else "#1A202C"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=6.5, color=txt_color)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Non-met", "Met"]); ax.set_yticklabels(["Non-met", "Met"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    sens = tp / (tp + fn) if (tp + fn) else 0
    spec = tn / (tn + fp) if (tn + fp) else 0
    ax.set_title(f"Sens={sens:.2f}  Spec={spec:.2f}\nmean Youden J = {np.mean(thresh_used):.2f}",
                 fontsize=5.5)
    panel_label(ax, "c")


def panel_calibration(ax):
    pred_csv = os.path.join(EVAL, "val_predictions_all_calibrated.csv")
    df = pd.read_csv(pred_csv)
    y_true = df["y_true"].values
    ax.plot([0, 1], [0, 1], "--", color="#A0AEC0", lw=0.5, label="Perfect")

    def _bin(probs, n_bins=10):
        bins = np.linspace(0, 1, n_bins + 1); xs, ys = [], []
        for i in range(n_bins):
            m = (probs >= bins[i]) & (probs < bins[i + 1])
            if i == n_bins - 1: m |= (probs == 1.0)
            if m.sum() > 5:
                xs.append(probs[m].mean()); ys.append(y_true[m].mean())
        return np.array(xs), np.array(ys)

    def _ece(probs, n_bins=10):
        bins = np.linspace(0, 1, n_bins + 1); n = len(y_true); e = 0.0
        for i in range(n_bins):
            m = (probs >= bins[i]) & (probs < bins[i + 1])
            if i == n_bins - 1: m |= (probs == 1.0)
            if m.sum():
                e += (m.sum() / n) * abs(probs[m].mean() - y_true[m].mean())
        return e

    curves = []
    if "y_pred_proba_raw" in df.columns:
        curves.append(("Raw", df["y_pred_proba_raw"].values, "#A0AEC0", "o-"))
    if "y_pred_proba_ts_global" in df.columns:
        curves.append(("Temp-scaled", df["y_pred_proba_ts_global"].values, "#DD6B20", "s-"))
    if "y_pred_proba_platt_global" in df.columns:
        curves.append(("Platt", df["y_pred_proba_platt_global"].values, "#319795", "^-"))
    if not curves:
        curves.append(("Model", df["y_pred_proba"].values, "#3182CE", "o-"))
    for name, probs, color, marker in curves:
        xs, ys = _bin(probs)
        e = _ece(probs)
        ax.plot(xs, ys, marker, color=color, lw=1.0, ms=3,
                label=f"{name} (ECE={e:.2f})")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraction of positives")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(loc="upper left", fontsize=4.5)
    panel_label(ax, "d")


def panel_ablation(ax, abl):
    metrics = [("auc_mean", "auc_std", "AUC"),
               ("sens_mean", "sens_std", "Sensitivity"),
               ("spec_mean", "spec_std", "Specificity"),
               ("f1_mean", "f1_std", "F1")]
    abl = abl.sort_values("auc_mean", ascending=False).reset_index(drop=True)
    abl["Label"] = abl["model"].map(MODEL_LABEL)
    x = np.arange(len(abl))
    width = 0.20
    colors = ["#2C5282", "#2F855A", "#B7791F", "#9B2C2C"]
    for i, (m, s, lab) in enumerate(metrics):
        off = (i - 1.5) * width
        ax.bar(x + off, abl[m], width=width, yerr=abl[s], capsize=1.5,
               color=colors[i], label=lab, error_kw=dict(elinewidth=0.5))
    ax.set_xticks(x); ax.set_xticklabels(abl["Label"], fontsize=5)
    ax.set_ylim(0.4, 1.05); ax.set_ylabel("Score")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18),
              fontsize=4.5, columnspacing=0.8)
    # highlight gated ABMIL
    gated_idx = abl.index[abl["model"] == "abmil_gated"][0]
    ax.add_patch(Rectangle((gated_idx - 0.5, 0.4), 1, 0.65,
                           facecolor="#FFF5B1", edgecolor="none",
                           alpha=0.4, zorder=0))
    panel_label(ax, "e")


def panel_auc_f1(ax, abl):
    for _, r in abl.iterrows():
        is_gated = r["model"] == "abmil_gated"
        ax.errorbar(r["auc_mean"], r["f1_mean"],
                    xerr=r["auc_std"], yerr=r["f1_std"],
                    fmt="D" if is_gated else "o",
                    ms=5 if is_gated else 3.5,
                    color="#C53030" if is_gated else "#2D3748",
                    elinewidth=0.5, capsize=1.5,
                    zorder=5 if is_gated else 3)
        ax.annotate(MODEL_LABEL.get(r["model"], r["model"]).replace("\n", " "),
                    (r["auc_mean"], r["f1_mean"]),
                    xytext=(4, 2), textcoords="offset points",
                    fontsize=4.5, color="#1A202C")
    ax.set_xlabel("AUC"); ax.set_ylabel("F1 score")
    ax.set_xlim(0.78, 0.97); ax.set_ylim(0.45, 0.90)
    panel_label(ax, "f")


def main():
    setup_paper_style()
    fig = plt.figure(figsize=(FIG_FULL_WIDTH, FIG_FULL_HEIGHT * 0.78))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.0],
                          hspace=0.50, wspace=0.55)
    ax_roc = fig.add_subplot(gs[0, 0]); ax_pr = fig.add_subplot(gs[0, 1])
    ax_cm = fig.add_subplot(gs[0, 2]); ax_cal = fig.add_subplot(gs[0, 3])
    ax_ab = fig.add_subplot(gs[1, :3]); ax_sc = fig.add_subplot(gs[1, 3])

    mean_fpr, tprs, aucs = load_roc_per_fold()
    panel_roc(ax_roc, mean_fpr, tprs, aucs)
    precs, recs = load_pr_per_fold()
    panel_pr(ax_pr, precs, recs)
    panel_cm(ax_cm)
    panel_calibration(ax_cal)

    abl = pd.read_csv(ABLATION_CSV)
    panel_ablation(ax_ab, abl)
    panel_auc_f1(ax_sc, abl)

    savefig_paper(fig, OUT)
    plt.close(fig)


if __name__ == "__main__":
    main()

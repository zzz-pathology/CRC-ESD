"""Table 2 — ABMIL-gated 5-fold CV performance at Youden's J-optimised threshold.

Canonical source is the ablation_decoder_results.csv (which already applies Youden's J
within-fold and is consistent with the ablation run used for Table 3 / Figure 2 panel
e–f). The cross_validation_results_full.csv contains default-threshold metrics that
under-state sensitivity and F1.
"""

import os
import pandas as pd
from scipy import stats as sstats

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
OUT_DIR = os.path.join(BASE, "3_paper", "figure", "version3")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    abl = pd.read_csv(os.path.join(
        BASE, "2_result", "3_ABMIL_train", "ablation_decoder",
        "ablation_decoder_results.csv"
    ))
    row = abl.loc[abl["model"] == "abmil_gated"].iloc[0]
    pairs = {
        "AUC":         (row["auc_mean"],  row["auc_std"]),
        "F1":          (row["f1_mean"],   row["f1_std"]),
        "Sensitivity": (row["sens_mean"], row["sens_std"]),
        "Specificity": (row["spec_mean"], row["spec_std"]),
    }

    # Also pull per-fold AUC (for figure 2 panel d sanity)
    per_fold_full = pd.read_csv(os.path.join(
        BASE, "2_result", "3_ABMIL_train", "eval_export",
        "cross_validation_results_full.csv"
    ))

    # 95% CI for AUC via mean +- 1.96*sem-style approx (5-fold => t-dist)
    sem = row["auc_std"] / (5 ** 0.5)
    tval = sstats.t.ppf(0.975, df=4)
    ci_low = row["auc_mean"] - tval * sem
    ci_high = row["auc_mean"] + tval * sem

    summary_rows = [
        ("Mean ± SD across folds (Youden J threshold)", "", "", ""),
    ]
    metrics_display = [
        ("AUC", pairs["AUC"][0], pairs["AUC"][1]),
        ("Sensitivity", pairs["Sensitivity"][0], pairs["Sensitivity"][1]),
        ("Specificity", pairs["Specificity"][0], pairs["Specificity"][1]),
        ("F1 score", pairs["F1"][0], pairs["F1"][1]),
    ]

    md_lines = [
        "# Table 2. ABMIL-gated 5-fold cross-validation performance",
        "",
        f"Decision threshold: Youden's J statistic, optimised per fold. Mean ± SD across 5 folds.",
        f"AUC 95% CI (t-distribution, df=4): [{ci_low:.3f}, {ci_high:.3f}].",
        "",
        "| Metric | Mean ± SD |",
        "|---|---|",
    ]
    for name, mean, sd in metrics_display:
        md_lines.append(f"| {name} | {mean:.3f} ± {sd:.3f} |")

    md_lines += [
        "",
        "**Per-fold AUC** (from `cross_validation_results_full.csv`):",
        "",
        "| Fold | AUC |",
        "|---|---|",
    ]
    for _, r in per_fold_full.iterrows():
        md_lines.append(f"| {int(r['Fold'])} | {r['AUC']:.3f} |")

    out_csv = os.path.join(OUT_DIR, "table2_model_accuracy.csv")
    pd.DataFrame({"Metric": [m[0] for m in metrics_display],
                  "Mean":   [m[1] for m in metrics_display],
                  "SD":     [m[2] for m in metrics_display]}
                 ).to_csv(out_csv, index=False)
    md_out = os.path.join(OUT_DIR, "table2_model_accuracy.md")
    with open(md_out, "w") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"wrote {out_csv}\nwrote {md_out}")
    for name, mean, sd in metrics_display:
        print(f"  {name}: {mean:.3f} ± {sd:.3f}")


if __name__ == "__main__":
    main()

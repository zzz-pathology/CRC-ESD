"""Table 3 — MIL architecture ablation across 6 aggregation backbones."""

import os
import pandas as pd

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
OUT_DIR = os.path.join(BASE, "3_paper", "figure", "version3")
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_LABEL = {
    "transformer_mil": "TransformerMIL",
    "abmil_gated": "ABMIL (gated)",
    "abmil_ungated": "ABMIL (ungated)",
    "mean_pooling": "Mean Pooling",
    "max_pooling": "Max Pooling",
    "feather": "FeatherSlideEncoder",
}


def main():
    df = pd.read_csv(os.path.join(
        BASE, "2_result", "3_ABMIL_train", "ablation_decoder",
        "ablation_decoder_results.csv"
    ))
    df["Model"] = df["model"].map(MODEL_LABEL).fillna(df["model"])
    df = df.sort_values("auc_mean", ascending=False).reset_index(drop=True)

    def fmt(mean, sd, d=3):
        return f"{mean:.{d}f} ± {sd:.{d}f}"

    out = pd.DataFrame({
        "Model": df["Model"],
        "AUC": [fmt(m, s) for m, s in zip(df["auc_mean"], df["auc_std"])],
        "Sensitivity": [fmt(m, s) for m, s in zip(df["sens_mean"], df["sens_std"])],
        "Specificity": [fmt(m, s) for m, s in zip(df["spec_mean"], df["spec_std"])],
        "F1": [fmt(m, s) for m, s in zip(df["f1_mean"], df["f1_std"])],
    })
    out_csv = os.path.join(OUT_DIR, "table3_ablation.csv")
    out.to_csv(out_csv, index=False)

    md_lines = [
        "# Table 3. MIL architecture ablation (5-fold CV)",
        "",
        "Sorted by AUC (high → low). All models share UNI-2h (1536-d) patch features.",
        "",
        "| Model | AUC | Sensitivity | Specificity | F1 |",
        "|---|---|---|---|---|",
    ]
    for _, r in out.iterrows():
        md_lines.append(f"| {r['Model']} | {r['AUC']} | {r['Sensitivity']} | {r['Specificity']} | {r['F1']} |")
    md_out = os.path.join(OUT_DIR, "table3_ablation.md")
    with open(md_out, "w") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"wrote {out_csv}\nwrote {md_out}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

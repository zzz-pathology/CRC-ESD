"""Table 1 — clinical characteristics of the 113-patient cohort, met vs non-met.

Reads `0_rawData/metadata.tsv` (Chinese column headers) and outputs CSV + Markdown
into `3_paper/figure/version3/`.
"""

import os
import numpy as np
import pandas as pd
from scipy import stats

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
META_PATH = os.path.join(BASE, "0_rawData", "metadata.tsv")
OUT_DIR = os.path.join(BASE, "3_paper", "figure", "version3")
os.makedirs(OUT_DIR, exist_ok=True)


LOC_MAP = {"直肠": "Rectum", "结肠": "Colon"}
GENDER_MAP = {"男": "Male", "女": "Female"}


def classify_n_stage(s):
    if pd.isna(s):
        return "Unknown"
    s = str(s).upper()
    if "N1" in s or "N2" in s:
        return "N+"
    if "N0" in s:
        return "N0"
    return "Unknown"


def classify_t_stage(s):
    if pd.isna(s):
        return "Unknown"
    s = str(s).upper()
    for t in ("T4", "T3", "T2", "T1", "T0"):
        if t in s:
            return f"p{t}"
    return "Unknown"


def fmt_pct(k, n):
    return f"{k} ({100 * k / max(n, 1):.1f}%)"


def cont_row(name, vals_all, vals_y, vals_n):
    vals_all = pd.Series(pd.to_numeric(vals_all, errors="coerce")).dropna()
    vals_y = pd.Series(pd.to_numeric(vals_y, errors="coerce")).dropna()
    vals_n = pd.Series(pd.to_numeric(vals_n, errors="coerce")).dropna()
    p = stats.mannwhitneyu(vals_y, vals_n, alternative="two-sided").pvalue \
        if len(vals_y) and len(vals_n) else np.nan
    return {
        "Variable": name,
        "Overall": f"{vals_all.mean():.1f} ± {vals_all.std():.1f}",
        "Metastasis": f"{vals_y.mean():.1f} ± {vals_y.std():.1f}",
        "Non-metastasis": f"{vals_n.mean():.1f} ± {vals_n.std():.1f}",
        "P-value": f"{p:.3f}" if not np.isnan(p) else "-",
    }


def cat_row(name, ser_all, ser_y, ser_n, key, n_a, n_y, n_n):
    k_a = int((ser_all == key).sum())
    k_y = int((ser_y == key).sum())
    k_n = int((ser_n == key).sum())
    return {
        "Variable": name,
        "Overall": fmt_pct(k_a, n_a),
        "Metastasis": fmt_pct(k_y, n_y),
        "Non-metastasis": fmt_pct(k_n, n_n),
        "P-value": "",
    }


def chi2_p(ser_y, ser_n):
    try:
        ct = pd.crosstab(
            pd.Series(["y"] * len(ser_y) + ["n"] * len(ser_n)),
            pd.concat([ser_y, ser_n], axis=0).astype(str).values,
        )
        if (ct.values < 5).any():
            _, p = stats.fisher_exact(ct.values) if ct.shape == (2, 2) else (None, np.nan)
            return p
        _, p, _, _ = stats.chi2_contingency(ct)
        return p
    except Exception:
        return np.nan


def main():
    df = pd.read_csv(META_PATH, sep="\t", encoding="utf-8")
    df["metastasis"] = df["metastasis"].astype(str).str.strip().str.lower()
    df["gender_en"] = df["性别"].map(GENDER_MAP).fillna(df["性别"])
    df["loc_en"] = df["部位"].map(LOC_MAP).fillna(df["部位"])
    df["n_stage"] = df["stage"].apply(classify_n_stage)
    df["t_stage"] = df["stage"].apply(classify_t_stage)

    y = df[df["metastasis"] == "yes"]
    n = df[df["metastasis"] == "no"]
    n_a, n_y, n_n = len(df), len(y), len(n)

    rows = []
    rows.append({"Variable": f"N patients", "Overall": str(n_a),
                 "Metastasis": str(n_y), "Non-metastasis": str(n_n), "P-value": "-"})
    rows.append(cont_row("Age (years)", df["年龄"], y["年龄"], n["年龄"]))

    # gender
    r = cat_row("Sex – Male", df["gender_en"], y["gender_en"], n["gender_en"],
                "Male", n_a, n_y, n_n)
    p_g = chi2_p(y["gender_en"], n["gender_en"])
    r["P-value"] = f"{p_g:.3f}" if not np.isnan(p_g) else "-"
    rows.append(r)
    rows.append(cat_row("Sex – Female", df["gender_en"], y["gender_en"], n["gender_en"],
                        "Female", n_a, n_y, n_n))

    # location
    r = cat_row("Tumor location – Rectum", df["loc_en"], y["loc_en"], n["loc_en"],
                "Rectum", n_a, n_y, n_n)
    p_l = chi2_p(y["loc_en"], n["loc_en"])
    r["P-value"] = f"{p_l:.3f}" if not np.isnan(p_l) else "-"
    rows.append(r)
    rows.append(cat_row("Tumor location – Colon", df["loc_en"], y["loc_en"], n["loc_en"],
                        "Colon", n_a, n_y, n_n))

    # T stage
    for t_lab in ["pT0", "pT1", "pT2", "pT3", "pT4"]:
        rows.append(cat_row(f"T stage – {t_lab}", df["t_stage"], y["t_stage"], n["t_stage"],
                            t_lab, n_a, n_y, n_n))

    # N stage with p-value
    p_n = chi2_p(y["n_stage"][y["n_stage"] != "Unknown"],
                 n["n_stage"][n["n_stage"] != "Unknown"])
    r = cat_row("Lymph-node status – N0", df["n_stage"], y["n_stage"], n["n_stage"],
                "N0", n_a, n_y, n_n)
    r["P-value"] = f"{p_n:.3g}" if not np.isnan(p_n) else "-"
    rows.append(r)
    rows.append(cat_row("Lymph-node status – N+", df["n_stage"], y["n_stage"], n["n_stage"],
                        "N+", n_a, n_y, n_n))

    # slides per patient — from slide_stage_metastasis_info.csv
    slide_info = pd.read_csv(os.path.join(BASE, "2_result", "3_ABMIL_train",
                                          "slide_stage_metastasis_info.csv"))
    slide_info["ESD_id"] = slide_info["ESD_id"].astype(str)
    df["ESD病理号"] = df["ESD病理号"].astype(str)
    sl = slide_info.groupby("ESD_id").size().rename("n_slides")
    df = df.join(sl, on="ESD病理号")
    df["n_slides"] = df["n_slides"].fillna(0).astype(int)
    rows.append(cont_row("Slides per patient", df["n_slides"], y.assign(n_slides=df.loc[y.index, "n_slides"])["n_slides"],
                         n.assign(n_slides=df.loc[n.index, "n_slides"])["n_slides"]))

    tbl = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "table1_clinical.csv")
    tbl.to_csv(out_csv, index=False)

    # Markdown
    md_lines = [
        "# Table 1. Clinical characteristics of the study cohort",
        "",
        "| Variable | Overall | Metastasis | Non-metastasis | P-value |",
        "|---|---|---|---|---|",
    ]
    for _, r in tbl.iterrows():
        md_lines.append(
            f"| {r['Variable']} | {r['Overall']} | {r['Metastasis']} | {r['Non-metastasis']} | {r['P-value']} |"
        )
    md_out = os.path.join(OUT_DIR, "table1_clinical.md")
    with open(md_out, "w") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"wrote {out_csv}\nwrote {md_out}")
    print(tbl.to_string(index=False))


if __name__ == "__main__":
    main()

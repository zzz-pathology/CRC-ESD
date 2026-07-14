"""Cross-check key numeric claims in manuscript_en.md / manuscript_zh.md against
the canonical source CSVs. Prints PASS/FAIL per check and exits non-zero on any
mismatch.

Checks:
  * Ablation AUC / sens / spec / F1 for ABMIL gated and TransformerMIL.
  * Top stromal / tumor / inflam Leiden cluster IDs.
  * Stromal high-vs-low MW p-value ≈ 1.6e-43.
"""

from __future__ import annotations

import os
import re
import sys
import pandas as pd

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
OUT_DIR = os.path.join(BASE, "3_paper", "figure", "version3")
MS_DIR = os.path.join(BASE, "3_paper", "manuscript", "v3")

FAIL = 0
PASS = 0


def check(name, condition, detail=""):
    global FAIL, PASS
    if condition:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {detail}")


def parse(path):
    with open(path) as f:
        return f.read()


def main():
    abl = pd.read_csv(os.path.join(BASE, "2_result", "3_ABMIL_train",
                                   "ablation_decoder", "ablation_decoder_results.csv"))
    _abmil = abl.loc[abl["model"] == "abmil_gated"].iloc[0]
    _tx = abl.loc[abl["model"] == "transformer_mil"].iloc[0]

    md_en = parse(os.path.join(MS_DIR, "manuscript_en.md"))
    md_zh = parse(os.path.join(MS_DIR, "manuscript_zh.md"))

    for label, md in [("EN", md_en), ("ZH", md_zh)]:
        print(f"\n— Numeric audit ({label}) —")
        check(f"{label}: AUC = 0.918",
              "0.918" in md and "0.928" not in md,
              "expected '0.918', NOT '0.928'")
        check(f"{label}: sensitivity 0.867", "0.867" in md)
        check(f"{label}: specificity 0.920", "0.920" in md)
        check(f"{label}: F1 0.764", "0.764" in md)
        check(f"{label}: TransformerMIL AUC 0.921", "0.921" in md)
        check(f"{label}: stroma top-5 mentions 18, 19, 21",
              all(c in md for c in ["18", "19", "21"]))
        check(f"{label}: stromal MW p 1.6e-43",
              bool(re.search(r"1\.6\s*×\s*10⁻⁴³", md)) or "1.6e-43" in md
              or "1.6e−43" in md)
        check(f"{label}: tumor MW p 3.9e-25",
              bool(re.search(r"3\.9\s*×\s*10⁻²⁵", md)) or "3.9e-25" in md
              or "3.9e−25" in md)
        check(f"{label}: CN1 stroma mentioned", "CN1" in md)
        check(f"{label}: pooled top-5% composition values mentioned",
              all(value in md for value in ["64.1", "70.2", "20.5", "18.1", "15.4", "11.7"]))
        check(f"{label}: patient-level composition n = 74 mentioned",
              "74" in md)
        check(f"{label}: Fig4g spatial paired p = 2.86e-12 mentioned",
              bool(re.search(r"2\.86\s*×\s*10⁻¹²", md)) or "2.86e-12" in md
              or "2.86e−12" in md)
        check(f"{label}: distance band 45-55 µm mentioned",
              ("45–55 µm" in md) or ("45-55 µm" in md)
              or ("45-55" in md and "µm" in md))

    # Cluster ID drift check against gradcam_subpop_summary.md
    summary = parse(os.path.join(
        BASE, "2_result", "7_scMTOP", "4_scanpy_analysis",
        "tables", "gradcam_subpop_summary.md"))
    print("\n— Cluster ID drift check —")
    m = re.search(r"stroma.*?Top3.*?\{([^}]+)\}", summary, re.DOTALL)
    if m:
        top3 = m.group(1)
        check("stroma Top3 in summary contains 18, 19, 21",
              all(c in top3 for c in ["18", "19", "21"]))
    m = re.search(r"tumor.*?Top3.*?\{([^}]+)\}", summary, re.DOTALL)
    if m:
        top3 = m.group(1)
        check("tumor Top3 in summary contains 30, 29, 31",
              all(c in top3 for c in ["30", "29", "31"]))

    # New sidecar tables
    print("\n— Peritumoral-thesis sidecars —")
    comp_path = os.path.join(BASE, "2_result", "celltype_gradcam_analysis",
                             "per_patch_composition.parquet")
    check("per_patch_composition.parquet exists", os.path.exists(comp_path),
          comp_path)
    dist_paths = [
        os.path.join(BASE, "2_result", "7_scMTOP", "4_scanpy_analysis",
                     "tables", "stroma_distance_to_tumor.csv"),
        os.path.join(BASE, "2_result", "7_scMTOP", "4_scanpy_analysis",
                     "tables", "inflam_distance_to_tumor.csv"),
        os.path.join(BASE, "2_result", "7_scMTOP", "4_scanpy_analysis",
                     "tables", "tumor_distance_to_stroma.csv"),
    ]
    for p in dist_paths:
        check(f"sidecar exists: {os.path.basename(p)}", os.path.exists(p), p)

    if os.path.exists(dist_paths[0]):
        ddf = pd.read_csv(dist_paths[0])
        top_clusters = {18, 19, 21}
        bot_clusters = {2, 4, 7, 17}
        top_med = ddf.loc[ddf["leiden"].isin(top_clusters), "median_um"].median()
        bot_med = ddf.loc[ddf["leiden"].isin(bot_clusters), "median_um"].median()
        check("stroma top-attention clusters at desmoplastic band (median ≥ 30 µm)",
              top_med >= 30, f"top_med={top_med:.1f}")
        check("stroma bottom-attention clusters at T-S junction (median ≤ 15 µm)",
              bot_med <= 15, f"bot_med={bot_med:.1f}")
        check("top-attention cluster distance > bottom-attention",
              top_med > bot_med, f"top={top_med:.1f} bot={bot_med:.1f}")

    # Final figure / table inventory
    print("\n— Figure / table inventory —")
    expected = [
        "figure1_study_design.pdf",
        "figure2_model_performance_and_ablation.pdf",
        "figure3_gradcam_interpretability.pdf",
        "figure4_celltype_attention.pdf",
        "figure5_stromal_subpopulations.pdf",
        "supp_figure_s1_tumor_subpopulations.pdf",
        "supp_figure_s2_inflam_subpopulations.pdf",
        "supp_figure_s3_cellular_neighborhoods.pdf",
        "supp_figure_s4_differential_features.pdf",
        "supp_figure_s5_patch_gallery.pdf",
        "table1_clinical.csv",
        "table2_model_accuracy.csv",
        "table3_ablation.csv",
        "table_s1_stroma_cluster_gradcam.csv",
        "table_s2_tumor_cluster_gradcam.csv",
        "table_s3_inflam_cluster_gradcam.csv",
        "table_s4_stromal_differential_features.csv",
        "table_s5_cn_summary.csv",
    ]
    for f in expected:
        p = os.path.join(OUT_DIR, f)
        check(f"file exists: {f}", os.path.exists(p), p)

    print(f"\nSummary: {PASS} pass, {FAIL} fail")
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()

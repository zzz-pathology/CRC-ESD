"""Figure 3 — Grad-CAM concentrates on peritumoral stroma.

Layout (4 rows × 7 cols GridSpec):
  Row 0  Metastasis WSI Grad-CAM overlay + 5 artifact-filtered top patches.
  Row 1  Non-metastasis counterpart.
  Row 2 (c) Cohort-level composition: a 100% stacked bar chart of tumour,
         stromal, and inflammatory cells in Top-5% Grad-CAM patches versus
         the remaining patches (left), paired with patient-level boxplots of
         each cell fraction and paired Wilcoxon significance (right). Reads
         `2_result/celltype_gradcam_analysis/per_patch_composition.parquet`.
  Rows 2-3 right (d) Multiple high-Grad-CAM patch examples from metastatic
         WSI, emphasizing repeated stromal-rich tumor-interface fields.

The artifact filter in `_patch_extraction.extract_filtered_topk` drops
near-black / near-white / low-saturation / WSI-edge tiles that occasionally
sit at the absolute top of the raw Grad-CAM ordering.
"""

from __future__ import annotations

import os
import hashlib
import subprocess
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from scipy import stats as sstats

from _patch_extraction import extract_filtered_topk
from figure_utils import (
    setup_paper_style, panel_label, savefig_paper,
    FIG_FULL_WIDTH, FIG_FULL_HEIGHT,
    CELL_COLORS,
)

warnings.filterwarnings("ignore", category=UserWarning)

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
HEATMAP_DIR = os.path.join(BASE, "2_result", "5_Advanced_Heatmaps", "heatmaps")
COMP_PATH = os.path.join(BASE, "2_result", "celltype_gradcam_analysis",
                         "per_patch_composition.parquet")
PERCELL_DIR = os.path.join(BASE, "2_result", "7_scMTOP",
                           "5_cellular_neighborhoods", "per_cell")
SCORES_DIR = os.path.join(BASE, "2_result", "5_Advanced_Heatmaps", "patch_scores")
META_CSV = os.path.join(BASE, "2_result", "3_ABMIL_train",
                        "eval_export", "val_predictions_all_calibrated.csv")
OUT = os.path.join(BASE, "3_paper", "figure", "version3",
                   "figure3_gradcam_interpretability")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
IMAGE_CACHE_DIR = os.path.join(os.path.dirname(OUT), "_image_cache")
os.makedirs(IMAGE_CACHE_DIR, exist_ok=True)

MET_SLIDE = "1079179-4-42025-06-14_04_04_28"
NONMET_SLIDE = "1227242-5-52025-07-01_04_51_22"
MET_EXAMPLE_SLIDES = [
    "1004393-4-42025-06-13_22_24_56",
    "1079179-4-42025-06-14_04_04_28",
    "1034029-2-22025-06-14_04_13_35",
    "966327-3-32025-06-13_22_02_22",
]


def _display_image_path(path, max_dim=2400):
    if not path or not os.path.exists(path):
        return path
    if os.path.getsize(path) < 20 * 1024 * 1024:
        return path
    key = hashlib.md5(path.encode("utf-8")).hexdigest()[:10]
    root = os.path.basename(path).rsplit(".", 1)[0]
    thumb = os.path.join(IMAGE_CACHE_DIR, f"{root}_{key}_max{max_dim}.png")
    if (not os.path.exists(thumb) or
            os.path.getmtime(thumb) < os.path.getmtime(path)):
        subprocess.run(
            ["vips", "thumbnail", path, thumb, str(max_dim), "--height", str(max_dim)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    return thumb


def show_image(ax, path, title=None, border_color=None):
    if path and os.path.exists(path):
        ax.imshow(mpimg.imread(_display_image_path(path)))
    else:
        ax.text(0.5, 0.5, "(missing)", ha="center", va="center")
    if title:
        ax.set_title(title, fontsize=5.5)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if border_color is not None:
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(border_color); sp.set_linewidth(0.8)


def fill_row(fig, gs, row, slide_id, status_label, status_color, panel_letter):
    heatmap_path = os.path.join(HEATMAP_DIR, slide_id, "grad_cam", "heatmap.png")
    ax_h = fig.add_subplot(gs[row, 0:2])
    show_image(ax_h, heatmap_path)
    ax_h.set_title(f"{status_label}\nGrad-CAM highlights peritumoral stroma – {slide_id[:12]}…",
                   fontsize=5.5, color=status_color)
    panel_label(ax_h, panel_letter, x=-0.04, y=1.03)

    topk = extract_filtered_topk(slide_id, k=5, pool_factor=20)
    for i in range(5):
        ax_p = fig.add_subplot(gs[row, 2 + i])
        if i < len(topk):
            show_image(ax_p, topk[i]["path"], border_color=status_color)
            ax_p.set_title(f"#{i + 1}  rank<={topk[i]['global_rank'] + 1}",
                           fontsize=5)
        else:
            ax_p.text(0.5, 0.5, "(no patches)", ha="center", va="center")
            ax_p.axis("off")


# -- panel c (cohort quantitative) -------------------------------------------
def _load_composition_with_met():
    if not os.path.exists(COMP_PATH):
        raise FileNotFoundError(
            f"{COMP_PATH} not found — run compute_patch_composition.py first")
    comp = pd.read_parquet(COMP_PATH)
    meta = pd.read_csv(META_CSV)[["slide_id", "y_true"]].drop_duplicates(
        subset="slide_id").rename(columns={"y_true": "metastasis"})
    comp = comp.merge(meta, on="slide_id", how="inner")
    comp = comp[comp["n_total"] >= 30].copy()  # drop patches with ~no cells
    denominator = comp[["n_tumor", "n_stroma", "n_inflam"]].sum(axis=1).clip(lower=1)
    for label, column in (("Tumor", "n_tumor"), ("Stromal", "n_stroma"),
                          ("Inflammatory", "n_inflam")):
        comp[f"{label.lower()}_frac"] = comp[column] / denominator * 100
    return comp


def panel_c_composition(ax_bar, ax_box, comp):
    """Show pooled and patient-level cell composition in complementary panels.

    The stacked bars pool cell counts to report the observed cohort-level
    composition. The boxplots use patient-level pooled fractions, with paired
    Wilcoxon tests comparing Top-5% patches with the remaining patches.
    """
    components = [
        ("Tumor", "n_tumor"),
        ("Stromal", "n_stroma"),
        ("Inflammatory", "n_inflam"),
    ]
    groups = [("Remaining 95%", ~comp["top5pct"]),
              ("Top-5% Grad-CAM", comp["top5pct"])]
    y_positions = np.array([0, 1])
    left = np.zeros(len(groups))

    for label, column in components:
        values = np.array([
            comp.loc[mask, column].sum()
            for _, mask in groups
        ], dtype=float)
        totals = np.array([
            comp.loc[mask, [c for _, c in components]].to_numpy().sum()
            for _, mask in groups
        ], dtype=float)
        proportions = np.divide(values, totals, out=np.zeros_like(values),
                                where=totals > 0) * 100
        bars = ax_bar.barh(y_positions, proportions, left=left, height=0.55,
                           color=CELL_COLORS[label], edgecolor="white",
                           linewidth=0.65, label=label)
        for bar, width, start in zip(bars, proportions, left):
            if width >= 7:
                in_bar_label = "Inflam." if label == "Inflammatory" else label
                ax_bar.text(start + width / 2, bar.get_y() + bar.get_height() / 2,
                            f"{in_bar_label}\n{width:.1f}%", ha="center", va="center",
                            fontsize=5, color="white", fontweight="bold")
        left += proportions

    n_patches = [int(mask.sum()) for _, mask in groups]
    ax_bar.set_yticks(y_positions)
    ax_bar.set_yticklabels([
        f"{label}\n(n = {n:,} patches)"
        for (label, _), n in zip(groups, n_patches)
    ])
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 100)
    ax_bar.set_xticks(np.arange(0, 101, 20))
    ax_bar.set_xlabel("Cell-type composition (%)")
    ax_bar.set_title("Pooled cell composition", fontsize=6)
    panel_label(ax_bar, "c", x=-0.14)

    def box_stats(values, label):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        iqr = q3 - q1
        return {
            "label": label, "q1": q1, "med": median, "q3": q3,
            "whislo": max(values.min(), q1 - 1.5 * iqr),
            "whishi": min(values.max(), q3 + 1.5 * iqr), "fliers": [],
        }

    positions = [0.0, 0.62, 1.8, 2.42, 3.6, 4.22]
    stats, colors = [], []
    patient_counts = comp.assign(
        patient_id=comp["slide_id"].str.split("-", n=1).str[0]
    ).groupby(["patient_id", "top5pct"])[[c for _, c in components]].sum()
    patient_totals = patient_counts.sum(axis=1)
    patient_fractions = patient_counts.div(patient_totals, axis=0) * 100
    p_values = []
    n_paired = None
    for label, column in components:
        fraction = patient_fractions[column].unstack("top5pct").dropna()
        rest, top = fraction[False], fraction[True]
        stats.extend([
            box_stats(rest, "Remaining 95%"),
            box_stats(top, "Top-5%"),
        ])
        colors.extend(["#D1D5DB", CELL_COLORS[label]])
        p_values.append(sstats.wilcoxon(top, rest, alternative="two-sided").pvalue)
        n_paired = len(fraction)
    boxplot = ax_box.bxp(stats, positions=positions, widths=0.48,
                         patch_artist=True, showfliers=False,
                         medianprops=dict(color="#1A202C", linewidth=0.7),
                         boxprops=dict(linewidth=0.45),
                         whiskerprops=dict(color="#4A5568", linewidth=0.45),
                         capprops=dict(color="#4A5568", linewidth=0.45))
    for patch_, color in zip(boxplot["boxes"], colors):
        patch_.set_facecolor(color)
        patch_.set_edgecolor("#4A5568")
        patch_.set_alpha(0.92)

    for i, p_value in enumerate(p_values):
        x0, x1 = positions[2 * i], positions[2 * i + 1]
        y = 106
        ax_box.plot([x0, x0, x1, x1], [y, y + 2, y + 2, y],
                    color="#1A202C", linewidth=0.5)
        p_label = "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"
        ax_box.text((x0 + x1) / 2, y + 3, p_label,
                    ha="center", va="bottom", fontsize=4.4)

    ax_box.set_xlim(-0.55, 4.8)
    ax_box.set_ylim(0, 120)
    ax_box.set_xticks([0.31, 2.11, 3.91])
    ax_box.set_xticklabels(["Tumor", "Stromal", "Inflammatory"])
    ax_box.set_ylabel("Patient-level cell fraction (%)")
    ax_box.set_title(f"Patient-level composition distribution (n = {n_paired})", fontsize=6)
    ax_box.text(0.02, 0.90, "Gray: remaining 95%\nColor: Top-5% Grad-CAM",
                transform=ax_box.transAxes, ha="left", va="top", fontsize=4.5)


# -- panel d (annotated zoom examples) ---------------------------------------
def _nearest_patch_composition(comp, slide_id, x0, y0):
    sub = comp[comp["slide_id"] == slide_id].copy()
    if sub.empty:
        return None
    sub["coord_dist"] = (sub["x"] - x0).abs() + (sub["y"] - y0).abs()
    row = sub.sort_values("coord_dist").iloc[0]
    denom = float(row[["n_tumor", "n_stroma", "n_inflam"]].sum())
    denom = max(denom, 1.0)
    return {
        "tumor": row["n_tumor"] / denom,
        "stroma": row["n_stroma"] / denom,
        "inflam": row["n_inflam"] / denom,
    }


def _draw_gradcam_patch_example(ax, slide_id, patch, comp, idx):
    img = mpimg.imread(patch["path"])
    ax.imshow(img)
    h, w = img.shape[:2]
    ax.add_patch(plt.Rectangle((2, 2), w - 4, h - 4, fill=False,
                               edgecolor="#FFD43B", linewidth=1.0, alpha=0.95))

    x0, y0 = patch["coord"]
    frac = _nearest_patch_composition(comp, slide_id, x0, y0)
    if frac is not None:
        txt = (f"S {frac['stroma'] * 100:.0f}% | "
               f"T {frac['tumor'] * 100:.0f}% | "
               f"I {frac['inflam'] * 100:.0f}%")
        ax.text(0.03, 0.05, txt, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=4.6,
                bbox=dict(facecolor="white", edgecolor="#1A202C",
                          linewidth=0.35, alpha=0.82, boxstyle="round,pad=0.18"))

    rank = patch.get("global_rank", idx)
    ax.set_title(f"{idx + 1}. {slide_id[:12]}…  rank≤{rank + 1}", fontsize=5.0)
    ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_visible(True); sp_.set_color("#1A202C"); sp_.set_linewidth(0.5)


def panel_d_zoom(ax, slide_id, comp):
    """Show one cached high-Grad-CAM H&E patch with patch-level cell composition."""
    topk = extract_filtered_topk(slide_id, k=1, pool_factor=20)
    if not topk:
        ax.text(0.5, 0.5, "(top patch missing)", ha="center", va="center")
        ax.set_xticks([]); ax.set_yticks([])
        return
    _draw_gradcam_patch_example(ax, slide_id, topk[0], comp, 0)
    panel_label(ax, "d", x=-0.10, y=1.13)


def panel_d_examples(fig, spec, comp, slide_ids=None, nrows=2):
    """Show multiple metastatic WSI examples instead of a single selected field."""
    slide_ids = list(slide_ids or MET_EXAMPLE_SLIDES)
    nrows = max(1, int(nrows))
    ncols = int(np.ceil(min(len(slide_ids), 4) / nrows))
    inner = spec.subgridspec(nrows, ncols, hspace=0.24, wspace=0.16)
    axes = []
    for i, slide_id in enumerate(slide_ids[:4]):
        ax = fig.add_subplot(inner[i // ncols, i % ncols])
        axes.append(ax)
        topk = extract_filtered_topk(slide_id, k=1, pool_factor=24)
        if topk:
            _draw_gradcam_patch_example(ax, slide_id, topk[0], comp, i)
        else:
            ax.text(0.5, 0.5, "(top patch missing)", ha="center", va="center")
            ax.set_xticks([]); ax.set_yticks([])
            for sp_ in ax.spines.values():
                sp_.set_visible(True); sp_.set_color("#1A202C"); sp_.set_linewidth(0.5)
        if i == 0:
            panel_label(ax, "d", x=-0.13, y=1.10)
    return axes


def main():
    setup_paper_style()
    fig = plt.figure(figsize=(FIG_FULL_WIDTH, FIG_FULL_HEIGHT * 1.10),
                     constrained_layout=False)
    if hasattr(fig, "set_layout_engine"):
        fig.set_layout_engine("none")
    gs = fig.add_gridspec(4, 7,
                          width_ratios=[1.4, 1.4, 1, 1, 1, 1, 1],
                          height_ratios=[0.72, 0.72, 0.72, 1.00],
                          hspace=0.36, wspace=0.20)
    fill_row(fig, gs, 0, MET_SLIDE,
             "Metastasis case (true=1, pred=0.987)", "#C53030", "a")
    fill_row(fig, gs, 1, NONMET_SLIDE,
             "Non-metastasis case (true=0, pred=0.0003)", "#2C5282", "b")

    comp = _load_composition_with_met()
    c_spec = gs[2, :].subgridspec(1, 2, width_ratios=[1.15, 0.85], wspace=0.36)
    ax_c_bar = fig.add_subplot(c_spec[0, 0])
    ax_c_box = fig.add_subplot(c_spec[0, 1])
    panel_c_composition(ax_c_bar, ax_c_box, comp)

    panel_d_examples(fig, gs[3, :], comp, nrows=1)
    fig.subplots_adjust(left=0.045, right=0.985, bottom=0.045, top=0.965)

    if hasattr(fig, "set_layout_engine"):
        fig.set_layout_engine("none")
    savefig_paper(fig, OUT, disable_layout=True)
    plt.close(fig)


if __name__ == "__main__":
    main()

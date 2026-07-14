"""Figure 4 — cell-type contribution to model attention.

Seven panels:
  (a) Representative HoVer-Net nuclear segmentation overlay (color-coded T/I/S)
  (b) Cell-type composition: all cells (baseline) vs top-5% Grad-CAM cells
  (c) Δ fraction (top-q% vs all) sweep across q ∈ {20, 10, 5, 2, 1} per cell type
      — the "diagnostic" panel that motivates the chosen percentile
  (d) Violin of per-cell Grad-CAM (z-score) split by metastasis status, per type
  (e) Per-slide tumor vs stromal mean Grad-CAM scatter, colored by metastasis
  (f) Per-slide log fold-change of cell-type fraction (top-5% / all), per type
  (g) Patient-level spatial validation: distance from stromal cells to the
      nearest tumour cell in Top-5% Grad-CAM patches versus the remainder.
"""

import os
import anndata as ad
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch, Rectangle
from scipy import stats as sstats

from figure_utils import (
    setup_paper_style, panel_label, savefig_paper,
    FIG_FULL_WIDTH, FIG_FULL_HEIGHT,
    CELL_COLORS, MET_COLORS, format_pvalue,
)

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
SCANPY_DIR = os.path.join(BASE, "2_result", "7_scMTOP", "4_scanpy_analysis", "adata")
PER_SLIDE_CSV = os.path.join(BASE, "2_result", "celltype_gradcam_analysis",
                              "celltype_gradcam_per_slide.csv")
STROMA_ATTR_PATH = os.path.join(BASE, "2_result", "patient_level_v3",
                                "cell_attribution", "stroma.parquet")
STROMA_SPATIAL_PATH = os.path.join(BASE, "2_result", "patient_level_v3",
                                   "stromal_spatial_cn_cells.parquet")
SEG_IMG = os.path.join(BASE, "2_result", "7_scMTOP", "1_segmentation",
                       "visualization_wsi_random10",
                       "1219018-6-62025-07-01_03_57_05_wsi_region_59100_19362_64100_24362.png")
OUT = os.path.join(BASE, "3_paper", "figure", "version3", "figure4_celltype_attention")
OUT_DIR = os.path.dirname(OUT)
os.makedirs(OUT_DIR, exist_ok=True)

CT_ORDER = ["Tumor", "Stromal", "Inflammatory"]
CT_KEYS  = {"Tumor": "tumor", "Stromal": "stroma", "Inflammatory": "inflam"}
CT_SHORT = {"Tumor": "Tumor", "Stromal": "Stroma", "Inflammatory": "Inflam"}


def load_pooled_cells():
    """Concatenate (sample_name, cell_type, metastasis, grad_cam) across T/I/S."""
    rows = []
    for ct in CT_ORDER:
        h5 = os.path.join(SCANPY_DIR, f"adata_{CT_KEYS[ct]}.h5ad")
        a = ad.read_h5ad(h5, backed="r")
        obs = a.obs[["sample_name", "metastasis_binary",
                     "patch_grad_cam_scores",
                     "patch_grad_cam_scores_normalized"]].copy()
        obs["cell_type"] = ct
        rows.append(obs)
        a.file.close()
    return pd.concat(rows, ignore_index=True)


def _crop_segmentation_image(img):
    """Remove exported title/legend margins while preserving the tissue field."""
    rgb = img[..., :3]
    # The exported QC images include a white title band and a small embedded
    # legend. We replace that with a manuscript-consistent legend below.
    top = max(0, int(rgb.shape[0] * 0.055))
    bottom = int(rgb.shape[0] * 0.995)
    right = int(rgb.shape[1] * 0.915)
    return rgb[top:bottom, :right]


def _relative_zoom_boxes(w, h):
    # Match the wide aspect of the tiled right column. The smaller source
    # fields are magnified without distorting the H&E morphology.
    crop_h = int(min(w, h) * 0.135)
    crop_w = int(crop_h * 2.0)
    return [
        ("1", int(w * 0.60), int(h * 0.13), crop_w, crop_h),
        ("2", int(w * 0.49), int(h * 0.50), crop_w, crop_h),
        ("3", int(w * 0.10), int(h * 0.72), crop_w, crop_h),
    ]


def panel_a(ax):
    if os.path.exists(SEG_IMG):
        img = _crop_segmentation_image(mpimg.imread(SEG_IMG))
        h, w = img.shape[:2]
        # Make the main field a context view and reserve the right half for
        # three contiguous, genuinely enlarged fields.
        canvas_w = w * 2.15
        ax.imshow(img, extent=(0, w, h, 0))
        ax.set_xlim(0, canvas_w)
        ax.set_ylim(h, 0)
        ax.set_title("HoVer-Net segmentation with tumor-interface zooms",
                     fontsize=6)

        inset_y = [2 / 3, 1 / 3, 0.0]
        for (label, x0, y0, crop_w, crop_h), y_frac in zip(_relative_zoom_boxes(w, h), inset_y):
            rect = Rectangle((x0, y0), crop_w, crop_h, fill=False,
                             edgecolor="#FFD43B", linewidth=0.8)
            ax.add_patch(rect)
            ax.text(x0 + 0.02 * crop_w, y0 + 0.16 * crop_h, label,
                    fontsize=5.0, fontweight="bold", color="#1A202C",
                    bbox=dict(facecolor="#FFD43B", edgecolor="none",
                              alpha=0.85, boxstyle="round,pad=0.08"))

            # Adjacent tiles intentionally share borders: no empty gutter.
            inset = ax.inset_axes([0.54, y_frac, 0.45, 1 / 3])
            crop = img[y0:y0 + crop_h, x0:x0 + crop_w]
            inset.imshow(crop)
            inset.set_xticks([]); inset.set_yticks([])
            for sp in inset.spines.values():
                sp.set_visible(True)
                sp.set_color("#FFD43B")
                sp.set_linewidth(1.0)
            inset.text(0.04, 0.08, label, transform=inset.transAxes,
                       fontsize=5.0, fontweight="bold", color="#1A202C",
                       bbox=dict(facecolor="#FFD43B", edgecolor="none",
                                 alpha=0.85, boxstyle="round,pad=0.08"))
            con = ConnectionPatch(
                xyA=(x0 + crop_w, y0 + crop_h * 0.5), coordsA=ax.transData,
                xyB=(0, 0.5), coordsB=inset.transAxes,
                axesA=ax, axesB=inset,
                color="#FFD43B", linewidth=0.55, alpha=0.9,
            )
            ax.add_artist(con)

        handles = [
            Line2D([0], [0], marker="o", linestyle="", color=CELL_COLORS["Tumor"],
                   markersize=3.5, label="Tumor nuclei"),
            Line2D([0], [0], marker="o", linestyle="", color=CELL_COLORS["Inflammatory"],
                   markersize=3.5, label="Inflammatory nuclei"),
            Line2D([0], [0], marker="o", linestyle="", color=CELL_COLORS["Stromal"],
                   markersize=3.5, label="Stromal nuclei"),
            Patch(facecolor="none", edgecolor="#FFD43B", linewidth=0.8,
                  label="Zoom window"),
        ]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.01),
                  fontsize=4.1, handlelength=0.8, borderpad=0.22,
                  labelspacing=0.18, frameon=True, framealpha=0.84,
                  facecolor="white", edgecolor="#A0AEC0")
    else:
        ax.text(0.5, 0.5, "(segmentation image not found)",
                ha="center", va="center")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    panel_label(ax, "a", x=-0.06, y=1.05)


def panel_b_composition(ax, pooled):
    """Baseline composition (all cells) vs top-5% Grad-CAM cells."""
    base = pooled["cell_type"].value_counts(normalize=True).reindex(CT_ORDER)
    g = pooled["patch_grad_cam_scores"].values
    thr = np.percentile(g, 95)
    top = pooled[pooled["patch_grad_cam_scores"] >= thr]
    top_frac = top["cell_type"].value_counts(normalize=True).reindex(CT_ORDER).fillna(0)

    x = np.arange(len(CT_ORDER))
    w = 0.36
    ax.bar(x - w / 2, base.values * 100, width=w, label="All cells",
           color="#A0AEC0", edgecolor="#1A202C", linewidth=0.4)
    ax.bar(x + w / 2, top_frac.values * 100, width=w, label="Top-5% Grad-CAM",
           color=[CELL_COLORS[c] for c in CT_ORDER], edgecolor="#1A202C",
           linewidth=0.4)
    for i, (b, t) in enumerate(zip(base.values, top_frac.values)):
        ax.text(i - w / 2, b * 100 + 1, f"{b * 100:.1f}", ha="center", fontsize=4.5)
        ax.text(i + w / 2, t * 100 + 1, f"{t * 100:.1f}", ha="center", fontsize=4.5)
    ax.set_xticks(x); ax.set_xticklabels([CT_SHORT[c] for c in CT_ORDER])
    ax.set_ylabel("Cell-type fraction (%)")
    ax.legend(loc="upper right", fontsize=4.8)
    ax.set_ylim(0, max(base.max(), top_frac.max()) * 110)
    ax.set_title("Top-5% attention shifts toward TME", fontsize=6)
    panel_label(ax, "b", x=-0.18, y=1.20)


def panel_c_diagnostic(ax, pooled):
    """Δfraction at multiple percentiles — sets up the choice of 5%."""
    percentiles = [20, 10, 5, 2, 1]
    base = pooled["cell_type"].value_counts(normalize=True).reindex(CT_ORDER)
    g = pooled["patch_grad_cam_scores"].values
    delta = {ct: [] for ct in CT_ORDER}
    diag_rows = []
    for q in percentiles:
        thr = np.percentile(g, 100 - q)
        top = pooled[pooled["patch_grad_cam_scores"] >= thr]
        top_frac = top["cell_type"].value_counts(normalize=True).reindex(CT_ORDER).fillna(0)
        for ct in CT_ORDER:
            d_pp = (top_frac[ct] - base[ct]) * 100
            delta[ct].append(d_pp)
            diag_rows.append({"percentile_top_pct": q, "cell_type": ct,
                              "baseline_frac": base[ct], "top_frac": top_frac[ct],
                              "delta_pp": d_pp,
                              "n_cells_in_top": int((pooled["patch_grad_cam_scores"] >= thr).sum())})

    # Save diagnostic sidecar CSV
    diag_csv = os.path.join(OUT_DIR, "figure4_percentile_diagnostic.csv")
    pd.DataFrame(diag_rows).to_csv(diag_csv, index=False)

    for ct in CT_ORDER:
        ax.plot(percentiles, delta[ct], "o-", color=CELL_COLORS[ct],
                lw=1.0, ms=3, label=ct)
    ax.axhline(0, color="#A0AEC0", lw=0.5, ls="--")
    ax.set_xscale("log")
    ax.set_xticks(percentiles); ax.set_xticklabels([f"{q}%" for q in percentiles])
    ax.minorticks_off()
    ax.set_xlabel("Top-q% Grad-CAM percentile")
    ax.set_ylabel("Δ fraction vs baseline (pp)")
    ax.axvspan(4, 6, color="#FFF5B1", alpha=0.5, zorder=0)
    ax.legend(fontsize=4.8, loc="upper left")
    ax.set_title("Percentile sensitivity", fontsize=6)
    panel_label(ax, "c", x=-0.18, y=1.20)


def panel_d_violin(ax, pooled):
    """Per-cell Grad-CAM (z-score) split by metastasis, per cell type."""
    positions = []
    data_blocks = []
    colors_block = []
    xticks = []
    for i, ct in enumerate(CT_ORDER):
        for j, met in enumerate([0, 1]):
            sub = pooled[(pooled["cell_type"] == ct) &
                         (pooled["metastasis_binary"] == met)]
            arr = sub["patch_grad_cam_scores_normalized"].values
            # subsample to keep violin renderable
            if arr.size > 80000:
                rng = np.random.default_rng(42)
                arr = rng.choice(arr, 80000, replace=False)
            positions.append(i * 3 + j)
            data_blocks.append(arr)
            colors_block.append(MET_COLORS[met])
        xticks.append(i * 3 + 0.5)
    vp = ax.violinplot(data_blocks, positions=positions, widths=0.85,
                       showmeans=False, showmedians=True, showextrema=False)
    for body, c in zip(vp["bodies"], colors_block):
        body.set_facecolor(c); body.set_alpha(0.7); body.set_edgecolor("#1A202C")
        body.set_linewidth(0.4)
    vp["cmedians"].set_color("#1A202C"); vp["cmedians"].set_linewidth(0.7)

    # significance per cell type
    ymax = pooled["patch_grad_cam_scores_normalized"].quantile(0.997)
    for i, ct in enumerate(CT_ORDER):
        a0 = pooled[(pooled["cell_type"] == ct) & (pooled["metastasis_binary"] == 0)
                    ]["patch_grad_cam_scores_normalized"].values
        a1 = pooled[(pooled["cell_type"] == ct) & (pooled["metastasis_binary"] == 1)
                    ]["patch_grad_cam_scores_normalized"].values
        if len(a0) > 5000:
            a0 = np.random.default_rng(0).choice(a0, 5000, replace=False)
            a1 = np.random.default_rng(0).choice(a1, min(5000, a1.size), replace=False)
        try:
            p = sstats.mannwhitneyu(a0, a1, alternative="two-sided").pvalue
        except ValueError:
            p = np.nan
        x1, x2 = i * 3, i * 3 + 1
        y = ymax * 1.02
        ax.plot([x1, x1, x2, x2], [y, y * 1.03, y * 1.03, y], lw=0.5, c="k")
        ax.text((x1 + x2) / 2, y * 1.05, format_pvalue(p),
                ha="center", va="bottom", fontsize=4.5)
    ax.set_xticks(xticks); ax.set_xticklabels([CT_SHORT[c] for c in CT_ORDER])
    ax.set_ylabel("Grad-CAM (z-score)")
    ax.axhline(0, color="#A0AEC0", lw=0.4, ls="--")
    # legend
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=MET_COLORS[0], label="Non-metastasis"),
                       Patch(facecolor=MET_COLORS[1], label="Metastasis")],
              fontsize=4.8, loc="lower right")
    ax.set_ylim(pooled["patch_grad_cam_scores_normalized"].quantile(0.001),
                ymax * 1.18)
    panel_label(ax, "d", x=-0.18)


def panel_e_scatter(ax):
    df = pd.read_csv(PER_SLIDE_CSV)
    pivot = df.pivot(index="slide_id", columns="cell_type", values="mean_gradcam")
    met = df.drop_duplicates(subset="slide_id").set_index("slide_id")["metastasis"]
    pivot = pivot.join(met)
    for met_val in [0, 1]:
        sub = pivot[pivot["metastasis"] == met_val]
        ax.scatter(sub["Tumor"], sub["Stromal"], s=8,
                   color=MET_COLORS[met_val], alpha=0.65, linewidths=0,
                   label="Non-metastasis" if met_val == 0 else "Metastasis")
    lims = [min(pivot["Tumor"].min(), pivot["Stromal"].min()),
            max(pivot["Tumor"].max(), pivot["Stromal"].max())]
    ax.plot(lims, lims, "--", color="#A0AEC0", lw=0.5)
    ax.set_xlim(lims); ax.set_ylim(lims)
    rho = pivot[["Tumor", "Stromal"]].corr(method="spearman").iloc[0, 1]
    ax.text(0.03, 0.95, f"Spearman ρ = {rho:.3f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=5)
    ax.set_xlabel("Per-slide tumor cell mean Grad-CAM")
    ax.set_ylabel("Per-slide stromal cell mean Grad-CAM")
    ax.legend(loc="lower right", fontsize=4.5)
    panel_label(ax, "e", x=-0.18)


def panel_f_lfc(ax, pooled):
    """Per-slide log2 fold-change of cell-type fraction at top-5% vs all."""
    g = pooled["patch_grad_cam_scores"].values
    thr_global = np.percentile(g, 95)
    lfc_records = []
    for sample, sub in pooled.groupby("sample_name"):
        n_all = sub.groupby("cell_type").size().reindex(CT_ORDER).fillna(0)
        top = sub[sub["patch_grad_cam_scores"] >= thr_global]
        n_top = top.groupby("cell_type").size().reindex(CT_ORDER).fillna(0)
        if n_all.sum() == 0 or n_top.sum() == 0:
            continue
        frac_all = n_all / n_all.sum()
        frac_top = n_top / max(n_top.sum(), 1)
        met = sub["metastasis_binary"].iloc[0]
        for ct in CT_ORDER:
            f_all = frac_all[ct]
            f_top = frac_top[ct]
            if f_all > 0 and f_top > 0:
                lfc = np.log2((f_top + 1e-6) / (f_all + 1e-6))
                lfc_records.append({"sample": sample, "cell_type": ct,
                                    "lfc": lfc, "metastasis": int(met)})
    lfc_df = pd.DataFrame(lfc_records)
    # save sidecar
    lfc_df.to_csv(os.path.join(OUT_DIR, "figure4_lfc_top5pct.csv"), index=False)

    positions = np.arange(len(CT_ORDER))
    bp_data = [lfc_df[lfc_df["cell_type"] == ct]["lfc"].dropna().values for ct in CT_ORDER]
    bp = ax.boxplot(bp_data, positions=positions, widths=0.6,
                    showfliers=False, patch_artist=True,
                    medianprops=dict(color="#1A202C", lw=0.6))
    for patch, ct in zip(bp["boxes"], CT_ORDER):
        patch.set_facecolor(CELL_COLORS[ct]); patch.set_alpha(0.6)
        patch.set_edgecolor("#1A202C"); patch.set_linewidth(0.4)
    for whisker in bp["whiskers"]:
        whisker.set(color="#1A202C", linewidth=0.4)
    # overlay individual points
    rng = np.random.default_rng(0)
    for pos, arr in zip(positions, bp_data):
        if len(arr) == 0:
            continue
        jitter = rng.normal(0, 0.06, size=len(arr))
        ax.scatter(pos + jitter, arr, s=2, c="#2D3748", alpha=0.35,
                   linewidths=0, rasterized=True)
    ax.axhline(0, color="#A0AEC0", lw=0.4, ls="--")
    ax.set_xticks(positions); ax.set_xticklabels([CT_SHORT[c] for c in CT_ORDER])
    ax.set_ylabel("log2(top-5 % / all) per slide")
    panel_label(ax, "f", x=-0.18)


def panel_g_spatial_validation(fig, spec):
    """Patient-level stromal-to-tumour distance validation of high attention."""
    spatial = pd.read_parquet(STROMA_SPATIAL_PATH,
                              columns=["obs_name", "distance_um"])
    stroma = pd.read_parquet(STROMA_ATTR_PATH,
                             columns=["obs_name", "ESD_id", "group", "top5pct_patch"])
    cells = spatial.merge(stroma, on="obs_name", how="inner", validate="one_to_one")
    cells = cells.dropna(subset=["distance_um"])
    patient = (cells.groupby(["ESD_id", "group", "top5pct_patch"], observed=True)
                    .distance_um.median().unstack("top5pct_patch").dropna())
    patient["delta_um"] = patient[True] - patient[False]
    p_all = sstats.wilcoxon(patient[True], patient[False], alternative="two-sided").pvalue

    inner = spec.subgridspec(1, 2, width_ratios=[1.18, 0.82], wspace=0.34)
    ax_pair = fig.add_subplot(inner[0, 0])
    ax_delta = fig.add_subplot(inner[0, 1])
    group_labels = {0: "Non-metastasis", 1: "Metastasis"}

    for group, color in [(0, MET_COLORS[0]), (1, MET_COLORS[1])]:
        sub = patient[patient.index.get_level_values("group") == group]
        for _, row in sub.iterrows():
            ax_pair.plot([0, 1], [row[False], row[True]], color=color,
                         alpha=0.28, linewidth=0.55, zorder=1)
            ax_pair.scatter([0, 1], [row[False], row[True]], color=color,
                            s=7, alpha=0.60, linewidths=0, zorder=2)

    pair_box = ax_pair.boxplot([patient[False], patient[True]], positions=[0, 1],
                               widths=0.34, showfliers=False, patch_artist=True,
                               medianprops=dict(color="#1A202C", linewidth=0.8))
    for box, color in zip(pair_box["boxes"], ["#CBD5E0", CELL_COLORS["Stromal"]]):
        box.set_facecolor(color); box.set_alpha(0.72)
        box.set_edgecolor("#4A5568"); box.set_linewidth(0.5)
    for item in pair_box["whiskers"] + pair_box["caps"]:
        item.set(color="#4A5568", linewidth=0.45)

    y_max = float(max(patient[False].max(), patient[True].max()))
    bracket_y = y_max * 1.04
    ax_pair.plot([0, 0, 1, 1], [bracket_y, bracket_y * 1.02,
                                bracket_y * 1.02, bracket_y], color="#1A202C", lw=0.55)
    ax_pair.text(0.5, bracket_y * 1.035,
                 "p < 0.001" if p_all < 0.001 else f"p = {p_all:.3f}",
                 ha="center", va="bottom", fontsize=5)
    ax_pair.set_xticks([0, 1])
    ax_pair.set_xticklabels(["Remaining 95%", "Top-5% Grad-CAM"])
    ax_pair.set_ylabel("Median stromal-to-tumour distance (µm)")
    ax_pair.set_title("High-attention stroma occupies a distinct spatial band", fontsize=6)
    ax_pair.set_ylim(0, bracket_y * 1.16)
    ax_pair.legend(handles=[
        Line2D([0], [0], color=MET_COLORS[0], marker="o", lw=0.7,
               markersize=3, label="Non-metastasis"),
        Line2D([0], [0], color=MET_COLORS[1], marker="o", lw=0.7,
               markersize=3, label="Metastasis"),
    ], loc="upper left", fontsize=4.6)
    panel_label(ax_pair, "g", x=-0.14)

    delta_groups = [patient.loc[patient.index.get_level_values("group") == g, "delta_um"]
                    for g in (0, 1)]
    delta_box = ax_delta.boxplot(delta_groups, positions=[0, 1], widths=0.55,
                                 showfliers=False, patch_artist=True,
                                 medianprops=dict(color="#1A202C", linewidth=0.8))
    for box, group in zip(delta_box["boxes"], (0, 1)):
        box.set_facecolor(MET_COLORS[group]); box.set_alpha(0.68)
        box.set_edgecolor("#4A5568"); box.set_linewidth(0.5)
    for item in delta_box["whiskers"] + delta_box["caps"]:
        item.set(color="#4A5568", linewidth=0.45)
    rng = np.random.default_rng(42)
    for pos, values, group in zip([0, 1], delta_groups, (0, 1)):
        jitter = rng.normal(0, 0.055, size=len(values))
        ax_delta.scatter(pos + jitter, values, s=7, color=MET_COLORS[group],
                         alpha=0.55, linewidths=0, rasterized=True)
        ax_delta.text(pos, max(values) * 1.05, f"median +{np.median(values):.1f}",
                      ha="center", va="bottom", fontsize=4.6)
    ax_delta.axhline(0, color="#A0AEC0", linewidth=0.5, linestyle="--")
    ax_delta.set_xticks([0, 1])
    ax_delta.set_xticklabels([
        f"Non-met\n(n={len(delta_groups[0])})",
        f"Met\n(n={len(delta_groups[1])})",
    ])
    ax_delta.set_ylabel("Δ distance (Top-5% − remaining, µm)")
    ax_delta.set_title("Within-patient spatial shift", fontsize=6)


def main():
    setup_paper_style()
    pooled = load_pooled_cells()
    print(f"loaded pooled cells: {len(pooled):,}")

    # The earlier equal 3 × 3 grid left excessive whitespace: the fixed-aspect
    # segmentation image constrained row 1, while panel g left one grid cell
    # unused. This asymmetric layout allocates area according to panel content.
    fig = plt.figure(figsize=(FIG_FULL_WIDTH, FIG_FULL_HEIGHT * 1.08),
                     constrained_layout=False)
    if hasattr(fig, "set_layout_engine"):
        fig.set_layout_engine("none")
    gs = fig.add_gridspec(
        3, 4,
        width_ratios=[1.65, 1.65, 1.0, 1.0],
        height_ratios=[1.10, 0.86, 1.12],
        hspace=0.36, wspace=0.30,
    )
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2])
    ax_c = fig.add_subplot(gs[0, 3])
    middle = gs[1, :].subgridspec(1, 3, wspace=0.34)
    ax_d = fig.add_subplot(middle[0, 0])
    ax_e = fig.add_subplot(middle[0, 1])
    ax_f = fig.add_subplot(middle[0, 2])

    panel_a(ax_a)
    panel_b_composition(ax_b, pooled)
    panel_c_diagnostic(ax_c, pooled)
    panel_d_violin(ax_d, pooled)
    panel_e_scatter(ax_e)
    panel_f_lfc(ax_f, pooled)
    panel_g_spatial_validation(fig, gs[2, :])

    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.055, top=0.965)
    savefig_paper(fig, OUT, disable_layout=True)
    plt.close(fig)


if __name__ == "__main__":
    main()

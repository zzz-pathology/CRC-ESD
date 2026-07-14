"""Supp Figure S5 — Extended Grad-CAM patch gallery.

Eight high-confidence validation slides (4 metastasis, 4 non-metastasis) are
shown row-wise. Each row holds:
  - the WSI Grad-CAM overlay thumbnail (cols 0–1)
  - five cached top-Grad-CAM patches (cols 2–6). If artifact-filtered cache
    files from Figure 3 are available they are used first; otherwise the
    precomputed `topk_patches` images from heatmap generation are shown.
"""

import os
import glob
import hashlib
import subprocess
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from figure_utils import (
    setup_paper_style, panel_label, savefig_paper,
    FIG_FULL_WIDTH,
)

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
HEATMAP_DIR = os.path.join(BASE, "2_result", "5_Advanced_Heatmaps", "heatmaps")
PATCH_CACHE_DIR = os.path.join(BASE, "3_paper", "figure", "version3", "_patch_cache")
OUT = os.path.join(BASE, "3_paper", "figure", "version3",
                   "supp_figure_s5_patch_gallery")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
IMAGE_CACHE_DIR = os.path.join(os.path.dirname(OUT), "_image_cache")
os.makedirs(IMAGE_CACHE_DIR, exist_ok=True)

MET_SLIDES = [
    ("1004393-4-42025-06-13_22_24_56", 0.996),
    ("1034029-2-22025-06-14_04_13_35", 0.986),
    ("966327-3-32025-06-13_22_02_22", 0.978),
    ("858392-5-52025-06-13_20_12_48", 0.967),
]
NONMET_SLIDES = [
    ("771901-21-212025-06-13_18_34_11", 0.000294),
    ("1197164-8-82025-07-01_03_46_19", 0.000294),
    ("759078-11-112025-06-13_18_57_01", 0.000294),
    ("1246142-11-112025-07-01_04_46_40", 0.000294),
]
ROWS = [(s, p, "Met", "#C53030") for (s, p) in MET_SLIDES] + \
       [(s, p, "Non-met", "#2C5282") for (s, p) in NONMET_SLIDES]


def _display_image_path(path, max_dim=2200):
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


def show_image(ax, path, title=None, border_color=None, title_color=None):
    if path and os.path.exists(path):
        ax.imshow(mpimg.imread(_display_image_path(path)))
    else:
        ax.text(0.5, 0.5, "(missing)", ha="center", va="center")
    if title:
        ax.set_title(title, fontsize=5.2,
                     color=title_color if title_color else "black")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if border_color is not None:
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(border_color)
            sp.set_linewidth(0.6)


def gallery_patches(slide_id, k=5):
    cached = sorted(
        glob.glob(os.path.join(PATCH_CACHE_DIR, slide_id, "sel_*.png")),
        key=lambda p: int(os.path.basename(p).split("_", 2)[1]),
    )
    if len(cached) >= k:
        return cached[:k]

    d = os.path.join(HEATMAP_DIR, slide_id, "grad_cam", "topk_patches")
    files = sorted(glob.glob(os.path.join(d, "top_*.png")))

    def _score(path):
        try:
            return float(path.split("_score_")[-1].rsplit(".", 1)[0])
        except Exception:
            return -1.0

    files.sort(key=_score, reverse=True)
    out = cached[:]
    for path in files:
        if len(out) >= k:
            break
        out.append(path)
    return out[:k]


def fill_row(fig, gs, row, slide_id, prob, label, color, panel_letter=None):
    hp = os.path.join(HEATMAP_DIR, slide_id, "grad_cam", "heatmap.png")
    ax_h = fig.add_subplot(gs[row, 0:2])
    show_image(ax_h, hp,
               title=f"{label}  pred={prob:.3f}  {slide_id[:14]}…",
               title_color=color)
    if panel_letter is not None:
        panel_label(ax_h, panel_letter, x=-0.08, y=1.18)

    topk = gallery_patches(slide_id, k=5)
    for i in range(5):
        ax_p = fig.add_subplot(gs[row, 2 + i])
        if i < len(topk):
            show_image(ax_p, topk[i], border_color=color)
            ax_p.set_title(f"#{i + 1}", fontsize=5)
        else:
            ax_p.text(0.5, 0.5, "(filtered out)",
                      ha="center", va="center", fontsize=5)
            ax_p.axis("off")


def main():
    setup_paper_style()
    fig = plt.figure(figsize=(FIG_FULL_WIDTH, 8.4))
    gs = fig.add_gridspec(len(ROWS), 7,
                          width_ratios=[1.35, 1.35, 1, 1, 1, 1, 1],
                          hspace=0.36, wspace=0.18)
    for r, (slide_id, prob, label, color) in enumerate(ROWS):
        letter = "a" if r == 0 else ("b" if r == len(MET_SLIDES) else None)
        fill_row(fig, gs, r, slide_id, prob, label, color, panel_letter=letter)
    savefig_paper(fig, OUT)
    plt.close(fig)


if __name__ == "__main__":
    main()

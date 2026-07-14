"""Shared helper to extract quality-filtered top Grad-CAM patches.

Filters out near-black / near-white / low-saturation / edge / dye-artifact patches
that produce extreme Grad-CAM scores but no biological meaning. The original
`topk_patches/top_*.png` files saved during heatmap generation sometimes include
such artifacts; we re-rank from the full patch-score array and re-read patches
directly from the WSI so we can apply the filter.
"""

from __future__ import annotations

import os
import glob
import warnings
from functools import lru_cache
from typing import List, Tuple

import numpy as np
from PIL import Image

warnings.filterwarnings("ignore", category=UserWarning)

BASE = os.environ.get("ESCA_BASE", "/path/to/ESCA")
SCORES_DIR = os.path.join(BASE, "2_result", "5_Advanced_Heatmaps", "patch_scores")
WSI_DIR = os.path.join(BASE, "0_rawData", "HE")
CACHE_DIR = os.path.join(BASE, "3_paper", "figure", "version3", "_patch_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

PATCH_SIZE_L0 = 1024
PATCH_SIZE_OUT = 512


def _is_quality_patch(rgb: np.ndarray) -> Tuple[bool, dict]:
    """Returns (accept, stats). Reject artifact-like patches:
    - too dark / too bright on average
    - mostly black pixels (dye blob, scanner shadow)
    - mostly white pixels (background / edge crop)
    - low chroma (no H&E staining)
    - low texture (uniform color)
    """
    arr = rgb.astype(np.float32)
    mean = float(arr.mean())
    color_std = float(arr.std())
    max_c = arr.max(axis=-1)
    min_c = arr.min(axis=-1)
    sat = float((max_c - min_c).mean())          # crude saturation proxy
    black_frac = float((max_c < 40).mean())
    white_frac = float((min_c > 225).mean())
    stats = dict(mean=mean, std=color_std, sat=sat,
                 black=black_frac, white=white_frac)
    if mean < 90 or mean > 215:
        return False, stats
    if color_std < 18:
        return False, stats
    if sat < 28:
        return False, stats
    if black_frac > 0.015:
        return False, stats
    if white_frac > 0.35:
        return False, stats
    return True, stats


@lru_cache(maxsize=64)
def _open_slide(path):
    import openslide  # type: ignore
    return openslide.OpenSlide(path)


def _slide_path(slide_id: str) -> str | None:
    p = os.path.join(WSI_DIR, slide_id + ".tif")
    if os.path.exists(p):
        return p
    for ext in (".svs", ".ndpi", ".mrxs", ".tiff"):
        q = os.path.join(WSI_DIR, slide_id + ext)
        if os.path.exists(q):
            return q
    return None


def load_scores(slide_id: str):
    p = os.path.join(SCORES_DIR, slide_id + "_scores.npy")
    if not os.path.exists(p):
        return None
    obj = np.load(p, allow_pickle=True).item()
    return obj


def _read_patch(slide, x: int, y: int) -> np.ndarray | None:
    W, H = slide.dimensions
    # reject if patch box would cross WSI border (artifact-prone)
    if x < 0 or y < 0 or x + PATCH_SIZE_L0 > W or y + PATCH_SIZE_L0 > H:
        return None
    region = slide.read_region((x, y), 0, (PATCH_SIZE_L0, PATCH_SIZE_L0)).convert("RGB")
    if PATCH_SIZE_OUT != PATCH_SIZE_L0:
        region = region.resize((PATCH_SIZE_OUT, PATCH_SIZE_OUT), Image.Resampling.BILINEAR)
    return np.array(region)


def extract_filtered_topk(slide_id: str, k: int = 5,
                          pool_factor: int = 12,
                          score_key: str = "grad_cam_scores"
                          ) -> List[dict]:
    """Return up to k high-Grad-CAM patches that pass the artifact filter.

    The function inspects up to `k * pool_factor` highest-scoring patches from
    the saved patch-score array; patches failing the filter are skipped.
    Results are PNG-cached on disk to avoid re-reading the WSI.
    """
    cache_slide_dir = os.path.join(CACHE_DIR, slide_id)
    os.makedirs(cache_slide_dir, exist_ok=True)
    cached = sorted(
        glob.glob(os.path.join(cache_slide_dir, "sel_*_x*_y*.png")),
        key=lambda p: int(os.path.basename(p).split("_", 2)[1]),
    )
    if len(cached) >= k:
        selected = []
        for i, path in enumerate(cached[:k]):
            parts = os.path.basename(path).rsplit(".", 1)[0].split("_")
            x = int(parts[2][1:])
            y = int(parts[3][1:])
            selected.append(dict(
                path=path,
                score=np.nan,
                coord=(x, y),
                global_rank=i,
                stats={},
            ))
        return selected

    obj = load_scores(slide_id)
    if obj is None:
        return []
    scores = obj[score_key]
    coords = obj["coords"]
    order = np.argsort(-scores)
    pool = order[: max(k * pool_factor, 60)]

    slide_path = _slide_path(slide_id)
    if slide_path is None:
        return []
    slide = _open_slide(slide_path)

    selected: List[dict] = []
    for idx in pool:
        if len(selected) >= k:
            break
        x, y = int(coords[idx, 0]), int(coords[idx, 1])
        cache_png = os.path.join(cache_slide_dir, f"sel_{len(selected)}_x{x}_y{y}.png")
        rgb = _read_patch(slide, x, y)
        if rgb is None:
            continue
        ok, stats = _is_quality_patch(rgb)
        if not ok:
            continue
        Image.fromarray(rgb).save(cache_png)
        selected.append(dict(
            path=cache_png,
            score=float(scores[idx]),
            coord=(x, y),
            global_rank=int(np.where(order == idx)[0][0]),
            stats=stats,
        ))
    return selected

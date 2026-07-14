"""Shared, geometry-correct helpers for the revised OOF figures."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from _patient_level_utils import BASE


WSI_DIR = BASE / "0_rawData/HE"
PATCH_H5_DIR = BASE / "2_result/1_embedding/20x_256px_0px_overlap/patches"
SCORE_DIR = BASE / "2_result/5_Advanced_Heatmaps/patient_oof_v3/patch_scores"
CACHE_DIR = BASE / "3_paper/figure/version3/_oof_patch_cache"


def slide_path(slide_id: str) -> Path:
    """Locate a WSI using its pipeline identifier."""

    for suffix in (".tif", ".tiff", ".svs", ".ndpi", ".mrxs"):
        path = WSI_DIR / f"{slide_id}{suffix}"
        if path.exists():
            return path
    raise FileNotFoundError(slide_id)


@lru_cache(maxsize=16)
def open_slide(slide_id: str):
    """Open a slide lazily to avoid retaining all WSI handles."""

    import openslide  # type: ignore

    return openslide.OpenSlide(str(slide_path(slide_id)))


def patch_size_level0(slide_id: str) -> int:
    """Read the actual level-0 patch side length from TRIDENT HDF5."""

    for name in (f"{slide_id}_patches.h5", f"{slide_id}.h5"):
        path = PATCH_H5_DIR / name
        if path.exists():
            with h5py.File(path, "r") as handle:
                return int(handle["coords"].attrs["patch_size_level0"])
    raise FileNotFoundError(slide_id)


def load_oof_score(slide_id: str) -> dict[str, np.ndarray | float]:
    """Load one held-out WSI's feature-level gradient×input attribution."""

    path = SCORE_DIR / f"{slide_id}_scores.npz"
    with np.load(path) as stored:
        return {name: stored[name].copy() for name in stored.files}


def quality_patch(rgb: np.ndarray) -> bool:
    """Reject blank, edge, shadow, and low-texture tiles before display."""

    array = rgb.astype(np.float32)
    maximum = array.max(axis=-1)
    minimum = array.min(axis=-1)
    return bool(
        90 <= array.mean() <= 215
        and array.std() >= 18
        and (maximum - minimum).mean() >= 28
        and (maximum < 40).mean() <= 0.015
        and (minimum > 225).mean() <= 0.35
    )


def top_patches(slide_id: str, n: int = 4, pool: int = 120) -> list[dict]:
    """Extract true-512-pixel OOF positive-attribution tiles with caching."""

    stored = load_oof_score(slide_id)
    coords = np.asarray(stored["coords"], dtype=int)
    score = np.asarray(stored["gradient_x_input"], dtype=float)
    order = np.argsort(score)[::-1]
    patch_size = patch_size_level0(slide_id)
    slide = open_slide(slide_id)
    width, height = slide.dimensions
    cache = CACHE_DIR / slide_id
    cache.mkdir(parents=True, exist_ok=True)
    results = []
    for rank, index in enumerate(order[:pool], start=1):
        if len(results) >= n:
            break
        x, y = coords[index]
        if x < 0 or y < 0 or x + patch_size > width or y + patch_size > height:
            continue
        image = np.asarray(
            slide.read_region((int(x), int(y)), 0, (patch_size, patch_size)).convert("RGB")
        )
        if not quality_patch(image):
            continue
        out = cache / f"rank{rank:03d}_x{x}_y{y}.png"
        if not out.exists():
            Image.fromarray(image).save(out)
        results.append(
            {
                "path": out,
                "coord": (int(x), int(y)),
                "score": float(score[index]),
                "rank": rank,
            }
        )
    return results


def draw_oof_map(ax, slide_id: str, vlim: float = 2.5):
    """Plot H&E thumbnail overlaid with a common-scale patch attribution map."""

    stored = load_oof_score(slide_id)
    coords = np.asarray(stored["coords"], dtype=float)
    score_z = np.asarray(stored["gradient_x_input_z"], dtype=float)
    slide = open_slide(slide_id)
    thumbnail = slide.get_thumbnail((1200, 1200)).convert("RGB")
    width, height = slide.dimensions
    ax.imshow(thumbnail, extent=(0, width, height, 0))
    scale = thumbnail.width / width
    side = max(1.0, patch_size_level0(slide_id) * scale)
    artist = ax.scatter(
        coords[:, 0] + patch_size_level0(slide_id) / 2,
        coords[:, 1] + patch_size_level0(slide_id) / 2,
        c=score_z,
        cmap="RdBu_r",
        vmin=-vlim,
        vmax=vlim,
        marker="s",
        s=side**2,
        linewidths=0,
        alpha=0.52,
        rasterized=True,
    )
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return artist

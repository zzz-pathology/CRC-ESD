"""Patient-level occlusion fidelity test for OOF gradient×input scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy import stats

from _patient_level_utils import BASE, FEATURE_DIR, SEED, build_patient_cv
from generate_oof_attributions import MODEL_DIR, SCORE_DIR
from train_patient_oof import BinaryClassificationModel, set_deterministic


OUT_DIR = BASE / "2_result/patient_level_v3/stats"


@torch.no_grad()
def predict_subset(
    model: BinaryClassificationModel,
    features: torch.Tensor,
    keep: np.ndarray,
    device: torch.device,
) -> float:
    """Return the logit after deleting a prespecified patch subset."""

    bag = features[torch.from_numpy(keep)].unsqueeze(0).to(device, non_blocking=True)
    with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        return float(model({"features": bag}).float().item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fraction", type=float, default=0.05)
    parser.add_argument("--random-repeats", type=int, default=5)
    args = parser.parse_args()

    set_deterministic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    slides = build_patient_cv()
    slides["ESD_id"] = slides.ESD_id.astype(str)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for fold in range(5):
        model = BinaryClassificationModel().to(device)
        model.load_state_dict(
            torch.load(
                MODEL_DIR / f"best_model_fold{fold}.pth",
                map_location=device,
                weights_only=True,
            )
        )
        model.eval()
        subset = slides[slides.patient_fold == fold]
        for i, row in enumerate(subset.itertuples(index=False), start=1):
            with h5py.File(FEATURE_DIR / f"{row.slide_id}.h5", "r") as handle:
                features = torch.from_numpy(handle["features"][:]).float()
            with np.load(SCORE_DIR / f"{row.slide_id}_scores.npz") as stored:
                attribution = stored["gradient_x_input"].astype(float)
                original = float(stored["logit"])
            n = len(attribution)
            n_delete = max(1, int(np.ceil(n * args.fraction)))
            order = np.argsort(attribution)
            top_delete = order[-n_delete:]
            bottom_delete = order[:n_delete]
            all_idx = np.arange(n)
            keep_top = np.setdiff1d(all_idx, top_delete, assume_unique=True)
            keep_bottom = np.setdiff1d(all_idx, bottom_delete, assume_unique=True)
            top_removed = predict_subset(model, features, keep_top, device)
            bottom_removed = predict_subset(model, features, keep_bottom, device)
            rng = np.random.default_rng(SEED + fold * 100_000 + i)
            random_removed = []
            for _ in range(args.random_repeats):
                delete = rng.choice(n, n_delete, replace=False)
                keep = np.setdiff1d(all_idx, delete, assume_unique=True)
                random_removed.append(predict_subset(model, features, keep, device))
            rows.append(
                {
                    "slide_id": row.slide_id,
                    "ESD_id": str(row.ESD_id),
                    "group": int(row.group),
                    "fold": fold,
                    "n_patches": n,
                    "n_deleted": n_delete,
                    "original_logit": original,
                    "top_removed_logit": top_removed,
                    "bottom_removed_logit": bottom_removed,
                    "random_removed_logit_mean": float(np.mean(random_removed)),
                    "random_removed_logit_sd": float(np.std(random_removed, ddof=1)),
                }
            )
            if i == 1 or i % 10 == 0 or i == len(subset):
                print(f"fold={fold}: occlusion {i}/{len(subset)} slides", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    slide = pd.DataFrame(rows)
    for condition in ["top", "bottom", "random"]:
        source = (
            "random_removed_logit_mean"
            if condition == "random"
            else f"{condition}_removed_logit"
        )
        slide[f"drop_{condition}"] = slide.original_logit - slide[source]
    slide.to_csv(OUT_DIR / "oof_occlusion_slide.csv", index=False)

    patient = (
        slide.groupby(["ESD_id", "group", "fold"], observed=True)
        .agg(
            original_logit=("original_logit", "mean"),
            drop_top=("drop_top", "mean"),
            drop_bottom=("drop_bottom", "mean"),
            drop_random=("drop_random", "mean"),
            n_slides=("slide_id", "size"),
        )
        .reset_index()
    )
    patient["top_minus_random_drop"] = patient.drop_top - patient.drop_random
    patient.to_csv(OUT_DIR / "oof_occlusion_patient.csv", index=False)
    comparison = patient.top_minus_random_drop.to_numpy()
    statistic, pvalue = stats.wilcoxon(comparison, alternative="greater")
    summary = {
        "n_patients": int(patient.ESD_id.nunique()),
        "fraction_deleted": args.fraction,
        "random_repeats": args.random_repeats,
        "mean_top_logit_drop": float(patient.drop_top.mean()),
        "mean_random_logit_drop": float(patient.drop_random.mean()),
        "mean_bottom_logit_drop": float(patient.drop_bottom.mean()),
        "mean_top_minus_random_drop": float(comparison.mean()),
        "wilcoxon_greater_statistic": float(statistic),
        "wilcoxon_greater_p": float(pvalue),
    }
    with open(OUT_DIR / "oof_occlusion_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

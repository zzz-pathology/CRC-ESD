"""Generate leakage-free out-of-fold gradient×input patch attributions.

Each WSI is processed only by the model whose validation fold contains that
WSI's ESD id.  The stored attribution is the feature-wise mean of
``gradient(logit) * UNI_embedding``.  This is deliberately named
``gradient_x_input`` rather than classical convolutional Grad-CAM.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch


BASE = Path(os.environ.get("ESCA_BASE", "/path/to/ESCA"))
TRIDENT_DIR = BASE / "1_script/TRIDENT"
sys.path.insert(0, str(TRIDENT_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _patient_level_utils import FEATURE_DIR, build_patient_cv  # noqa: E402
from train_patient_oof import BinaryClassificationModel, set_deterministic  # noqa: E402


TRAIN_DIR = BASE / "2_result/3_ABMIL_train/patient_level_v3"
MODEL_DIR = TRAIN_DIR / "models"
OUT_DIR = BASE / "2_result/5_Advanced_Heatmaps/patient_oof_v3"
SCORE_DIR = OUT_DIR / "patch_scores"


def attribute_slide(
    model: BinaryClassificationModel,
    slide_id: str,
    device: torch.device,
) -> dict[str, np.ndarray | float]:
    """Return OOF prediction, attention, and gradient×input for one WSI."""

    with h5py.File(FEATURE_DIR / f"{slide_id}.h5", "r") as handle:
        coords = handle["coords"][:].astype(np.int32)
        features_np = handle["features"][:].astype(np.float32)

    features = torch.from_numpy(features_np).to(device)
    features.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    logit, attention = model(
        {"features": features.unsqueeze(0)}, return_raw_attention=True
    )
    logit.squeeze().backward()
    score = (features.grad * features).mean(dim=1)

    raw = score.detach().cpu().numpy().astype(np.float32)
    mean = float(raw.mean())
    std = float(raw.std())
    z = ((raw - mean) / (std + 1e-12)).astype(np.float32)
    att = attention.detach().cpu().numpy().squeeze().astype(np.float32)
    return {
        "coords": coords,
        "gradient_x_input": raw,
        "gradient_x_input_z": z,
        "attention": att,
        "logit": float(logit.detach().cpu().item()),
        "probability": float(torch.sigmoid(logit.detach()).cpu().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", type=int, default=list(range(5)))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    set_deterministic()
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    slides = build_patient_cv()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}; score_dir={SCORE_DIR}", flush=True)

    audit_rows = []
    for fold in args.folds:
        model_path = MODEL_DIR / f"best_model_fold{fold}.pth"
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        model = BinaryClassificationModel().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.eval()

        fold_slides = slides[slides.patient_fold == fold]
        for i, row in enumerate(fold_slides.itertuples(index=False), start=1):
            out_path = SCORE_DIR / f"{row.slide_id}_scores.npz"
            if out_path.exists() and not args.overwrite:
                with np.load(out_path) as stored:
                    logit = float(stored["logit"])
                    probability = float(stored["probability"])
                audit_rows.append(
                    {
                        "slide_id": row.slide_id,
                        "ESD_id": row.ESD_id,
                        "fold": fold,
                        "y_true": int(row.group),
                        "logit": logit,
                        "probability": probability,
                    }
                )
                continue

            result = attribute_slide(model, row.slide_id, device)
            np.savez_compressed(
                out_path,
                slide_id=np.asarray(row.slide_id),
                ESD_id=np.asarray(row.ESD_id),
                fold=np.asarray(fold, dtype=np.int8),
                y_true=np.asarray(row.group, dtype=np.int8),
                **result,
            )
            audit_rows.append(
                {
                    "slide_id": row.slide_id,
                    "ESD_id": row.ESD_id,
                    "fold": fold,
                    "y_true": int(row.group),
                    "logit": result["logit"],
                    "probability": result["probability"],
                }
            )
            if i == 1 or i % 10 == 0 or i == len(fold_slides):
                print(f"fold={fold}: attributed {i}/{len(fold_slides)} slides", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()

    audit = pd.DataFrame(audit_rows).sort_values(["fold", "ESD_id", "slide_id"])
    audit.to_csv(OUT_DIR / "oof_attribution_predictions.csv", index=False)

    expected_path = TRAIN_DIR / "predictions/oof_slide_predictions.csv"
    if expected_path.exists():
        expected = pd.read_csv(expected_path)[["slide_id", "logit"]].rename(
            columns={"logit": "training_logit"}
        )
        check = audit.merge(expected, on="slide_id", how="left")
        check["abs_logit_diff"] = (check.logit - check.training_logit).abs()
        max_diff = float(check.abs_logit_diff.max())
        check.to_csv(OUT_DIR / "oof_prediction_consistency.csv", index=False)
        # Training-time evaluation uses CUDA mixed precision whereas attribution
        # deliberately uses float32 gradients.  The expected numerical drift is
        # therefore small but non-zero; a 0.01-logit guard remains far tighter
        # than any biologically meaningful score difference.
        if max_diff > 1e-2:
            raise AssertionError(f"Attribution/prediction model mismatch: max diff={max_diff}")
    else:
        max_diff = np.nan

    summary = {
        "n_slides": int(audit.slide_id.nunique()),
        "n_patients": int(audit.ESD_id.nunique()),
        "max_prediction_logit_difference": max_diff,
        "method": "feature-level gradient×input",
    }
    with open(OUT_DIR / "attribution_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

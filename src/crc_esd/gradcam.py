"""Patch-level gradient×input attention scoring and optional WSI overlay."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .data import read_feature_h5
from .model import load_model


def minmax(values: np.ndarray) -> np.ndarray:
    """Scale a vector to [0, 1], safely handling a constant vector."""
    lo, hi = float(values.min()), float(values.max())
    return (values - lo) / (hi - lo) if hi > lo else np.full_like(values, 0.5, dtype=float)


def gradcam_scores(model: torch.nn.Module, features: np.ndarray, device: str) -> tuple[float, np.ndarray, np.ndarray]:
    """Return risk probability, gradient×input scores and raw ABMIL attention."""
    tensor = torch.from_numpy(features).float().to(device)
    tensor.requires_grad_(True)
    logits, attention = model({"features": tensor.unsqueeze(0)}, return_raw_attention=True)
    model.zero_grad(set_to_none=True)
    logits.sum().backward()
    scores = (tensor.grad * tensor).mean(dim=1).detach().cpu().numpy()
    probability = torch.sigmoid(logits).item()
    return probability, minmax(scores), attention.detach().cpu().numpy().reshape(-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CRC-ESD patch-level Grad-CAM scores.")
    parser.add_argument("--features", required=True, help="HDF5 file with features and coords datasets")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True, help="Output .npz path")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    features, coords, _ = read_feature_h5(args.features)
    probability, scores, attention = gradcam_scores(load_model(args.checkpoint, device), features, device)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, coords=coords, grad_cam_scores=scores, attention_scores=attention, risk_probability=probability)
    print(f"risk_probability={probability:.6f}; wrote {args.output}")


if __name__ == "__main__":
    main()


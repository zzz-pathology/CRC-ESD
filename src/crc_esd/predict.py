"""Command-line inference for a single slide feature HDF5 file."""

from __future__ import annotations

import argparse
import json

import torch

from .data import read_feature_h5
from .model import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict post-ESD metastasis risk from UNI-2h features.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    features, _, _ = read_feature_h5(args.features)
    model = load_model(args.checkpoint, device)
    with torch.inference_mode():
        logits = model(torch.from_numpy(features).float().to(device).unsqueeze(0))
    print(json.dumps({"risk_probability": float(torch.sigmoid(logits).item())}, indent=2))


if __name__ == "__main__":
    main()

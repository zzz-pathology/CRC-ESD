"""Model definition shared by training, inference and attention analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


INPUT_DIM = 1536


class GatedABMILClassifier(nn.Module):
    """Gated ABMIL classifier used for the CRC-ESD study.

    The architecture deliberately mirrors the trained checkpoints: UNI-2h
    1,536-dimensional patch embeddings, a gated ABMIL slide encoder, and a
    256-unit classification head.  TRIDENT must be installed separately
    because it supplies the MIL encoder implementation.
    """

    def __init__(self, input_dim: int = INPUT_DIM, hidden_dim: int = 256) -> None:
        super().__init__()
        try:
            from trident.slide_encoder_models import ABMILSlideEncoder
        except ImportError as exc:  # pragma: no cover - environment-specific
            raise ImportError(
                "TRIDENT is required. Install the compatible local TRIDENT package "
                "before loading CRC-ESD checkpoints."
            ) from exc
        self.feature_encoder = ABMILSlideEncoder(
            pretrained=False,
            freeze=False,
            input_feature_dim=input_dim,
            n_heads=1,
            head_dim=512,
            dropout=0.25,
            gated=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_encoder.embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, features: torch.Tensor | dict[str, torch.Tensor], return_raw_attention: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch = features if isinstance(features, dict) else {"features": features}
        if return_raw_attention:
            embedding, attention = self.feature_encoder(batch, return_raw_attention=True)
            return self.classifier(embedding).squeeze(1), attention
        embedding = self.feature_encoder(batch)
        return self.classifier(embedding).squeeze(1)


def load_model(
    checkpoint: str | Path,
    device: str | torch.device | None = None,
    strict: bool = True,
) -> GatedABMILClassifier:
    """Load a released checkpoint and return it in evaluation mode."""
    target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = GatedABMILClassifier().to(target)
    state: dict[str, Any] = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=strict)
    model.eval()
    return model


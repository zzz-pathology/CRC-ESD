"""HDF5 patch-feature I/O utilities."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def read_feature_h5(path: str | Path) -> tuple[np.ndarray, np.ndarray | None, dict[str, object]]:
    """Read patch embeddings, optional level-0 coordinates and coordinate metadata."""
    with h5py.File(path, "r") as handle:
        features = handle["features"][:]
        coords = handle["coords"][:] if "coords" in handle else None
        attrs = dict(handle["coords"].attrs) if "coords" in handle else {}
    return features, coords, attrs


class SlideFeatureDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Slide-level HDF5 features with training-time patch sampling."""

    def __init__(
        self,
        feature_dir: str | Path,
        slide_ids: list[str],
        labels: list[int] | np.ndarray,
        training: bool,
        num_features: int = 512,
    ) -> None:
        self.feature_dir = Path(feature_dir)
        self.slide_ids = [str(slide) for slide in slide_ids]
        self.labels = np.asarray(labels, dtype=np.float32)
        self.training = training
        self.num_features = num_features

    def __len__(self) -> int:
        return len(self.slide_ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        features, _, _ = read_feature_h5(self.feature_dir / f"{self.slide_ids[index]}.h5")
        tensor = torch.from_numpy(features).float()
        if self.training:
            if len(tensor) >= self.num_features:
                tensor = tensor[torch.randperm(len(tensor))[: self.num_features]]
            else:
                tensor = tensor[torch.randint(len(tensor), (self.num_features,))]
        return tensor, torch.tensor(self.labels[index], dtype=torch.float32)


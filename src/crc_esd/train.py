"""Patient-level stratified five-fold training for the released gated ABMIL model."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .data import SlideFeatureDataset
from .model import GatedABMILClassifier


def seed_everything(seed: int = 42) -> None:
    """Set reproducible random seeds for NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate(model: nn.Module, loader: DataLoader, device: str) -> float:
    """Return ROC-AUC from raw logits for a held-out fold."""
    labels, logits = [], []
    model.eval()
    with torch.inference_mode():
        for features, target in loader:
            logits.extend(model(features.to(device)).cpu().numpy())
            labels.extend(target.numpy())
    return float(roc_auc_score(labels, logits))


def train_fold(
    train_loader: DataLoader,
    valid_loader: DataLoader,
    device: str,
    epochs: int,
    patience: int,
) -> tuple[dict[str, torch.Tensor], float]:
    """Train one fold and retain the state dict with the best validation AUC."""
    model = GatedABMILClassifier().to(device)
    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    best_auc, best_state, stale = -np.inf, None, 0
    for _ in range(epochs):
        model.train()
        for features, target in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(features.to(device)), target.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        auc = evaluate(model, valid_loader, device)
        if auc > best_auc:
            best_auc, stale = auc, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    assert best_state is not None
    return best_state, float(best_auc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CRC-ESD gated ABMIL with predefined patient-level folds.")
    parser.add_argument("--metadata", required=True, help="CSV containing slide_id, group and fold_0...fold_4 columns")
    parser.add_argument("--feature-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    metadata = pd.read_csv(args.metadata, index_col=0)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for fold in range(5):
        split = metadata[f"fold_{fold}"]
        train = metadata.loc[split == "train"]
        valid = metadata.loc[split == "test"]
        train_loader = DataLoader(SlideFeatureDataset(args.feature_dir, train.slide_id.tolist(), train.group.to_numpy(), True), batch_size=8, shuffle=True, num_workers=4, pin_memory=device == "cuda")
        valid_loader = DataLoader(SlideFeatureDataset(args.feature_dir, valid.slide_id.tolist(), valid.group.to_numpy(), False), batch_size=1, num_workers=2, pin_memory=device == "cuda")
        state, auc = train_fold(train_loader, valid_loader, device, args.epochs, args.patience)
        path = out / f"best_model_fold{fold}.pth"
        torch.save(state, path)
        summary.append({"fold": fold, "auc": auc, "checkpoint": str(path)})
        print(f"fold={fold}: AUC={auc:.3f}")
    pd.DataFrame(summary).to_csv(out / "training_summary.csv", index=False)


if __name__ == "__main__":
    main()


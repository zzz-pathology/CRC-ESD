"""Leakage-free, patient-balanced gated ABMIL for the v3 revision.

The WSI remains the patch bag consumed by gated ABMIL, but every split and
model-selection decision is made at ESD-patient level.  Slide losses are
weighted by the inverse number of slides from that patient.  Patient
predictions are the mean WSI logit.  An inner patient split selects the epoch;
the untouched outer fold is used once for out-of-fold evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset


SCRIPT_DIR = Path(__file__).resolve().parent
BASE = Path(os.environ.get("ESCA_BASE", "/path/to/ESCA"))
TRIDENT_DIR = BASE / "1_script/TRIDENT"
sys.path.insert(0, str(TRIDENT_DIR))

from trident.slide_encoder_models import ABMILSlideEncoder  # noqa: E402

from _patient_level_utils import FEATURE_DIR, SEED, build_patient_cv, patient_table  # noqa: E402


OUT_DIR = BASE / "2_result/3_ABMIL_train/patient_level_v3"
MODEL_DIR = OUT_DIR / "models"
PRED_DIR = OUT_DIR / "predictions"


def set_deterministic(seed: int = SEED) -> None:
    """Set deterministic random seeds."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class BinaryClassificationModel(nn.Module):
    """Primary gated ABMIL WSI classifier."""

    def __init__(self, hidden_dim: int = 256) -> None:
        super().__init__()
        self.feature_encoder = ABMILSlideEncoder(
            pretrained=False,
            freeze=False,
            input_feature_dim=1536,
            n_heads=1,
            head_dim=512,
            dropout=0.25,
            gated=True,
        )
        embed_dim = self.feature_encoder.embedding_dim
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, return_raw_attention: bool = False):
        if return_raw_attention:
            features, attention = self.feature_encoder(x, return_raw_attention=True)
        else:
            features = self.feature_encoder(x)
        logits = self.classifier(features).squeeze(1)
        if return_raw_attention:
            return logits, attention
        return logits


class SlideDataset(Dataset):
    """Load full WSI feature bags or random training subsets."""

    def __init__(
        self,
        frame: pd.DataFrame,
        split: str,
        n_train_patches: int = 512,
    ) -> None:
        self.frame = frame.reset_index(drop=True).copy()
        self.split = split
        self.n_train_patches = n_train_patches

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        with h5py.File(FEATURE_DIR / f"{row.slide_id}.h5", "r") as handle:
            dataset = handle["features"]
            n_available = len(dataset)
            if self.split == "train" and n_available > self.n_train_patches:
                indices = np.sort(
                    np.random.choice(n_available, self.n_train_patches, replace=False)
                )
                features = torch.from_numpy(dataset[indices]).float()
            else:
                features = torch.from_numpy(dataset[:]).float()
        if self.split == "train" and len(features) < self.n_train_patches:
            choice = torch.randint(len(features), (self.n_train_patches,))
            features = features[choice]
        return (
            features,
            torch.tensor(float(row.group), dtype=torch.float32),
            str(row.slide_id),
            str(row.ESD_id),
            torch.tensor(float(1.0 / row.n_slides), dtype=torch.float32),
        )


def collate_train(batch):
    features, labels, slides, patients, weights = zip(*batch)
    return (
        torch.stack(features),
        torch.stack(labels),
        list(slides),
        list(patients),
        torch.stack(weights),
    )


def collate_eval(batch):
    # 验证时 batch_size=1，以保留每张 WSI 的全部 patch。
    features, labels, slides, patients, weights = zip(*batch)
    return features[0].unsqueeze(0), labels[0].unsqueeze(0), slides[0], patients[0]


def make_loader(
    frame: pd.DataFrame,
    split: str,
    n_train_patches: int,
    batch_size: int,
    workers: int,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        SlideDataset(frame, split, n_train_patches=n_train_patches),
        batch_size=batch_size if split == "train" else 1,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_train if split == "train" else collate_eval,
        persistent_workers=workers > 0,
    )


@torch.no_grad()
def predict_slides(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> pd.DataFrame:
    """Return WSI logits from full feature bags."""

    model.eval()
    rows = []
    for features, labels, slide_id, patient_id in loader:
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logit = float(model({"features": features.to(device)}).float().item())
        rows.append(
            {
                "slide_id": slide_id,
                "ESD_id": str(patient_id),
                "y_true": int(labels.item()),
                "logit": logit,
                "probability": float(torch.sigmoid(torch.tensor(logit)).item()),
            }
        )
    return pd.DataFrame(rows)


def aggregate_patients(slide_predictions: pd.DataFrame) -> pd.DataFrame:
    """Average WSI logits to the prespecified ESD inferential unit."""

    patient = (
        slide_predictions.groupby("ESD_id", observed=True)
        .agg(
            y_true=("y_true", "first"),
            logit=("logit", "mean"),
            n_slides=("slide_id", "size"),
        )
        .reset_index()
    )
    patient["probability"] = torch.sigmoid(
        torch.tensor(patient.logit.to_numpy(), dtype=torch.float32)
    ).numpy()
    return patient


def patient_metrics(slide_predictions: pd.DataFrame) -> tuple[float, float]:
    patient = aggregate_patients(slide_predictions)
    auc = float(roc_auc_score(patient.y_true, patient.logit))
    loss = float(
        nn.functional.binary_cross_entropy_with_logits(
            torch.tensor(patient.logit.to_numpy(), dtype=torch.float32),
            torch.tensor(patient.y_true.to_numpy(), dtype=torch.float32),
        ).item()
    )
    return auc, loss


def train_epochs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    scheduler_horizon: int,
) -> list[float]:
    """Fit a fixed number of epochs with patient-balanced slide loss."""

    criterion = nn.BCEWithLogitsLoss(reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, scheduler_horizon)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    epoch_losses = []
    for _ in range(epochs):
        model.train()
        losses = []
        for features, labels, _, _, weights in loader:
            optimizer.zero_grad(set_to_none=True)
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            weights = weights.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model({"features": features})
                per_slide = criterion(logits, labels)
                loss = (per_slide * weights).sum() / weights.sum().clamp_min(1e-8)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.item()))
        scheduler.step()
        epoch_losses.append(float(np.mean(losses)))
    return epoch_losses


def train_fold(
    fold: int,
    slides: pd.DataFrame,
    epochs: int,
    patience: int,
    batch_size: int,
    workers: int,
    n_train_patches: int,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Select epochs internally, refit, and evaluate an untouched outer fold."""

    patients = patient_table(slides)
    patients["ESD_id"] = patients.ESD_id.astype(str)
    outer_train = patients[patients.patient_fold != fold].reset_index(drop=True)
    outer_test = patients[patients.patient_fold == fold].reset_index(drop=True)
    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=0.20, random_state=SEED + fold
    )
    inner_train_idx, inner_val_idx = next(
        splitter.split(outer_train, outer_train.group)
    )
    inner_train_ids = set(outer_train.iloc[inner_train_idx].ESD_id)
    inner_val_ids = set(outer_train.iloc[inner_val_idx].ESD_id)
    inner_train_slides = slides[slides.ESD_id.isin(inner_train_ids)]
    inner_val_slides = slides[slides.ESD_id.isin(inner_val_ids)]

    train_loader = make_loader(
        inner_train_slides,
        "train",
        n_train_patches,
        batch_size,
        workers,
        True,
        device,
    )
    val_loader = make_loader(
        inner_val_slides,
        "test",
        n_train_patches,
        1,
        max(0, min(2, workers)),
        False,
        device,
    )

    set_deterministic(SEED + fold)
    selection_model = BinaryClassificationModel().to(device)
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    optimizer = torch.optim.AdamW(
        selection_model.parameters(), lr=1e-4, weight_decay=1e-2
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_loss = np.inf
    best_epoch = 1
    stale = 0
    history = []

    for epoch in range(1, epochs + 1):
        selection_model.train()
        losses = []
        for features, labels, _, _, weights in train_loader:
            optimizer.zero_grad(set_to_none=True)
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            weights = weights.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = selection_model({"features": features})
                per_slide = criterion(logits, labels)
                loss = (per_slide * weights).sum() / weights.sum().clamp_min(1e-8)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(selection_model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.item()))
        scheduler.step()

        val_slide = predict_slides(selection_model, val_loader, device)
        val_auc, val_loss = patient_metrics(val_slide)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "inner_val_loss": val_loss,
                "inner_val_auc": val_auc,
            }
        )
        print(
            f"fold={fold} select epoch={epoch:02d} train={np.mean(losses):.5f} "
            f"inner_loss={val_loss:.5f} inner_auc={val_auc:.4f}",
            flush=True,
        )
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break

    del selection_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    outer_train_ids = set(outer_train.ESD_id)
    refit_slides = slides[slides.ESD_id.isin(outer_train_ids)]
    refit_loader = make_loader(
        refit_slides,
        "train",
        n_train_patches,
        batch_size,
        workers,
        True,
        device,
    )
    set_deterministic(SEED + 100 + fold)
    model = BinaryClassificationModel().to(device)
    refit_losses = train_epochs(
        model,
        refit_loader,
        device=device,
        epochs=best_epoch,
        scheduler_horizon=epochs,
    )
    torch.save(model.state_dict(), MODEL_DIR / f"best_model_fold{fold}.pth")

    test_slides = slides[slides.ESD_id.isin(set(outer_test.ESD_id))]
    test_loader = make_loader(
        test_slides,
        "test",
        n_train_patches,
        1,
        max(0, min(2, workers)),
        False,
        device,
    )
    slide_predictions = predict_slides(model, test_loader, device)
    slide_predictions["fold"] = fold
    patient_predictions = aggregate_patients(slide_predictions)
    patient_predictions["fold"] = fold
    slide_predictions.to_csv(
        PRED_DIR / f"oof_slide_predictions_fold{fold}.csv", index=False
    )
    patient_predictions.to_csv(
        PRED_DIR / f"oof_patient_predictions_fold{fold}.csv", index=False
    )
    pd.DataFrame(history).to_csv(
        PRED_DIR / f"selection_history_fold{fold}.csv", index=False
    )
    summary = {
        "fold": fold,
        "selected_epoch": int(best_epoch),
        "inner_best_loss": float(best_loss),
        "inner_auc_at_selected_epoch": float(history[best_epoch - 1]["inner_val_auc"]),
        "outer_auc": float(
            roc_auc_score(patient_predictions.y_true, patient_predictions.logit)
        ),
        "final_train_loss": float(refit_losses[-1]),
    }
    print(f"fold={fold} outer_auc={summary['outer_auc']:.4f}", flush=True)
    return slide_predictions, patient_predictions, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-train-patches", type=int, default=512)
    parser.add_argument("--folds", type=int, nargs="*", default=list(range(5)))
    parser.add_argument("--force-splits", action="store_true")
    args = parser.parse_args()

    set_deterministic()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    slides = build_patient_cv(force=args.force_splits)
    slides["ESD_id"] = slides.ESD_id.astype(str)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"device={device}; slides={len(slides)}; patients={slides.ESD_id.nunique()}; "
        f"positive_patients={slides.loc[slides.group == 1, 'ESD_id'].nunique()}",
        flush=True,
    )

    slide_parts = []
    patient_parts = []
    summaries = []
    for fold in args.folds:
        slide_pred, patient_pred, summary = train_fold(
            fold=fold,
            slides=slides,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            workers=args.workers,
            n_train_patches=args.n_train_patches,
            device=device,
        )
        slide_parts.append(slide_pred)
        patient_parts.append(patient_pred)
        summaries.append(summary)

    slide_combined = pd.concat(slide_parts, ignore_index=True)
    patient_combined = pd.concat(patient_parts, ignore_index=True)
    slide_path = PRED_DIR / "oof_slide_predictions.csv"
    patient_path = PRED_DIR / "oof_patient_predictions.csv"
    if slide_path.exists() and len(args.folds) < 5:
        existing = pd.read_csv(slide_path, dtype={"ESD_id": str})
        slide_combined = pd.concat(
            [existing[~existing.fold.isin(args.folds)], slide_combined], ignore_index=True
        )
    if patient_path.exists() and len(args.folds) < 5:
        existing = pd.read_csv(patient_path, dtype={"ESD_id": str})
        patient_combined = pd.concat(
            [existing[~existing.fold.isin(args.folds)], patient_combined], ignore_index=True
        )
    slide_combined.sort_values(["fold", "ESD_id", "slide_id"]).to_csv(
        slide_path, index=False
    )
    patient_combined.sort_values(["fold", "ESD_id"]).to_csv(patient_path, index=False)

    metrics = {
        "n_slides": int(slide_combined.slide_id.nunique()),
        "n_patients": int(patient_combined.ESD_id.nunique()),
        "n_positive_patients": int((patient_combined.y_true == 1).sum()),
        "oof_patient_auc": float(
            roc_auc_score(patient_combined.y_true, patient_combined.logit)
        ),
        "prediction_unit": "mean WSI logit per ESD specimen",
        "training_weight": "inverse WSI count per ESD specimen",
        "outer_fold_used_for_epoch_selection": False,
        "fold_summaries": summaries,
    }
    with open(PRED_DIR / "oof_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()

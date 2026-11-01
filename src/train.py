"""Milestone 6 training/evaluation harness shared by scripts/train_baseline.py
and scripts/train_multimodal.py.

Model-agnostic: takes a constructed nn.Module plus DataLoaders built from
src.dataset.MultimodalSignDataset and drives the fit/evaluate loop. Feature
selection (full 184-dim vs. the 164-dim hand+pose slice) is the caller's
responsibility via the `feature_transform` hook, so this module has no
knowledge of which columns belong to which modality.
"""

from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from torch import nn
from torch.utils.data import DataLoader

FeatureTransform = Callable[[torch.Tensor], torch.Tensor]


class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al., 2017): down-weights well-classified
    examples (1-p_t)^gamma so training focuses on hard/rare classes - useful
    here because WLASL300's per-class sample counts are uneven (5-7 videos/
    class on average, some classes far fewer) and plain cross-entropy lets
    frequent-enough classes dominate the gradient."""

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits, targets, weight=self.weight, label_smoothing=self.label_smoothing, reduction="none"
        )
        p_t = torch.exp(-ce)
        focal = ((1 - p_t) ** self.gamma) * ce
        return focal.mean()


def compute_class_weights(labels: list[int] | np.ndarray, num_classes: int) -> torch.Tensor:
    """Inverse-frequency class weights (n_samples / (n_classes * count[c])),
    for use with nn.CrossEntropyLoss(weight=...) or FocalLoss(weight=...)."""
    counts = np.bincount(np.asarray(labels), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)  # classes with 0 train samples never get sampled; avoid div-by-zero
    weights = len(labels) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def set_seed(seed: int = 42) -> None:
    """Seeds every RNG and pins the GPU numerics: deterministic cuDNN kernels
    and no TF32 (cuDNN enables TF32 convolutions by default on Ampere/Ada
    GPUs such as the L4), so GPU runs compute in true fp32 like CPU runs and
    CPU inference. None of these flags changes anything on CPU."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def hardware_info(device: torch.device) -> dict:
    """What a run's training_time_seconds was measured on."""
    import os
    import platform

    info = {
        "device": str(device),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
    }
    if device.type == "cuda":
        info |= {
            "gpu": torch.cuda.get_device_name(device),
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        }
    return info


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EarlyStopping:
    """Tracks a monitored value (lower is better) and signals when to stop."""

    def __init__(self, patience: int = 10, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_value: float | None = None
        self.counter = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        """Returns True if `value` is a new best (an improvement)."""
        if self.best_value is None or value < self.best_value - self.min_delta:
            self.best_value = value
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


@dataclass
class EpochMetrics:
    loss: float
    accuracy: float
    top5_accuracy: float = field(default=float("nan"))
    macro_f1: float = field(default=float("nan"))
    macro_precision: float = field(default=float("nan"))
    macro_recall: float = field(default=float("nan"))
    confusion: np.ndarray | None = None
    y_true: np.ndarray | None = None
    y_pred: np.ndarray | None = None
    y_probs: np.ndarray | None = None  # (n_samples, num_classes) softmax, in loader order

    def to_json(self) -> dict:
        return {
            "loss": self.loss,
            "accuracy": self.accuracy,
            "top5_accuracy": self.top5_accuracy,
            "macro_f1": self.macro_f1,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
        }


def _prepare_batch(
    batch: dict, device: torch.device, feature_transform: FeatureTransform | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    features = batch["features"].to(device)
    if feature_transform is not None:
        features = feature_transform(features)
    mask = batch["mask"].to(device)
    labels = batch["label"].to(device)
    return features, mask, labels


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    feature_transform: FeatureTransform | None = None,
) -> EpochMetrics:
    model.train()
    total_loss = 0.0
    n_samples = 0
    n_correct = 0
    for batch in loader:
        features, mask, labels = _prepare_batch(batch, device, feature_transform)
        optimizer.zero_grad()
        logits = model(features, mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        n_samples += batch_size
        n_correct += (logits.argmax(dim=1) == labels).sum().item()

    return EpochMetrics(loss=total_loss / n_samples, accuracy=n_correct / n_samples)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    feature_transform: FeatureTransform | None = None,
) -> EpochMetrics:
    model.eval()
    total_loss = 0.0
    n_samples = 0
    all_probs, all_preds, all_labels = [], [], []

    for batch in loader:
        features, mask, labels = _prepare_batch(batch, device, feature_transform)
        logits = model(features, mask)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        n_samples += batch_size

        all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    return metrics_from_probs(
        np.concatenate(all_labels), np.concatenate(all_probs), total_loss / n_samples, num_classes, np.concatenate(all_preds)
    )


def metrics_from_probs(
    y_true: np.ndarray, y_probs: np.ndarray, loss: float, num_classes: int, y_pred: np.ndarray | None = None
) -> EpochMetrics:
    """The metric set every run reports, from true labels and (n, C) class
    probabilities; the prediction defaults to the probability argmax."""
    if y_pred is None:
        y_pred = y_probs.argmax(axis=1)
    labels_range = list(range(num_classes))

    return EpochMetrics(
        loss=loss,
        accuracy=accuracy_score(y_true, y_pred),
        top5_accuracy=top_k_accuracy_score(y_true, y_probs, k=5, labels=labels_range),
        macro_f1=f1_score(y_true, y_pred, labels=labels_range, average="macro", zero_division=0),
        macro_precision=precision_score(y_true, y_pred, labels=labels_range, average="macro", zero_division=0),
        macro_recall=recall_score(y_true, y_pred, labels=labels_range, average="macro", zero_division=0),
        confusion=confusion_matrix(y_true, y_pred, labels=labels_range),
        y_true=y_true,
        y_pred=y_pred,
        y_probs=y_probs,
    )


def save_predictions(metrics: EpochMetrics, video_ids: list[str], id_to_label: dict[str, str], path: Path) -> None:
    """Per-sample predictions (one row per clip, loader order) so runs can be
    compared pairwise on the same held-out clips (McNemar, bootstrap)."""
    import pandas as pd

    if len(video_ids) != len(metrics.y_true):
        raise ValueError(f"{len(video_ids)} video ids for {len(metrics.y_true)} predictions")
    df = pd.DataFrame(
        {
            "video_id": video_ids,
            "y_true": metrics.y_true,
            "y_pred": metrics.y_pred,
            "true_label": [id_to_label[str(i)] for i in metrics.y_true],
            "pred_label": [id_to_label[str(i)] for i in metrics.y_pred],
            "correct": metrics.y_true == metrics.y_pred,
        }
    )
    for c in range(metrics.y_probs.shape[1]):
        df[f"p_{id_to_label[str(c)]}"] = metrics.y_probs[:, c]
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    num_classes: int,
    checkpoint_path: Path,
    num_epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    feature_transform: FeatureTransform | None = None,
    criterion: nn.Module | None = None,
    train_augment: FeatureTransform | None = None,
) -> dict:
    """Trains `model` with early stopping on validation loss, saving the best
    checkpoint to `checkpoint_path`. Restores the best weights into `model`
    before returning. Returns the per-epoch history plus the best epoch and
    wall-clock training_time_seconds. `criterion` defaults to plain
    CrossEntropyLoss; pass a class-weighted CrossEntropyLoss or FocalLoss to
    address class imbalance. `train_augment` (e.g.
    src.preprocessing.landmark_augmentation.SequenceAugmentor), if given, is
    applied to training batches only, after `feature_transform` and strictly
    before the val/test paths - augmentation must never touch evaluation
    data, or val loss (used for early stopping) stops being a fair
    generalization signal."""
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    def train_feature_transform(features: torch.Tensor) -> torch.Tensor:
        if feature_transform is not None:
            features = feature_transform(features)
        if train_augment is not None:
            features = train_augment(features)
        return features

    early_stopping = EarlyStopping(patience=patience)
    start_time = time.time()

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_top5_accuracy": [],
        "val_macro_f1": [],
    }
    best_state = None
    best_epoch = -1

    for epoch in range(1, num_epochs + 1):
        train_metrics = train_epoch(model, train_loader, optimizer, criterion, device, train_feature_transform)
        val_metrics = evaluate(model, val_loader, criterion, device, num_classes, feature_transform)

        history["train_loss"].append(train_metrics.loss)
        history["train_accuracy"].append(train_metrics.accuracy)
        history["val_loss"].append(val_metrics.loss)
        history["val_accuracy"].append(val_metrics.accuracy)
        history["val_top5_accuracy"].append(val_metrics.top5_accuracy)
        history["val_macro_f1"].append(val_metrics.macro_f1)

        improved = early_stopping.step(val_metrics.loss)
        if improved:
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": best_state,
                    "epoch": epoch,
                    "val_loss": val_metrics.loss,
                    "val_accuracy": val_metrics.accuracy,
                    "val_macro_f1": val_metrics.macro_f1,
                },
                checkpoint_path,
            )

        print(
            f"Epoch {epoch:3d}/{num_epochs} | "
            f"train_loss={train_metrics.loss:.4f} train_acc={train_metrics.accuracy:.4f} | "
            f"val_loss={val_metrics.loss:.4f} val_acc={val_metrics.accuracy:.4f} "
            f"val_macro_f1={val_metrics.macro_f1:.4f}"
            + (" *" if improved else "")
        )

        if early_stopping.should_stop:
            print(f"Early stopping triggered at epoch {epoch} (best epoch {best_epoch}, patience={patience}).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {"history": history, "best_epoch": best_epoch, "training_time_seconds": time.time() - start_time}


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def save_confusion_matrix(confusion: np.ndarray, id_to_label: dict[str, str], path: Path) -> None:
    import pandas as pd

    labels = [id_to_label[str(i)] for i in range(confusion.shape[0])]
    df = pd.DataFrame(confusion, index=labels, columns=labels)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)

"""Models, input preprocessing, augmentation and metrics for the FER-2013
facial-affect pilot. Used by scripts/train_fer2013.py on the GPU host and
by local evaluation/inference, so training and inference build the model
input the same way. Needs only torch, torchvision and numpy (no project
config, no MediaPipe) so the GPU bundle can import it as-is.

Two recipes are compared (decision D4):
* small_cnn - trained from scratch on the native 48x48 greyscale image.
* resnet18  - ImageNet-pretrained torchvision ResNet-18, every layer
              fine-tuned; the 48x48 image is upsampled to 112x112 and the
              grey channel copied into all three inputs.
They differ in input size *and* pretraining, so the comparison is between
two practical recipes, not an ablation of pretraining alone.

Every model sees exactly the 48x48 information: augmentation runs at 48x48
and upsampling is the last step, here and at inference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SOURCE_SIZE = 48
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ArchSpec:
    input_size: int
    in_channels: int
    mean: tuple[float, ...]
    std: tuple[float, ...]


ARCHS: dict[str, ArchSpec] = {
    # Fixed constants rather than train-set statistics: nothing to leak.
    "small_cnn": ArchSpec(SOURCE_SIZE, 1, (0.5,), (0.5,)),
    "resnet18": ArchSpec(112, 3, IMAGENET_MEAN, IMAGENET_STD),
}

# Augmentation ranges (training only; no vertical flips).
HFLIP_P = 0.5
MAX_ROTATION_DEG = 10.0
SCALE_RANGE = (0.9, 1.1)
BRIGHTNESS_RANGE = (0.8, 1.2)
CONTRAST_RANGE = (0.8, 1.2)


def _conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Four VGG-style blocks (48 -> 24 -> 12 -> 6 -> 3), global average
    pooling, dropout and a linear classifier; about 1.2M parameters."""

    def __init__(self, num_classes: int, channels: tuple[int, ...] = (32, 64, 128, 256), dropout: float = 0.3) -> None:
        super().__init__()
        blocks, cin = [], 1
        for cout in channels:
            blocks.append(_conv_block(cin, cout))
            cin = cout
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(cin, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_model(arch: str, num_classes: int, pretrained_weights: str | Path | None = None, download_imagenet: bool = False) -> nn.Module:
    """A fresh model. For resnet18, ImageNet weights come from
    `pretrained_weights` (a torchvision resnet18-*.pth file) or, if
    `download_imagenet`, from torchvision's cache/download. With neither,
    the backbone is random - what loading a trained checkpoint wants."""
    if arch == "small_cnn":
        return SmallCNN(num_classes)
    if arch == "resnet18":
        import torchvision

        if pretrained_weights is not None:
            model = torchvision.models.resnet18(weights=None)
            model.load_state_dict(torch.load(pretrained_weights, map_location="cpu", weights_only=True))
        elif download_imagenet:
            model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            model = torchvision.models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(f"unknown arch {arch!r} (expected one of {sorted(ARCHS)})")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def to_unit_float(images_uint8: torch.Tensor) -> torch.Tensor:
    """(N, 48, 48) uint8 -> (N, 1, 48, 48) float in [0, 1]."""
    return images_uint8.unsqueeze(1).float().div_(255.0)


def to_model_input(images01: torch.Tensor, arch: str) -> torch.Tensor:
    """(N, 1, 48, 48) float in [0, 1] -> the normalized tensor `arch` takes."""
    spec = ARCHS[arch]
    x = images01
    if spec.input_size != x.shape[-1]:
        x = F.interpolate(x, size=(spec.input_size, spec.input_size), mode="bilinear", align_corners=False)
    if spec.in_channels == 3:
        x = x.expand(-1, 3, -1, -1)
    mean = torch.tensor(spec.mean, device=x.device, dtype=x.dtype).view(1, -1, 1, 1)
    std = torch.tensor(spec.std, device=x.device, dtype=x.dtype).view(1, -1, 1, 1)
    return (x - mean) / std


def augment(images01: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Per-image random horizontal flip, rotation, scaling, brightness and
    contrast on (N, 1, H, W) floats in [0, 1]; all on the input's device, all
    randomness from `generator` (which must live on that device)."""
    n, device = images01.shape[0], images01.device

    def uniform(lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(n, generator=generator, device=device)

    flip = torch.where(torch.rand(n, generator=generator, device=device) < HFLIP_P, -1.0, 1.0)
    angle = uniform(-MAX_ROTATION_DEG, MAX_ROTATION_DEG) * (math.pi / 180.0)
    scale = uniform(*SCALE_RANGE)
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    zeros = torch.zeros_like(cos)
    # Output -> input sampling coordinates; the flip negates the x input column.
    theta = torch.stack([torch.stack([cos * flip, -sin, zeros], 1), torch.stack([sin * flip, cos, zeros], 1)], 1)
    grid = F.affine_grid(theta, list(images01.shape), align_corners=False)
    x = F.grid_sample(images01, grid, mode="bilinear", padding_mode="border", align_corners=False)

    brightness = uniform(*BRIGHTNESS_RANGE).view(n, 1, 1, 1)
    contrast = uniform(*CONTRAST_RANGE).view(n, 1, 1, 1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * contrast + mean
    return (x * brightness).clamp_(0.0, 1.0)


def class_weights(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Inverse-frequency weights from the *training* labels: N / (K * n_c),
    sklearn's "balanced" weights (average weight per training image is 1)."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    if (counts == 0).any():
        raise ValueError(f"a class has no training images: counts={counts.tolist()}")
    return counts.sum() / (num_classes * counts)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, label_names: tuple[str, ...]) -> dict:
    """Accuracy, macro-F1, per-class precision/recall/F1/support and the
    confusion matrix (rows = true, columns = predicted). Classes with no
    predictions get precision 0 (sklearn's zero_division=0)."""
    k = len(label_names)
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    tp = np.diag(cm).astype(np.float64)
    support, predicted = cm.sum(axis=1), cm.sum(axis=0)
    recall = np.divide(tp, support, out=np.zeros(k), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros(k), where=predicted > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(k), where=denom > 0)
    return {
        "n": int(cm.sum()),
        "accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "macro_f1": float(f1.mean()),
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])}
            for i, name in enumerate(label_names)
        },
        "confusion_matrix": cm.tolist(),
    }

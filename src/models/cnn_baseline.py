"""Pixel-based baseline for the CNN-vs-Transformer comparison (RQ2).

A lightweight ImageNet-pretrained CNN (torchvision MobileNetV3-Small) turns
each sampled RGB frame into a 576-dim embedding; the backbone is frozen. The
embedding sequence is classified by the *same* temporal Transformer the
landmark models use (SingleBranchTransformerSLRModel, same hyper-parameters),
so the two pipelines differ in what each frame is represented by - CNN
pixels features vs. MediaPipe hand landmarks - not in the sequence model.

Unavoidable differences, documented in the evaluation report:
* frames: the CNN sees NUM_FRAMES frames sampled uniformly over the whole
  clip; the landmark model sees every frame up to target_length (134).
* augmentation: embeddings are pre-computed once, so no training-time
  augmentation; the landmark model uses landmark-space augmentation.
* framing: frames are resized to 224x224 without cropping (aspect ratio is
  not kept) so hands near the frame edge are never cut off.

The backbone weights are loaded from torchvision's local cache
(~/.cache/torch/hub/checkpoints); nothing is fetched at inference time if
the file is already there.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn

from src.models.fusion_variants import SingleBranchTransformerSLRModel

BACKBONE_NAME = "mobilenet_v3_small"
EMBEDDING_DIM = 576
NUM_FRAMES = 32
IMAGE_SIZE = 224
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def sample_frame_indices(n_frames: int, num_samples: int = NUM_FRAMES) -> np.ndarray:
    """Uniformly spaced indices over [0, n_frames). Short clips repeat
    frames rather than padding, so every clip yields num_samples real frames."""
    if n_frames <= 0:
        raise ValueError("clip has no frames")
    return np.linspace(0, n_frames - 1, num_samples).round().astype(int)


def preprocess_frames(frames_bgr: list[np.ndarray]) -> torch.Tensor:
    """BGR uint8 frames -> (T, 3, 224, 224) ImageNet-normalized float tensor."""
    batch = np.empty((len(frames_bgr), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
    for i, frame in enumerate(frames_bgr):
        rgb = cv2.cvtColor(cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        batch[i] = (rgb.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    return torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous()


class FrozenFrameEncoder(nn.Module):
    """MobileNetV3-Small up to global average pooling; parameters frozen and
    kept in eval mode (BatchNorm statistics are never updated)."""

    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.features = net.features
        self.pool = net.avgpool
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "FrozenFrameEncoder":
        return super().train(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.pool(self.features(images)).flatten(1)


def build_head(num_classes: int, **hparams) -> SingleBranchTransformerSLRModel:
    return SingleBranchTransformerSLRModel(input_dim=EMBEDDING_DIM, num_classes=num_classes, max_len=NUM_FRAMES + 1, **hparams)


class CNNSignClassifier(nn.Module):
    """End-to-end pixel model for inference/benchmarking: frames -> logits."""

    def __init__(self, head: SingleBranchTransformerSLRModel, encoder: FrozenFrameEncoder | None = None) -> None:
        super().__init__()
        self.encoder = encoder or FrozenFrameEncoder()
        self.head = head

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: (T, 3, 224, 224) for one clip -> (1, num_classes) logits."""
        emb = self.encoder(images).unsqueeze(0)
        mask = torch.ones(emb.shape[:2], dtype=torch.bool, device=emb.device)
        return self.head(emb, mask)


def read_sampled_frames(video_path, num_samples: int = NUM_FRAMES) -> tuple[list[np.ndarray], int]:
    """Decodes the whole clip (frame counts in container headers are not
    reliable) and returns the uniformly sampled frames plus the decoded count."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    if not frames:
        raise RuntimeError(f"No frames could be read from {video_path}")
    idx = sample_frame_indices(len(frames), num_samples)
    return [frames[i] for i in idx], len(frames)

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

Fine-tuned variant (FINETUNED_VARIANT, scripts/train_custom10_cnn_finetune.py,
protocol in docs/cnn_finetune_protocol.md): same backbone and head, but every
backbone weight is trained (at BACKBONE_LR_RATIO x the head learning rate)
with BatchNorm running statistics frozen at their ImageNet values, plus
clip-consistent augmentation (ClipAugmentor). The architecture - and
therefore the inference cost - is identical to the frozen pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.models.fusion_variants import SingleBranchTransformerSLRModel

BACKBONE_NAME = "mobilenet_v3_small"
FINETUNED_VARIANT = f"{BACKBONE_NAME}_finetuned"
BACKBONE_LR_RATIO = 0.1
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


def resize_frames_uint8(frames_bgr: list[np.ndarray]) -> np.ndarray:
    """BGR frames -> (T, 224, 224, 3) RGB uint8: the integer half of
    preprocess_frames. Fine-tuning data is stored at this stage, so training
    sees exactly the pixels the CPU inference path produces."""
    import cv2

    return np.stack(
        [cv2.cvtColor(cv2.resize(f, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for f in frames_bgr]
    )


def preprocess_frames(frames_bgr: list[np.ndarray]) -> torch.Tensor:
    """BGR uint8 frames -> (T, 3, 224, 224) ImageNet-normalized float tensor."""
    rgb = resize_frames_uint8(frames_bgr).astype(np.float32)
    batch = (rgb / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    return torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous()


def normalize_uint8_frames(frames: torch.Tensor) -> torch.Tensor:
    """(..., H, W, 3) RGB uint8 -> (N, 3, H, W) ImageNet-normalized float, the
    float half of preprocess_frames, on whatever device `frames` is on."""
    x = frames.reshape(-1, *frames.shape[-3:]).permute(0, 3, 1, 2).float().div(255.0)
    mean = torch.as_tensor(_IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.as_tensor(_IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def _mobilenet_trunk(weights_path: Path | str | None) -> tuple[nn.Module, nn.Module]:
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    if weights_path is None:
        net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    else:  # explicit file, e.g. on a GPU host without the torch hub cache
        net = mobilenet_v3_small(weights=None)
        net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return net.features, net.avgpool


class FrozenFrameEncoder(nn.Module):
    """MobileNetV3-Small up to global average pooling; parameters frozen and
    kept in eval mode (BatchNorm statistics are never updated)."""

    def __init__(self) -> None:
        super().__init__()
        self.features, self.pool = _mobilenet_trunk(None)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "FrozenFrameEncoder":
        return super().train(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.pool(self.features(images)).flatten(1)


class FineTunableFrameEncoder(nn.Module):
    """MobileNetV3-Small up to global average pooling with every weight
    trainable (BatchNorm affine parameters included) but BatchNorm running
    statistics frozen: BatchNorm layers stay in eval mode even in train().
    A batch is 16 clips x 32 near-identical frames, so per-batch statistics
    would be biased and differ from inference; frozen statistics also make
    gradient accumulation over micro-batches exact."""

    def __init__(self, weights_path: Path | str | None = None) -> None:
        super().__init__()
        self.features, self.pool = _mobilenet_trunk(weights_path)

    def train(self, mode: bool = True) -> "FineTunableFrameEncoder":
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.pool(self.features(images)).flatten(1)


def build_head(num_classes: int, **hparams) -> SingleBranchTransformerSLRModel:
    return SingleBranchTransformerSLRModel(input_dim=EMBEDDING_DIM, num_classes=num_classes, max_len=NUM_FRAMES + 1, **hparams)


class FineTunedCNN(nn.Module):
    """Training-time pixel model: (B, T, 3, H, W) normalized frames -> logits.
    `time_mask` (B, T) bool zeroes those steps' embeddings at the head input
    and leaves the attention mask unchanged - what the landmark
    SequenceAugmentor's temporal cutout does to the landmark features."""

    def __init__(self, encoder: FineTunableFrameEncoder, head: SingleBranchTransformerSLRModel) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, images: torch.Tensor, time_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t = images.shape[:2]
        emb = self.encoder(images.flatten(0, 1)).view(b, t, -1)
        if time_mask is not None:
            emb = emb.masked_fill(time_mask.unsqueeze(-1), 0.0)
        return self.head(emb, torch.ones(b, t, dtype=torch.bool, device=emb.device))

    def param_groups(self, lr: float) -> list[dict]:
        return [
            {"params": list(self.encoder.parameters()), "lr": lr * BACKBONE_LR_RATIO},
            {"params": list(self.head.parameters()), "lr": lr},
        ]


@dataclass
class ClipAugmentor:
    """Clip-consistent augmentation for the fine-tuned CNN. Every random draw
    is made once per clip and applied identically to all of its frames, so a
    clip stays a coherent video (no frame-to-frame flicker or jumps):

    * crop: a square of side U(crop_scale) x the frame side at a uniformly
      random position, resized back to the frame size (zoom 1.00-1.11x);
      the counterpart of the landmark model's global scale ~N(1, 0.05).
    * brightness x U(brightness), then contrast x U(contrast) around the
      clip's mean grey level, clamped to [0, 1]; the photometric counterpart
      of landmark jitter (which, unlike this, is drawn per frame).
    * temporal cutout: with time_mask_prob, 1..time_mask_max_frames
      consecutive steps of the NUM_FRAMES are zeroed at the head input
      (FineTunedCNN time_mask).
    No horizontal flip: mirroring changes the signing hand, and the landmark
    augmentation does not mirror either. All draws come from the generator
    passed in, so runs are reproducible per seed.
    """

    crop_scale: tuple[float, float] = (0.90, 1.00)
    brightness: tuple[float, float] = (0.90, 1.10)
    contrast: tuple[float, float] = (0.90, 1.10)
    time_mask_prob: float = 0.3
    time_mask_max_frames: int = 2

    @staticmethod
    def _uniform(n: int, bounds: tuple[float, float], gen: torch.Generator, device: torch.device) -> torch.Tensor:
        lo, hi = bounds
        return lo + (hi - lo) * torch.rand(n, generator=gen, device=device)

    def pixels(self, frames01: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        """frames01: (B, T, 3, H, W) float in [0, 1] -> augmented copy."""
        b, t, c, h, w = frames01.shape
        dev = frames01.device
        scale = self._uniform(b, self.crop_scale, gen, dev)
        # affine_grid maps output to input coordinates in [-1, 1]: zoom in by
        # 1/scale, centred anywhere the crop still fits inside the frame.
        tx = (2 * torch.rand(b, generator=gen, device=dev) - 1) * (1 - scale)
        ty = (2 * torch.rand(b, generator=gen, device=dev) - 1) * (1 - scale)
        theta = torch.zeros(b, 2, 3, device=dev)
        theta[:, 0, 0], theta[:, 1, 1], theta[:, 0, 2], theta[:, 1, 2] = scale, scale, tx, ty
        flat = frames01.reshape(b * t, c, h, w)
        grid = F.affine_grid(theta.repeat_interleave(t, dim=0), [b * t, c, h, w], align_corners=False)
        x = F.grid_sample(flat, grid, mode="bilinear", padding_mode="border", align_corners=False).view(b, t, c, h, w)

        bright = self._uniform(b, self.brightness, gen, dev).view(b, 1, 1, 1, 1)
        contrast = self._uniform(b, self.contrast, gen, dev).view(b, 1, 1, 1, 1)
        x = (x * bright).clamp(0, 1)
        grey = (0.299 * x[:, :, 0] + 0.587 * x[:, :, 1] + 0.114 * x[:, :, 2]).mean(dim=(1, 2, 3)).view(b, 1, 1, 1, 1)
        return ((x - grey) * contrast + grey).clamp(0, 1)

    def time_mask(self, b: int, t: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
        mask = torch.zeros(b, t, dtype=torch.bool, device=device)
        hit = torch.rand(b, generator=gen, device=device) < self.time_mask_prob
        lengths = torch.randint(1, self.time_mask_max_frames + 1, (b,), generator=gen, device=device)
        starts = (torch.rand(b, generator=gen, device=device) * (t - lengths + 1)).floor().long()
        for i in torch.nonzero(hit).flatten().tolist():
            mask[i, starts[i] : starts[i] + lengths[i]] = True
        return mask


def model_input(
    frames_u8: torch.Tensor, augmentor: ClipAugmentor | None = None, gen: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(B, T, H, W, 3) uint8 -> ((B, T, 3, H, W) normalized float, time_mask).
    Without an augmentor this is exactly normalize_uint8_frames."""
    b, t, h, w = frames_u8.shape[:4]
    if augmentor is None:
        return normalize_uint8_frames(frames_u8).view(b, t, 3, h, w), None
    x01 = augmentor.pixels(frames_u8.permute(0, 1, 4, 2, 3).float().div(255.0), gen)
    mean = torch.as_tensor(_IMAGENET_MEAN, device=x01.device).view(1, 1, 3, 1, 1)
    std = torch.as_tensor(_IMAGENET_STD, device=x01.device).view(1, 1, 3, 1, 1)
    return (x01 - mean) / std, augmentor.time_mask(b, t, gen, frames_u8.device)


class CNNSignClassifier(nn.Module):
    """End-to-end pixel model for inference/benchmarking: frames -> logits."""

    def __init__(
        self, head: SingleBranchTransformerSLRModel, encoder: FrozenFrameEncoder | FineTunableFrameEncoder | None = None
    ) -> None:
        super().__init__()
        self.encoder = encoder or FrozenFrameEncoder()
        self.head = head

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: (T, 3, 224, 224) for one clip -> (1, num_classes) logits."""
        emb = self.encoder(images).unsqueeze(0)
        mask = torch.ones(emb.shape[:2], dtype=torch.bool, device=emb.device)
        return self.head(emb, mask)


def load_finetuned_classifier(checkpoint_path: Path | str, num_classes: int, hparams: dict) -> CNNSignClassifier:
    """Rebuilds the end-to-end inference model from a fine-tuned checkpoint
    (best.pt of scripts/train_custom10_cnn_finetune.py); the backbone's
    ImageNet initialisation is overwritten by the fine-tuned weights."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = FineTunedCNN(FineTunableFrameEncoder(), build_head(num_classes, **hparams))
    model.load_state_dict(ckpt["model"])
    return CNNSignClassifier(model.head, model.encoder).eval()


def read_sampled_frames(video_path, num_samples: int = NUM_FRAMES) -> tuple[list[np.ndarray], int]:
    """Decodes the whole clip (frame counts in container headers are not
    reliable) and returns the uniformly sampled frames plus the decoded count."""
    import cv2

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

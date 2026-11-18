"""Training-time sequence/landmark augmentation for small-sample training
(written for WLASL300, ~3.5 train videos/class; used by --augment in
scripts/train_custom10.py). Recipe follows the skeleton-action-
recognition augmentation literature reviewed in
the archived literature note (docs/PROJECT_DOCUMENTATION.md §17.2; Phase 1, "Data augmentation for
small skeleton/landmark datasets"): random rotation, scaling, jitter/noise,
and temporal masking, applied on the fly per-sample so the underlying
feature files are never modified.

Operates directly on the already-padded (batch, time, dim) feature tensors
MultimodalSignDataset returns, so it composes with the existing
`feature_transform` hook in src/train.py without any dataset changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def _rotate_xy(points: torch.Tensor, angles_rad: torch.Tensor) -> torch.Tensor:
    """points: (batch, time, n_points, 3). angles_rad: (batch,). Applies an
    in-image-plane (x, y) rotation per sample, leaving z untouched - a small
    random head-tilt/camera-angle perturbation, not a full 3D rotation."""
    cos = torch.cos(angles_rad).view(-1, 1, 1)
    sin = torch.sin(angles_rad).view(-1, 1, 1)
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    x_rot = x * cos - y * sin
    y_rot = x * sin + y * cos
    return torch.stack([x_rot, y_rot, z], dim=-1)


@dataclass
class SequenceAugmentor:
    """Callable augmentation applied to one batch of training features.

    jitter_std: additive Gaussian noise std, applied to every feature.
    scale_std: per-sample multiplicative scale ~ N(1, scale_std).
    time_mask_prob: probability a given sample gets a temporal-cutout mask.
    time_mask_max_frames: max contiguous frames zeroed out per masked sample.
    rotation_deg_std: if > 0 and `landmark_slice` is set, applies a random
      in-plane rotation (degrees, std of a zero-mean Gaussian) to the 3D
      points in that slice before the generic jitter/scale/time-mask steps.
    landmark_slice: slice into the feature dim covering a flattened
      (n_points, 3) landmark block (e.g. config.CUSTOM10_RAW_FACE_SLICE) -
      required for rotation, ignored otherwise.
    num_landmark_points: number of (x, y, z) points in `landmark_slice`.
    """

    jitter_std: float = 0.01
    scale_std: float = 0.05
    time_mask_prob: float = 0.3
    time_mask_max_frames: int = 8
    rotation_deg_std: float = 0.0
    landmark_slice: slice | None = None
    num_landmark_points: int = 478

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        """features: (batch, time, dim). Returns an augmented copy; the
        input tensor is not modified in place."""
        x = features.clone()
        batch, time_steps, _ = x.shape
        device = x.device

        if self.rotation_deg_std > 0 and self.landmark_slice is not None:
            block = x[..., self.landmark_slice]
            points = block.view(batch, time_steps, self.num_landmark_points, 3)
            angles_rad = torch.deg2rad(torch.randn(batch, device=device) * self.rotation_deg_std)
            rotated = _rotate_xy(points, angles_rad)
            x[..., self.landmark_slice] = rotated.reshape(batch, time_steps, -1)

        if self.scale_std > 0:
            scale = 1.0 + torch.randn(batch, 1, 1, device=device) * self.scale_std
            x = x * scale

        if self.jitter_std > 0:
            x = x + torch.randn_like(x) * self.jitter_std

        if self.time_mask_prob > 0 and self.time_mask_max_frames > 0:
            for b in range(batch):
                if torch.rand(1).item() >= self.time_mask_prob:
                    continue
                mask_len = int(torch.randint(1, self.time_mask_max_frames + 1, (1,)).item())
                if mask_len >= time_steps:
                    continue
                start = int(torch.randint(0, time_steps - mask_len + 1, (1,)).item())
                x[b, start : start + mask_len, :] = 0.0

        return x

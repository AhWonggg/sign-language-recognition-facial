"""Raw face-mesh preprocessing used by the face-reading Transformers in
src/models/fusion_variants.py: nose-centered + inter-eye-scaled landmark
normalization and per-frame velocity ("temporal movement") features over the
raw (batch, time, 478*3) landmark sequence.

Normalization uses the same reference points as src/face_features.py
(config.NOSE_TIP for centering, config.LEFT_EYE_OUTER_CORNER/
RIGHT_EYE_OUTER_CORNER for inter-eye scale), applied to the whole 478-point
mesh.
"""

from __future__ import annotations

import torch

from src import config

NUM_FACE_LANDMARKS = 478
RAW_FACE_DIM = NUM_FACE_LANDMARKS * 3  # 1434


def normalize_landmarks(flat_landmarks: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """flat_landmarks: (..., 1434), the flattened (478, 3) mesh for one frame.
    Returns nose-centered, inter-eye-distance-scaled landmarks in the same
    shape. Zero-padded frames (from Dataset padding) stay exactly zero: the
    nose tip of an all-zero frame is itself zero, so centering is a no-op,
    and dividing by `eps` instead of the (zero) inter-eye distance avoids
    inf/nan without requiring the caller to pre-mask before this layer."""
    shape = flat_landmarks.shape
    points = flat_landmarks.view(*shape[:-1], NUM_FACE_LANDMARKS, 3)

    nose = points[..., config.NOSE_TIP, :].unsqueeze(-2)
    centered = points - nose

    left_eye = points[..., config.LEFT_EYE_OUTER_CORNER, :]
    right_eye = points[..., config.RIGHT_EYE_OUTER_CORNER, :]
    inter_eye = torch.linalg.norm(left_eye - right_eye, dim=-1, keepdim=True).unsqueeze(-2)
    scaled = centered / (inter_eye + eps)

    return scaled.reshape(*shape)


def temporal_movement(normalized: torch.Tensor) -> torch.Tensor:
    """normalized: (batch, time, 1434). Returns frame-to-frame velocity in
    the same shape; the first frame's velocity is zero (no prior frame to
    difference against)."""
    velocity = torch.zeros_like(normalized)
    velocity[:, 1:, :] = normalized[:, 1:, :] - normalized[:, :-1, :]
    return velocity

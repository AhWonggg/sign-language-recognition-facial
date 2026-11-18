"""Sequence padding shared by the training-tensor build
(src/preprocessing/build_custom10_multimodal_features.py) and live inference
(src/inference.py), so both shape a clip exactly the same way."""

from __future__ import annotations

import numpy as np


def pad_or_truncate(fused: np.ndarray, target_length: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Returns (padded_features, mask, truncated). Longer-than-target
    sequences are truncated to the first target_length frames (mask all
    True); shorter sequences are zero-padded at the end (mask True for real
    frames, False for padding)."""
    frames = fused.shape[0]
    if frames >= target_length:
        return fused[:target_length], np.ones(target_length, dtype=bool), frames > target_length

    padded = np.zeros((target_length, fused.shape[1]), dtype=np.float32)
    padded[:frames] = fused
    mask = np.zeros(target_length, dtype=bool)
    mask[:frames] = True
    return padded, mask, False

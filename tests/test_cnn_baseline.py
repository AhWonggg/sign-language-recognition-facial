"""CNN baseline (src/models/cnn_baseline.py): frame sampling, preprocessing,
frozen backbone and end-to-end output shape."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.models import cnn_baseline


def _weights_cached() -> bool:
    return any((Path(torch.hub.get_dir()) / "checkpoints").glob("mobilenet_v3_small-*.pth"))


def test_frame_sampling_is_uniform_and_covers_short_clips() -> None:
    idx = cnn_baseline.sample_frame_indices(100, 5)
    assert idx[0] == 0 and idx[-1] == 99 and np.all(np.diff(idx) > 0)
    short = cnn_baseline.sample_frame_indices(3, 8)
    assert len(short) == 8 and set(short) <= {0, 1, 2}
    with pytest.raises(ValueError):
        cnn_baseline.sample_frame_indices(0, 8)


def test_preprocess_gives_imagenet_normalized_224_tensor() -> None:
    frames = [np.full((480, 640, 3), 128, np.uint8)] * 4
    x = cnn_baseline.preprocess_frames(frames)
    assert x.shape == (4, 3, 224, 224)
    assert torch.isfinite(x).all() and abs(float(x.mean())) < 1.0


@pytest.mark.skipif(not _weights_cached(), reason="MobileNetV3-Small ImageNet weights not in the torch hub cache")
def test_backbone_is_frozen_and_pipeline_outputs_ten_logits() -> None:
    encoder = cnn_baseline.FrozenFrameEncoder()
    assert not any(p.requires_grad for p in encoder.parameters())
    encoder.train()
    assert not encoder.training, "frozen backbone must stay in eval mode (BatchNorm stats fixed)"

    head = cnn_baseline.build_head(num_classes=10, d_model=96, nhead=4, num_layers=2, dropout=0.4)
    model = cnn_baseline.CNNSignClassifier(head, encoder).eval()
    images = cnn_baseline.preprocess_frames([np.zeros((240, 320, 3), np.uint8)] * cnn_baseline.NUM_FRAMES)
    logits = model(images)
    assert logits.shape == (1, 10) and torch.isfinite(logits).all()
    assert encoder(images[:2]).shape == (2, cnn_baseline.EMBEDDING_DIM)

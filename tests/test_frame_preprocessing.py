"""Unit tests for the crop-before-detect preprocessing math
(src/frame_preprocessing.py) - no video I/O, no MediaPipe.

Run directly for a printed summary:
    python tests/test_frame_preprocessing.py

Or run under pytest:
    pytest tests/test_frame_preprocessing.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.frame_preprocessing import compute_crop_box, crop_and_resize, prepare_detection_frame


def test_compute_crop_box_matches_ratios() -> None:
    x0, y0, x1, y1 = compute_crop_box(720, 1280, top_ratio=0.55, width_ratio=0.50)
    assert y0 == 0
    assert y1 == round(720 * 0.55)
    assert (x1 - x0) == round(1280 * 0.50)
    # Centered: equal margin on both sides of the crop.
    assert x0 == 1280 - x1


def test_crop_and_resize_output_shape() -> None:
    frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    resized, (x0, y0, x1, y1) = crop_and_resize(frame, top_ratio=0.55, width_ratio=0.50, size=640)

    assert resized.shape == (640, 640, 3)
    assert 0 <= x0 < x1 <= 1280
    assert y0 == 0
    assert y1 == round(720 * 0.55)


def test_prepare_detection_frame_respects_enabled_flag() -> None:
    frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)

    detection_frame, crop_box = prepare_detection_frame(frame, enabled=False)
    assert detection_frame.shape == frame.shape
    assert crop_box is None

    detection_frame, crop_box = prepare_detection_frame(frame, enabled=True)
    assert detection_frame.shape == (config.FACE_CROP_SIZE, config.FACE_CROP_SIZE, 3)
    assert crop_box is not None


def test_prepare_detection_frame_defaults_to_config() -> None:
    frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    detection_frame, crop_box = prepare_detection_frame(frame)

    if config.FACE_CROP_ENABLED:
        assert detection_frame.shape == (config.FACE_CROP_SIZE, config.FACE_CROP_SIZE, 3)
        assert crop_box is not None
    else:
        assert detection_frame.shape == frame.shape
        assert crop_box is None


def main() -> None:
    test_compute_crop_box_matches_ratios()
    test_crop_and_resize_output_shape()
    test_prepare_detection_frame_respects_enabled_flag()
    test_prepare_detection_frame_defaults_to_config()
    print("All frame_preprocessing tests passed")


if __name__ == "__main__":
    main()

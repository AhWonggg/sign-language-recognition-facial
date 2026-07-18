"""Milestone 2, Phase 2: verify raw facial landmark extraction produces a
correctly-shaped .npy file for one How2Sign clip.

Run directly for a printed summary:
    python tests/test_landmark_extraction.py
    python tests/test_landmark_extraction.py path/to/other_clip.mp4

Or run under pytest:
    pytest tests/test_landmark_extraction.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.preprocessing.extract_facial_landmarks import (
    NUM_COORDS,
    NUM_LANDMARKS,
    process_single_video,
)
from tests.test_face_landmarker import _default_sample_video


def run_extraction_test(video_path: Path) -> None:
    print(f"Video: {video_path.name}")

    # overwrite=True keeps this test reproducible on repeated runs, unlike
    # the production default of skipping clips that already have a .npy.
    result = process_single_video(video_path, output_dir=config.FACIAL_LANDMARKS_DIR, overwrite=True)
    assert result.status == "success", f"Extraction failed: {result.error}"

    output_path = Path(result.output_path)
    assert output_path.exists(), f".npy file was not created at {output_path}"

    landmarks = np.load(output_path)

    print(f"Frames: {result.total_frames}")
    print(f"Landmark array: {landmarks.shape}")
    print(f"Detection rate: {result.detection_rate:.1%}")

    assert landmarks.ndim == 3, f"Expected a 3D array, got shape {landmarks.shape}"
    assert landmarks.shape == (result.total_frames, NUM_LANDMARKS, NUM_COORDS), (
        f"Unexpected shape {landmarks.shape}, expected "
        f"({result.total_frames}, {NUM_LANDMARKS}, {NUM_COORDS})"
    )
    assert result.detected_frames > 0, "No frames had a detected face"
    assert np.any(landmarks != 0), "Landmark array is entirely zeros"

    print("Saved successfully")
    print("Phase 2 test passed")


def test_landmark_extraction() -> None:
    run_extraction_test(_default_sample_video())


def main() -> None:
    video_path = Path(sys.argv[1]) if len(sys.argv) > 1 else _default_sample_video()
    run_extraction_test(video_path)


if __name__ == "__main__":
    main()

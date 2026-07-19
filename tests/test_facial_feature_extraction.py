"""Milestone 2, Phase 3: verify facial-region feature engineering produces a
correctly-shaped, NaN-free feature array from one clip's raw landmarks.

Run directly for a printed summary:
    python tests/test_facial_feature_extraction.py
    python tests/test_facial_feature_extraction.py data/features/facial_landmarks/xxx.npy

Or run under pytest:
    pytest tests/test_facial_feature_extraction.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.face_features import FEATURE_COLUMNS
from src.preprocessing.extract_facial_features import process_single_landmark_file
from src.preprocessing.extract_facial_landmarks import process_single_video
from tests.test_face_landmarker import _default_sample_video


def _ensure_landmark_file() -> Path:
    """Phase 3 reads Phase 2's output, so make sure the sample clip's raw
    landmarks exist (reusing the same known-good clip from the Phase 1/2
    tests) before extracting features from them."""
    video_path = _default_sample_video()
    landmark_result = process_single_video(video_path, output_dir=config.FACIAL_LANDMARKS_DIR, overwrite=False)
    assert landmark_result.status in ("success", "skipped"), landmark_result.error
    return Path(landmark_result.output_path)


def run_feature_extraction_test(landmark_path: Path, output_dir: Path) -> None:
    landmarks = np.load(landmark_path)
    print(f"Input landmark shape: {landmarks.shape}")

    # Writes into an isolated tmp_path directory, never config.FACIAL_FEATURES_DIR -
    # a test must never overwrite the real production .npy files (Milestone 3
    # audit, Finding 6). overwrite=True keeps this test reproducible on
    # repeated runs within its own tmp directory.
    result = process_single_landmark_file(landmark_path, output_dir=output_dir, overwrite=True)
    assert result.status == "success", f"Feature extraction failed: {result.error}"

    output_path = Path(result.feature_path)
    assert output_path.exists(), f".npy feature file was not created at {output_path}"

    features = np.load(output_path)
    print(f"Output feature shape: {features.shape}")

    assert features.ndim == 2, f"Expected a 2D array, got shape {features.shape}"
    assert features.shape[0] == landmarks.shape[0], "Feature row count must match input frame count"
    assert features.shape[1] == len(FEATURE_COLUMNS), (
        f"Expected {len(FEATURE_COLUMNS)} features, got {features.shape[1]}"
    )
    assert features.size > 0, "Feature array is empty"
    assert not np.isnan(features).any(), "Feature array contains NaN values"
    assert not np.isinf(features).any(), "Feature array contains infinite values"

    print("Feature extraction successful")
    print("Phase 3 test passed")


def test_facial_feature_extraction(tmp_path) -> None:
    run_feature_extraction_test(_ensure_landmark_file(), output_dir=tmp_path)


def main() -> None:
    import tempfile

    landmark_path = Path(sys.argv[1]) if len(sys.argv) > 1 else _ensure_landmark_file()
    with tempfile.TemporaryDirectory() as tmp:
        run_feature_extraction_test(landmark_path, output_dir=Path(tmp))


if __name__ == "__main__":
    main()

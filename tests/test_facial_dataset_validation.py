"""Milestone 3: unit tests for src/preprocessing/validate_facial_dataset.py.

Uses small synthetic (frames, 20) arrays rather than the full dataset, so
this test suite runs fast and exercises every classification path (valid,
wrong dimension, NaN, Inf, empty, non-binary mask, frame-count mismatch)
independently of what's currently on disk.

Run directly for a printed summary, or under pytest:
    pytest tests/test_facial_dataset_validation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.face_features import CLEAN_FEATURE_COLUMNS
from src.preprocessing.validate_facial_dataset import (
    STATUS_EXCLUDED,
    STATUS_VALID,
    STATUS_WARNING,
    validate_sample,
)

NUM_FEATURES = len(CLEAN_FEATURE_COLUMNS)


def _good_array(frames: int = 30) -> np.ndarray:
    # A small constant well within every column's configured physiological
    # bound (see config.FEATURE_VALUE_BOUNDS) - a "valid" fixture must not
    # accidentally trip the soft out-of-bounds check.
    arr = np.full((frames, NUM_FEATURES), 0.3, dtype=np.float32)
    arr[:, -1] = 1.0  # face_detected all-detected
    return arr


def _save(tmp_path: Path, arr: np.ndarray, name: str = "clip.npy") -> Path:
    path = tmp_path / name
    np.save(path, arr)
    return path


def test_loading_valid_feature_file(tmp_path):
    arr = _good_array(30)
    path = _save(tmp_path, arr)
    result = validate_sample("s1", "s1", str(path), manifest_num_frames=30, detection_rate=1.0)
    assert result.classification == STATUS_VALID
    assert result.loadable and result.ndim_ok and result.feature_dim_ok
    assert not result.issues


def test_rejects_incorrect_feature_dimension(tmp_path):
    arr = np.zeros((30, 19), dtype=np.float32)  # missing face_detected column
    path = _save(tmp_path, arr)
    result = validate_sample("s2", "s2", str(path), manifest_num_frames=30, detection_rate=1.0)
    assert result.classification == STATUS_EXCLUDED
    assert not result.feature_dim_ok
    assert any("feature_dim_mismatch" in issue for issue in result.issues)


def test_detects_nan(tmp_path):
    arr = _good_array(30)
    arr[5, 0] = np.nan
    path = _save(tmp_path, arr)
    result = validate_sample("s3", "s3", str(path), manifest_num_frames=30, detection_rate=1.0)
    assert result.has_nan is True
    assert result.classification == STATUS_EXCLUDED
    assert "nan_values" in result.issues


def test_detects_inf(tmp_path):
    arr = _good_array(30)
    arr[5, 0] = np.inf
    path = _save(tmp_path, arr)
    result = validate_sample("s4", "s4", str(path), manifest_num_frames=30, detection_rate=1.0)
    assert result.has_inf is True
    assert result.classification == STATUS_EXCLUDED
    assert "inf_values" in result.issues


def test_detects_empty_sequence(tmp_path):
    arr = np.zeros((0, NUM_FEATURES), dtype=np.float32)
    path = _save(tmp_path, arr)
    result = validate_sample("s5", "s5", str(path), manifest_num_frames=0, detection_rate=-1.0)
    assert result.has_frames is False
    assert result.classification == STATUS_EXCLUDED
    assert "empty_sequence" in result.issues


def test_validates_binary_face_detected_mask(tmp_path):
    arr = _good_array(30)
    arr[:, -1] = 0.5  # not a valid binary value
    path = _save(tmp_path, arr)
    result = validate_sample("s6", "s6", str(path), manifest_num_frames=30, detection_rate=1.0)
    assert result.face_detected_binary_ok is False
    assert result.classification == STATUS_EXCLUDED
    assert "face_detected_not_binary" in result.issues


def test_all_zero_sequence_is_excluded(tmp_path):
    arr = np.zeros((30, NUM_FEATURES), dtype=np.float32)
    path = _save(tmp_path, arr)
    result = validate_sample("s7", "s7", str(path), manifest_num_frames=30, detection_rate=0.0)
    assert result.not_all_zero is False
    assert result.classification == STATUS_EXCLUDED
    assert "all_zero_sequence" in result.issues


def test_frame_count_metadata_mismatch_is_excluded(tmp_path):
    arr = _good_array(30)
    path = _save(tmp_path, arr)
    result = validate_sample("s8", "s8", str(path), manifest_num_frames=999, detection_rate=1.0)
    assert result.frame_count_matches_metadata is False
    assert result.classification == STATUS_EXCLUDED


def test_low_detection_rate_is_warning_not_excluded(tmp_path):
    arr = _good_array(30)
    arr[:, -1] = 1.0
    arr[:20, -1] = 0.0  # 10/30 detected -> rate below MIN_DETECTION_RATE but above CRITICAL
    path = _save(tmp_path, arr)
    result = validate_sample("s9", "s9", str(path), manifest_num_frames=30, detection_rate=10 / 30)
    assert result.classification == STATUS_WARNING


def test_critical_low_detection_with_few_frames_is_excluded(tmp_path):
    arr = _good_array(30)
    arr[:, -1] = 0.0
    arr[:3, -1] = 1.0  # only 3 detected frames out of 30
    path = _save(tmp_path, arr)
    result = validate_sample("s10", "s10", str(path), manifest_num_frames=30, detection_rate=3 / 30)
    assert result.classification == STATUS_EXCLUDED
    assert "critical_detection_quality" in result.issues


def test_missing_file_is_excluded(tmp_path):
    missing_path = tmp_path / "does_not_exist.npy"
    result = validate_sample("s11", "s11", str(missing_path), manifest_num_frames=30, detection_rate=1.0)
    assert result.loadable is False
    assert result.classification == STATUS_EXCLUDED
    assert "file_missing" in result.issues


def run_all() -> None:
    tests = [obj for name, obj in globals().items() if name.startswith("test_")]
    import tempfile

    for test in tests:
        with tempfile.TemporaryDirectory() as tmp:
            test(Path(tmp))
        print(f"  ok: {test.__name__}")
    print(f"All {len(tests)} validation tests passed")


if __name__ == "__main__":
    run_all()

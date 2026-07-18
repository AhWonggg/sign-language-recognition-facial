"""Phase 6C: verify the facial feature cleaning pipeline for a small
(3-clip) sample.

Run directly for a printed summary:
    python tests/test_clean_facial_features.py

Or run under pytest:
    pytest tests/test_clean_facial_features.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src import config
from src.face_features import CLEAN_FEATURE_COLUMNS, FEATURE_COLUMNS
from src.preprocessing.clean_facial_features import (
    VELOCITY_COLUMNS,
    VELOCITY_LIMITS,
    process_feature_files,
)

SAMPLE_SIZE = 3


def _sample_feature_paths() -> list[Path]:
    """Reuses whatever Phase 6B feature files already exist on disk, so this
    stays a small-sample test rather than a full-dataset run."""
    paths = sorted(config.FACIAL_FEATURES_DIR.glob("*.npy"))[:SAMPLE_SIZE]
    assert paths, "No feature files found - run extract_facial_features.py first"
    return paths


def run_phase6c_test() -> None:
    feature_paths = _sample_feature_paths()
    print(f"Sample clips: {[p.stem for p in feature_paths]}")

    results = process_feature_files(feature_paths, overwrite=True)

    for result in results:
        assert result.status == "success", f"{result.clip_id}: {result.error}"

        # Output file exists.
        clean_path = Path(result.clean_feature_path)
        assert clean_path.exists(), f"{result.clip_id}: clean feature file missing"

        cleaned = np.load(clean_path)

        # Shape is (frames, 20).
        assert cleaned.ndim == 2, f"{result.clip_id}: expected 2D array, got {cleaned.ndim}D"
        assert cleaned.shape[1] == len(CLEAN_FEATURE_COLUMNS) == 20, (
            f"{result.clip_id}: expected {len(CLEAN_FEATURE_COLUMNS)} columns, got {cleaned.shape[1]}"
        )

        # Frame count matches the original (pre-cleaning) feature file.
        original = np.load(result.original_feature_path)
        assert cleaned.shape[0] == original.shape[0], (
            f"{result.clip_id}: frame count changed from {original.shape[0]} to {cleaned.shape[0]}"
        )
        assert original.shape[1] == len(FEATURE_COLUMNS)

        # No NaN / no Inf.
        assert not np.isnan(cleaned).any(), f"{result.clip_id}: NaN values found"
        assert not np.isinf(cleaned).any(), f"{result.clip_id}: Inf values found"

        # No extreme outliers: every velocity column stays within its
        # configured limit after cleaning.
        for col in VELOCITY_COLUMNS:
            idx = FEATURE_COLUMNS.index(col)
            limit = VELOCITY_LIMITS[col]
            max_abs = np.abs(cleaned[:, idx]).max()
            assert max_abs <= limit + 1e-6, (
                f"{result.clip_id}: {col} has |{max_abs}| exceeding limit {limit} after cleaning"
            )

        # face_detected is a binary column.
        face_detected = cleaned[:, -1]
        assert set(np.unique(face_detected)) <= {0.0, 1.0}, (
            f"{result.clip_id}: face_detected has non-binary values {np.unique(face_detected)}"
        )

        print(f"{result.clip_id}: {original.shape} -> {cleaned.shape}, outliers_fixed={result.outliers_fixed}")

    assert Path(config.FACIAL_CLEAN_FEATURE_MANIFEST_PATH).exists(), "Clean feature manifest was not created"
    assert Path(config.FACIAL_CLEANING_REPORT_PATH).exists(), "Cleaning report was not created"
    assert Path(config.FACIAL_CLEANING_SUMMARY_PATH).exists(), "Cleaning summary was not created"

    print("Phase 6C test passed")


def test_clean_facial_features() -> None:
    run_phase6c_test()


def main() -> None:
    run_phase6c_test()


if __name__ == "__main__":
    main()

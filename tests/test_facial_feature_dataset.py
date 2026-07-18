"""Milestone 2, Phase 5: verify the final feature manifest and dataset
quality report are generated correctly for a small (3-clip) sample.

Run directly for a printed summary:
    python tests/test_facial_feature_dataset.py

Or run under pytest:
    pytest tests/test_facial_feature_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.face_features import FEATURE_COLUMNS
from src.preprocessing.check_facial_feature_dataset import (
    run_quality_check,
    summarize_detection_rate,
    write_report,
)
from src.preprocessing.extract_facial_features import process_landmark_files
from src.preprocessing.extract_facial_landmarks import process_single_video

SAMPLE_SIZE = 3


def _ensure_sample_landmarks() -> list[Path]:
    """Reuses whatever raw landmarks Phase 2 already produced; only runs
    extraction for clips that don't have one yet, so this stays a
    small-sample test rather than a full-dataset run."""
    clips = sorted(config.DATA_CLIPS_DIR.glob("*.mp4"))[:SAMPLE_SIZE]
    landmark_paths = []
    for clip in clips:
        result = process_single_video(clip, output_dir=config.FACIAL_LANDMARKS_DIR, overwrite=False)
        assert result.status in ("success", "skipped"), result.error
        landmark_paths.append(Path(result.output_path))
    return landmark_paths


def run_phase5_test() -> None:
    landmark_paths = _ensure_sample_landmarks()
    print(f"Sample clips: {[p.stem for p in landmark_paths]}")

    feature_results = process_landmark_files(landmark_paths, overwrite=True)
    for result in feature_results:
        assert result.status == "success", f"{result.clip_id}: {result.error}"
        assert result.number_of_features == len(FEATURE_COLUMNS), (
            f"{result.clip_id}: expected {len(FEATURE_COLUMNS)} features, got {result.number_of_features}"
        )
        print(f"{result.clip_id}: feature shape ({result.number_of_frames}, {result.number_of_features})")

    assert Path(config.FACIAL_FEATURE_MANIFEST_PATH).exists(), "Feature manifest was not created"

    quality_results = run_quality_check(config.FACIAL_FEATURE_MANIFEST_PATH)
    write_report(quality_results, config.FACIAL_FEATURE_QUALITY_REPORT_PATH)

    assert Path(config.FACIAL_FEATURE_QUALITY_REPORT_PATH).exists(), "Quality report was not created"
    assert len(quality_results) == len(landmark_paths)

    for row in quality_results:
        assert row.status == "ok", f"{row.clip_id}: issues={row.issues}"
        assert not row.has_nan, f"{row.clip_id}: NaN values found"
        assert not row.is_empty, f"{row.clip_id}: empty feature array"

    stats = summarize_detection_rate(quality_results)
    print(f"Detection rate stats: {stats}")

    print(f"Manifest generated: {config.FACIAL_FEATURE_MANIFEST_PATH}")
    print(f"Validation report generated: {config.FACIAL_FEATURE_QUALITY_REPORT_PATH}")
    print("No corrupted files.")
    print("Phase 5 test passed")


def test_facial_feature_dataset() -> None:
    run_phase5_test()


def main() -> None:
    run_phase5_test()


if __name__ == "__main__":
    main()

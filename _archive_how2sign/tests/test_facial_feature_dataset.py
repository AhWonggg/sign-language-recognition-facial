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
    small-sample test rather than a full-dataset run.

    overwrite=False here is safe against production data: if a clip's
    landmark .npy already exists in config.FACIAL_LANDMARKS_DIR this is a
    read-only lookup (no write happens), and if it doesn't exist yet this
    performs a legitimate one-time extraction rather than overwriting
    anything. This is a read/populate step, not the destructive one - see
    run_phase5_test() below for where isolation actually matters."""
    clips = sorted(config.DATA_CLIPS_DIR.glob("*.mp4"))[:SAMPLE_SIZE]
    landmark_paths = []
    for clip in clips:
        result = process_single_video(clip, output_dir=config.FACIAL_LANDMARKS_DIR, overwrite=False)
        assert result.status in ("success", "skipped"), result.error
        landmark_paths.append(Path(result.output_path))
    return landmark_paths


def run_phase5_test(tmp_path: Path) -> None:
    landmark_paths = _ensure_sample_landmarks()
    print(f"Sample clips: {[p.stem for p in landmark_paths]}")

    # Every write below targets tmp_path, never config.FACIAL_FEATURES_DIR /
    # config.FACIAL_FEATURE_MANIFEST_PATH / config.FACIAL_FEATURE_QUALITY_REPORT_PATH -
    # this test previously called process_landmark_files(..., overwrite=True)
    # with the default (production) manifest_path, which truncated the real
    # 872-row facial_feature_manifest.csv down to 3 rows on every pytest run
    # (Milestone 3 audit, Finding 6). See tests/test_production_data_unchanged.py
    # for the regression guard.
    feature_dir = tmp_path / "features"
    manifest_path = tmp_path / "facial_feature_manifest.csv"
    quality_report_path = tmp_path / "facial_feature_quality_report.csv"

    feature_results = process_landmark_files(
        landmark_paths, output_dir=feature_dir, manifest_path=manifest_path, overwrite=True
    )
    for result in feature_results:
        assert result.status == "success", f"{result.clip_id}: {result.error}"
        assert result.number_of_features == len(FEATURE_COLUMNS), (
            f"{result.clip_id}: expected {len(FEATURE_COLUMNS)} features, got {result.number_of_features}"
        )
        print(f"{result.clip_id}: feature shape ({result.number_of_frames}, {result.number_of_features})")

    assert manifest_path.exists(), "Feature manifest was not created"

    quality_results = run_quality_check(manifest_path)
    write_report(quality_results, quality_report_path)

    assert quality_report_path.exists(), "Quality report was not created"
    assert len(quality_results) == len(landmark_paths)

    for row in quality_results:
        assert row.status == "ok", f"{row.clip_id}: issues={row.issues}"
        assert not row.has_nan, f"{row.clip_id}: NaN values found"
        assert not row.is_empty, f"{row.clip_id}: empty feature array"

    stats = summarize_detection_rate(quality_results)
    print(f"Detection rate stats: {stats}")

    print(f"Manifest generated: {manifest_path}")
    print(f"Validation report generated: {quality_report_path}")
    print("No corrupted files.")
    print("Phase 5 test passed")


def test_facial_feature_dataset(tmp_path) -> None:
    run_phase5_test(tmp_path)


def main() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        run_phase5_test(Path(tmp))


if __name__ == "__main__":
    main()

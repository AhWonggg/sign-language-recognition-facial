"""Milestone 3 audit (Finding 6): regression tests guarding against tests
that corrupt production Milestone 1/2 data.

The actual enforcement mechanism is the session-scoped autouse fixture in
tests/conftest.py, which hashes every protected file before and after the
whole `pytest` session and fails if anything changed. This file adds
concrete, individually-runnable checks for the specific file the audit found
broken (data/metadata/facial_clean_feature_manifest.csv, truncated from 872
rows to 3 by tests/test_clean_facial_features.py before it was fixed to
write into tmp_path).

Run directly for a printed summary, or under pytest:
    pytest tests/test_production_data_integrity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import config
from tests.conftest import PROTECTED_PATHS, _hash_existing

# A regression guard against exactly the failure mode the audit found: this
# file previously held 872 rows and was truncated to 3 by an unisolated test.
MIN_EXPECTED_CLEAN_MANIFEST_ROWS = 100


def test_facial_clean_feature_manifest_matches_files_on_disk():
    manifest = pd.read_csv(config.FACIAL_CLEAN_FEATURE_MANIFEST_PATH)
    npy_count = len(list(config.FACIAL_CLEAN_FEATURES_DIR.glob("*.npy")))

    assert len(manifest) >= MIN_EXPECTED_CLEAN_MANIFEST_ROWS, (
        f"facial_clean_feature_manifest.csv has only {len(manifest)} rows - this is exactly the "
        "failure mode the Milestone 3 audit found (a test truncated it to 3 rows). Re-run "
        "`python -m src.preprocessing.clean_facial_features --all` to regenerate it, then "
        "investigate which test wrote to it directly instead of a tmp_path."
    )
    assert len(manifest) == npy_count, (
        f"facial_clean_feature_manifest.csv has {len(manifest)} rows but {npy_count} .npy files "
        "exist on disk - manifest and feature files have drifted out of sync."
    )
    assert manifest["clip_id"].duplicated().sum() == 0


def test_facial_feature_manifest_matches_files_on_disk():
    manifest = pd.read_csv(config.FACIAL_FEATURE_MANIFEST_PATH)
    npy_count = len(list(config.FACIAL_FEATURES_DIR.glob("*.npy")))
    assert len(manifest) >= MIN_EXPECTED_CLEAN_MANIFEST_ROWS, (
        f"facial_feature_manifest.csv has only {len(manifest)} rows - likely truncated by a test "
        "that wrote to config.FACIAL_FEATURE_MANIFEST_PATH instead of a tmp_path."
    )
    assert len(manifest) == npy_count


def test_all_protected_production_files_exist():
    missing = [str(p) for p in PROTECTED_PATHS if not Path(p).exists()]
    assert not missing, f"Expected production file(s) missing: {missing}"


def test_protected_file_hashes_are_self_consistent():
    """Sanity check on the hashing helper itself: hashing the same
    unmodified file twice must produce the same digest."""
    snapshot_a = _hash_existing(PROTECTED_PATHS)
    snapshot_b = _hash_existing(PROTECTED_PATHS)
    assert snapshot_a == snapshot_b


def run_all() -> None:
    tests = [obj for name, obj in globals().items() if name.startswith("test_") and callable(obj)]
    for test in tests:
        test()
        print(f"  ok: {test.__name__}")
    print(f"All {len(tests)} production-data integrity tests passed")


if __name__ == "__main__":
    run_all()

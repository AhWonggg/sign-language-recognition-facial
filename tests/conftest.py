"""Session-wide regression guard (Milestone 3 audit, Finding 6).

An external review found that tests/test_clean_facial_features.py and
tests/test_facial_feature_dataset.py wrote directly into production paths
(config.FACIAL_CLEAN_FEATURE_MANIFEST_PATH, config.FACIAL_FEATURE_MANIFEST_PATH,
config.FACIAL_FEATURE_QUALITY_REPORT_PATH) with overwrite=True, which
truncated the real ~872-row manifests down to a handful of rows every time
`pytest tests/` ran. Those tests have since been fixed to write into
tmp_path instead (see their docstrings/comments).

This fixture is the backstop: it hashes every protected production file
before the test session starts and again after it ends, and fails loudly if
anything changed - so a *future* test written the same broken way gets
caught immediately by `pytest tests/`, instead of silently corrupting real
data the way the original bug did.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

# Every manifest/report a Milestone 1/2 production script owns. No test may
# ever change these - only running the actual pipeline script should.
PROTECTED_PATHS: list[Path] = [
    config.CLIP_MANIFEST_PATH,
    config.FACIAL_LANDMARK_MANIFEST_PATH,
    config.FACIAL_FEATURE_MANIFEST_PATH,
    config.FACIAL_CLEAN_FEATURE_MANIFEST_PATH,
    config.FACIAL_FEATURE_QUALITY_REPORT_PATH,
    config.FACIAL_CLEANING_REPORT_PATH,
    config.FACIAL_CLEANING_SUMMARY_PATH,
]


def _hash_existing(paths: list[Path]) -> dict[str, str | None]:
    snapshot = {}
    for path in paths:
        path = Path(path)
        snapshot[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    return snapshot


@pytest.fixture(scope="session", autouse=True)
def _protect_production_manifests():
    before = _hash_existing(PROTECTED_PATHS)
    yield
    after = _hash_existing(PROTECTED_PATHS)

    changed = [path for path in before if before[path] != after[path]]
    assert not changed, (
        "The following production manifest(s) changed during the test session - "
        "a test wrote into production data instead of tmp_path (Milestone 3 audit, "
        f"Finding 6): {changed}"
    )

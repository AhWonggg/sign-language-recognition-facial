"""Milestone 3: unit tests for src/preprocessing/split_facial_dataset.py.

Covers reproducibility (same seed -> same assignment), no sample overlap
between splits, and group (video_group_id) leakage prevention - using a
small synthetic manifest rather than the full dataset.

Run directly for a printed summary, or under pytest:
    pytest tests/test_facial_dataset_split.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.preprocessing.split_facial_dataset import assign_splits, verify_no_leakage

LABELS = ["NEGATIVE", "NEUTRAL", "POSITIVE", "QUESTION"]


def _synthetic_manifest(n_groups: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    rows = []
    sample_counter = 0
    for g in range(n_groups):
        n_clips = rng.randint(1, 5)
        for _ in range(n_clips):
            rows.append(
                {
                    "sample_id": f"sample_{sample_counter}",
                    "video_group_id": f"video_{g}",
                    "clean_label": LABELS[rng.randint(0, len(LABELS))],
                    "quality_status": "valid",
                }
            )
            sample_counter += 1
    return pd.DataFrame(rows)


def test_split_is_reproducible_given_same_seed():
    manifest = _synthetic_manifest()
    result_a = assign_splits(manifest, seed=42)
    result_b = assign_splits(manifest, seed=42)
    assert list(result_a["split"]) == list(result_b["split"])


def test_no_sample_overlap_between_splits():
    manifest = _synthetic_manifest()
    result = assign_splits(manifest, seed=42)
    accepted = result[result["split"] != "excluded"]
    assert accepted["sample_id"].duplicated().sum() == 0
    verify_no_leakage(result)  # must not raise


def test_no_group_leakage_across_splits():
    manifest = _synthetic_manifest()
    result = assign_splits(manifest, seed=42)
    accepted = result[result["split"] != "excluded"]
    group_split_counts = accepted.groupby("video_group_id")["split"].nunique()
    assert (group_split_counts == 1).all(), "Every video_group_id group must land entirely in one split"


def test_verify_no_leakage_raises_on_synthetic_violation():
    manifest = _synthetic_manifest(n_groups=10)
    result = assign_splits(manifest, seed=42)
    # Deliberately break the invariant: force two rows of a multi-clip group into different splits.
    broken = result.copy()
    group_sizes = broken.groupby("video_group_id").size()
    same_group = group_sizes[group_sizes >= 2].index[0]
    idx = broken[broken["video_group_id"] == same_group].index
    broken.loc[idx[0], "split"] = "train"
    broken.loc[idx[1], "split"] = "test"
    try:
        verify_no_leakage(broken)
        raised = False
    except AssertionError:
        raised = True
    assert raised, "verify_no_leakage must raise when a group spans multiple splits"


def test_excluded_samples_are_never_assigned_a_split():
    manifest = _synthetic_manifest()
    manifest.loc[manifest.index[:3], "quality_status"] = "excluded"
    result = assign_splits(manifest, seed=42)
    excluded_rows = result.loc[manifest.index[:3]]
    assert (excluded_rows["split"] == "excluded").all()


def test_split_ratios_are_approximately_correct():
    manifest = _synthetic_manifest(n_groups=200, seed=1)
    result = assign_splits(manifest, seed=42)
    accepted = result[result["split"] != "excluded"]
    fractions = accepted["split"].value_counts(normalize=True)
    assert abs(fractions["train"] - 0.70) < 0.07
    assert abs(fractions["validation"] - 0.15) < 0.07
    assert abs(fractions["test"] - 0.15) < 0.07


def test_invalid_ratios_raise():
    manifest = _synthetic_manifest(n_groups=5)
    try:
        assign_splits(manifest, train_ratio=0.5, validation_ratio=0.3, test_ratio=0.3)
        raised = False
    except ValueError:
        raised = True
    assert raised


def run_all() -> None:
    tests = [obj for name, obj in globals().items() if name.startswith("test_") and callable(obj)]
    for test in tests:
        test()
        print(f"  ok: {test.__name__}")
    print(f"All {len(tests)} split tests passed")


if __name__ == "__main__":
    run_all()

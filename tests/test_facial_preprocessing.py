"""Milestone 3: unit tests for src/preprocessing/preprocess_facial_sequences.py.

Covers short-gap interpolation, training-only scaler fitting (no leakage),
scaler save/reload, and padding/mask/tensor-shape correctness - using small
synthetic arrays rather than the full dataset.

Run directly for a printed summary, or under pytest:
    pytest tests/test_facial_preprocessing.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src import config
from src.face_features import CLEAN_FEATURE_COLUMNS, FACE_DETECTED_COLUMN
from src.preprocessing.preprocess_facial_sequences import (
    FacialFeatureScaler,
    choose_target_length,
    fit_scaler,
    interpolate_short_gaps,
    pad_or_truncate,
)

NUM_FEATURES = len(CLEAN_FEATURE_COLUMNS)
_FACE_DETECTED_IDX = CLEAN_FEATURE_COLUMNS.index(FACE_DETECTED_COLUMN)
_BLINK_LEFT_IDX = CLEAN_FEATURE_COLUMNS.index("blink_left")
_BLINK_RIGHT_IDX = CLEAN_FEATURE_COLUMNS.index("blink_right")


def _make_sequence(frames: int, detected_mask: list[int]) -> np.ndarray:
    arr = np.zeros((frames, NUM_FEATURES), dtype=np.float32)
    for i, is_detected in enumerate(detected_mask):
        arr[i, -1] = float(is_detected)
        if is_detected:
            arr[i, 0] = float(i)  # a simple ramp so interpolation is checkable
    return arr


def test_interpolates_short_internal_gap():
    # frames 0,1 detected(vals 0,1); frames 2,3 missing; frame 4 detected(val 4)
    arr = _make_sequence(5, [1, 1, 0, 0, 1])
    arr[4, 0] = 4.0
    result = interpolate_short_gaps(arr, max_gap=5)
    assert result.num_gaps_interpolated == 1
    assert result.frames_interpolated == 2
    # Linear interpolation between 1.0 (frame1) and 4.0 (frame4) at frames 2,3
    assert np.isclose(result.array[2, 0], 1.0 + (4.0 - 1.0) * (1 / 3))
    assert np.isclose(result.array[3, 0], 1.0 + (4.0 - 1.0) * (2 / 3))
    # face_detected must remain 0 for the interpolated frames, untouched.
    assert result.array[2, _FACE_DETECTED_IDX] == 0.0
    assert result.array[3, _FACE_DETECTED_IDX] == 0.0


def test_does_not_interpolate_gap_longer_than_max_gap():
    arr = _make_sequence(10, [1] + [0] * 8 + [1])
    arr[9, 0] = 9.0
    result = interpolate_short_gaps(arr, max_gap=3)
    assert result.frames_interpolated == 0
    assert result.num_gaps_left_uninterpolated == 1
    assert result.longest_uninterpolated_gap == 8
    # Values in the un-interpolated gap must remain exactly what they were (zeros).
    assert np.all(result.array[1:9, 0] == 0.0)


def test_does_not_extrapolate_leading_or_trailing_gaps():
    # Missing at the start (no left neighbor) and at the end (no right neighbor).
    arr = _make_sequence(6, [0, 0, 1, 1, 0, 0])
    result = interpolate_short_gaps(arr, max_gap=5)
    assert result.frames_interpolated == 0
    assert result.num_gaps_left_uninterpolated == 2


def test_interpolation_never_produces_fractional_binary_values():
    """Milestone 3 audit, Finding 5: naive linear interpolation across
    blink_left/blink_right (and face_detected) would produce values like 0.5
    when the neighboring detected frames disagree (one blinking, one not).
    Those three columns must never be interpolated - see config.
    BINARY_FEATURE_COLUMNS and interpolate_short_gaps()'s docstring."""
    arr = _make_sequence(5, [1, 1, 0, 0, 1])
    arr[4, 0] = 4.0
    # Left neighbor (frame 1) not blinking, right neighbor (frame 4) blinking -
    # a naive (left+right)/2-style interpolation would produce 0.5 here.
    arr[1, _BLINK_LEFT_IDX] = 0.0
    arr[4, _BLINK_LEFT_IDX] = 1.0
    arr[1, _BLINK_RIGHT_IDX] = 1.0
    arr[4, _BLINK_RIGHT_IDX] = 0.0

    result = interpolate_short_gaps(arr, max_gap=5)
    assert result.num_gaps_interpolated == 1  # the continuous column (0) was interpolated

    for col in config.BINARY_FEATURE_COLUMNS:
        idx = CLEAN_FEATURE_COLUMNS.index(col)
        values = result.array[:, idx]
        assert set(np.unique(values)) <= {0.0, 1.0}, (
            f"{col} produced a non-binary value after interpolation: {values}"
        )
    # The interpolated-gap frames specifically must be untouched (still 0,
    # their pre-interpolation Milestone-2 zero-fill value), not blended.
    assert result.array[2, _BLINK_LEFT_IDX] == 0.0
    assert result.array[3, _BLINK_LEFT_IDX] == 0.0
    assert result.array[2, _BLINK_RIGHT_IDX] == 0.0
    assert result.array[3, _BLINK_RIGHT_IDX] == 0.0


def test_face_detected_blink_left_blink_right_are_binary_after_full_preprocessing():
    """End-to-end regression check across many random gap configurations:
    after interpolate_short_gaps(), face_detected/blink_left/blink_right
    must always be exactly binary."""
    rng = np.random.RandomState(7)
    for _ in range(20):
        n = rng.randint(10, 60)
        detected = (rng.rand(n) > 0.3).astype(int)
        arr = _make_sequence(n, list(detected))
        arr[:, _BLINK_LEFT_IDX] = rng.randint(0, 2, size=n) * detected
        arr[:, _BLINK_RIGHT_IDX] = rng.randint(0, 2, size=n) * detected
        result = interpolate_short_gaps(arr, max_gap=5)
        for col in config.BINARY_FEATURE_COLUMNS:
            idx = CLEAN_FEATURE_COLUMNS.index(col)
            values = result.array[:, idx]
            assert set(np.unique(values)) <= {0.0, 1.0}


def test_scaler_fits_only_on_detected_frames_and_train_split(tmp_path):
    rng = np.random.RandomState(0)
    detected_vals = rng.normal(loc=5.0, scale=1.0, size=50)
    arr = np.zeros((100, NUM_FEATURES), dtype=np.float32)
    arr[:50, 0] = detected_vals
    arr[:50, -1] = 1.0  # detected
    arr[50:, 0] = 0.0  # missing-face rows, would corrupt the mean if included
    arr[50:, -1] = 0.0

    path = tmp_path / "train_clip.npy"
    np.save(path, arr)
    scaler = fit_scaler([str(path)])

    # Mean of column 0 must reflect only the 50 detected frames (~5.0), not
    # the 50 missing-face zero rows (which would pull it toward ~2.5).
    assert abs(scaler.mean_[0] - detected_vals.mean()) < 1e-4

    # Binary columns must be untouched (mean=0, scale=1) so scaling is a no-op.
    for col in ("blink_left", "blink_right", "face_detected"):
        idx = CLEAN_FEATURE_COLUMNS.index(col)
        assert scaler.mean_[idx] == 0.0
        assert scaler.scale_[idx] == 1.0


def test_scaler_protects_against_zero_std(tmp_path):
    arr = np.zeros((20, NUM_FEATURES), dtype=np.float32)
    arr[:, -1] = 1.0
    arr[:, 0] = 3.0  # constant column -> std == 0

    path = tmp_path / "dummy.npy"
    np.save(path, arr)
    scaler = fit_scaler([str(path)])

    assert scaler.scale_[0] == 1.0  # not 0 -> no division by zero
    transformed = scaler.transform(arr)
    assert not np.isnan(transformed).any()
    assert not np.isinf(transformed).any()


def test_scaler_save_and_reload_round_trip(tmp_path):
    mean_ = np.arange(NUM_FEATURES, dtype=np.float64)
    scale_ = np.ones(NUM_FEATURES, dtype=np.float64) * 2.0
    scaler = FacialFeatureScaler(CLEAN_FEATURE_COLUMNS, mean_, scale_)

    pkl_path = tmp_path / "scaler.pkl"
    json_path = tmp_path / "scaler_params.json"
    scaler.save(pkl_path, json_path)

    reloaded = FacialFeatureScaler.load(pkl_path)
    assert np.allclose(reloaded.mean_, scaler.mean_)
    assert np.allclose(reloaded.scale_, scaler.scale_)
    assert reloaded.feature_columns == scaler.feature_columns

    sample = np.ones((3, NUM_FEATURES), dtype=np.float32) * 5.0
    assert np.allclose(scaler.transform(sample), reloaded.transform(sample))


def test_pad_short_sequence():
    arr = np.ones((5, NUM_FEATURES), dtype=np.float32)
    padded, mask, length = pad_or_truncate(arr, target_len=10)
    assert padded.shape == (10, NUM_FEATURES)
    assert mask.shape == (10,)
    assert length == 5
    assert np.all(mask[:5] == 1.0)
    assert np.all(mask[5:] == 0.0)
    assert np.all(padded[5:] == 0.0)
    assert np.allclose(padded[:5], arr)


def test_truncate_long_sequence():
    arr = np.arange(20 * NUM_FEATURES, dtype=np.float32).reshape(20, NUM_FEATURES)
    padded, mask, length = pad_or_truncate(arr, target_len=10)
    assert padded.shape == (10, NUM_FEATURES)
    assert length == 10
    assert np.all(mask == 1.0)  # fully real, no padding
    assert np.allclose(padded, arr[:10])  # contiguous prefix kept, not sampled


def test_choose_target_length_rounds_up_and_guarantees_coverage():
    """Milestone 3 audit, Finding 4: rounding to the NEAREST 10 can land
    below the requested percentile (e.g. an actual p95 of 161 rounds to 160,
    covering only ~94.75% of training clips, not >=95%). choose_target_length
    must round UP instead, so the chosen target always covers at least the
    requested percentile."""
    rng = np.random.RandomState(0)
    lengths = rng.randint(10, 400, size=609)  # matches the real training-split sample size
    percentile = 95
    raw = np.percentile(lengths, percentile)

    target = choose_target_length(lengths, percentile=percentile)

    assert target >= raw, "target length must never fall below the raw percentile value"
    assert target % 10 == 0
    coverage = float(np.mean(lengths <= target))
    assert coverage >= percentile / 100, f"target length {target} only covers {coverage:.2%}, not >={percentile}%"


def test_choose_target_length_matches_documented_dataset_case():
    """Reproduces the exact case the audit flagged: p95 == 161.0 must
    produce a target of 170 (ceiling to the next 10), not 160."""
    lengths = np.full(609, 10.0)
    lengths[577:609] = 161.0  # indices straddling np.percentile's p95 interpolation point all equal 161
    assert np.percentile(lengths, 95) == 161.0
    target = choose_target_length(lengths, percentile=95)
    assert target == 170
    coverage = float(np.mean(lengths <= target))
    assert coverage >= 0.95


def run_all() -> None:
    import inspect
    import tempfile

    tests = [obj for name, obj in globals().items() if name.startswith("test_") and callable(obj)]
    for test in tests:
        sig = inspect.signature(test)
        if "tmp_path" in sig.parameters:
            with tempfile.TemporaryDirectory() as tmp:
                test(Path(tmp))
        else:
            test()
        print(f"  ok: {test.__name__}")
    print(f"All {len(tests)} preprocessing tests passed")


if __name__ == "__main__":
    run_all()

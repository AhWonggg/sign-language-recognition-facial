"""Milestone 3, Phases 8-10: missing-frame handling, leakage-free feature
normalization, and temporal sequence-length normalization - the final step
that produces ML-ready arrays for training.

Phase 8 - missing-frame strategy (documented choice among the alternatives
the milestone brief lists: keep zeros / forward-fill / backward-fill / linear
interpolation / sequence-level exclusion):
  Linear interpolation is applied ONLY to internal face_detected=0 gaps of at
  most config.MAX_INTERPOLATION_GAP frames that have a real detection on both
  sides, and ONLY to the continuous feature columns. Leading/trailing missing
  runs (no valid frame on one side) are left untouched rather than
  extrapolated - there is no principled value to invent for "before the
  first detection" or "after the last one". Long internal gaps (>
  MAX_INTERPOLATION_GAP) are also left untouched, since interpolating across
  a large gap fabricates a movement trajectory the model has no evidence
  for. config.BINARY_FEATURE_COLUMNS (`blink_left`, `blink_right`,
  `face_detected`) are NEVER interpolated, in either the gap or elsewhere:
  linearly blending two binary values produces a fractional result (e.g.
  0.5) that isn't a valid blink/detection state, so those three columns are
  always exactly 0 or 1 after this step (see `interpolate_short_gaps()` and
  the binary-domain regression tests in tests/test_facial_preprocessing.py).
  `face_detected` also still marks exactly which frames were and weren't
  real detections, even after their *other* columns' continuous values have
  been filled in for short gaps. Sequence-level exclusion is not used here
  as a blanket rule; Phase 3 already excludes the two samples whose
  detection is both critically low and too sparse to be useful
  (critical_detection_quality).

Phase 9 - feature scaling: a custom FacialFeatureScaler (mean_/scale_ per
column, pickled) is fit ONLY on the training split's frames where
face_detected == 1 (never on missing-face zero rows, and never on
validation/test data - see fit_scaler()). blink_left/blink_right/face_detected
are binary and are passed through unscaled (mean_=0, scale_=1 for those
columns, so the same elementwise transform works uniformly across all 20
columns without special-casing at transform time).

Phase 10 - sequence-length normalization: pad-and-mask (config.
SEQUENCE_NORMALIZATION_METHOD). Target length = the configured percentile of
the TRAINING split's sequence-length distribution (never the full dataset,
to avoid leaking val/test length information into a modelling decision),
rounded UP to the nearest 10 frames (ceiling, not nearest - see
choose_target_length()) so the target length always covers AT LEAST that
percentile of training clips rather than approximately covering it. Short
sequences are zero-padded at the end; long sequences are truncated (not
extrapolated or sampled) to that
length, preserving temporal contiguity. A separate boolean `mask` (real vs
padded timestep) is exported alongside - this is NOT the same concept as the
`face_detected` feature column (which flags detection quality *within* a
real timestep); face_detected remains inside the feature vector at index 19.

Input:  data/metadata/facial_dataset_manifest.csv (split column populated -
        run build/validate/prepare_labels/split scripts first)
        data/features/facial_clean/*.npy
Output: data/processed/facial_sequences/<sample_id>.npy (Phase 8 result)
        data/metadata/facial_preprocessing_manifest.csv
        models/preprocessing/facial_feature_scaler.pkl
        models/preprocessing/facial_feature_scaler_parameters.json
        data/metadata/facial_feature_order.json
        reports/preprocessing/sequence_length_report.txt
        data/processed/milestone3/{train,validation,test}/{features,labels,masks,lengths}.npy

Usage:
    python -m src.preprocessing.preprocess_facial_sequences
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.face_features import CLEAN_FEATURE_COLUMNS, FACE_DETECTED_COLUMN
from src.preprocessing.build_facial_dataset import load_master_manifest

_FACE_DETECTED_IDX = CLEAN_FEATURE_COLUMNS.index(FACE_DETECTED_COLUMN)
_BINARY_INDICES = [CLEAN_FEATURE_COLUMNS.index(c) for c in config.BINARY_FEATURE_COLUMNS]
_CONTINUOUS_INDICES = [i for i in range(len(CLEAN_FEATURE_COLUMNS)) if i not in _BINARY_INDICES]

PREPROCESSING_MANIFEST_COLUMNS = [
    "sample_id",
    "split",
    "original_frames",
    "frames_interpolated",
    "num_gaps_interpolated",
    "num_gaps_left_uninterpolated",
    "longest_uninterpolated_gap",
    "processed_path",
]


# --- Phase 8: missing-frame interpolation -----------------------------------


@dataclass
class InterpolationResult:
    array: np.ndarray
    frames_interpolated: int
    num_gaps_interpolated: int
    num_gaps_left_uninterpolated: int
    longest_uninterpolated_gap: int


def interpolate_short_gaps(features: np.ndarray, max_gap: int = config.MAX_INTERPOLATION_GAP) -> InterpolationResult:
    """Fills internal face_detected=0 runs of length <= max_gap via linear
    interpolation - but ONLY across the continuous feature columns.

    config.BINARY_FEATURE_COLUMNS (blink_left, blink_right, face_detected)
    are NEVER interpolated: linearly blending two binary values produces a
    fractional result (e.g. 0.5) that violates the {0, 1} domain those
    columns are defined over, and face_detected in particular must keep
    marking exactly which frames were real detections. Those columns are
    simply left at whatever value they already had going into this
    function (0 for an undetected frame, per Milestone 2's zero-fill).

    Runs missing a valid frame on either side (leading/trailing) or longer
    than max_gap are left untouched and counted separately."""
    out = features.copy()
    detected = out[:, _FACE_DETECTED_IDX] > 0.5
    n = len(detected)

    frames_interpolated = 0
    num_gaps_interpolated = 0
    num_gaps_left = 0
    longest_left_gap = 0

    i = 0
    while i < n:
        if detected[i]:
            i += 1
            continue
        j = i
        while j < n and not detected[j]:
            j += 1
        gap_len = j - i
        has_left = i > 0 and detected[i - 1]
        has_right = j < n and detected[j]

        if has_left and has_right and gap_len <= max_gap:
            left_vals = out[i - 1, _CONTINUOUS_INDICES]
            right_vals = out[j, _CONTINUOUS_INDICES]
            for k in range(gap_len):
                t = (k + 1) / (gap_len + 1)
                out[i + k, _CONTINUOUS_INDICES] = left_vals * (1 - t) + right_vals * t
            # Binary columns (blink_left, blink_right, face_detected) are
            # intentionally left untouched above - see docstring.
            frames_interpolated += gap_len
            num_gaps_interpolated += 1
        else:
            num_gaps_left += 1
            longest_left_gap = max(longest_left_gap, gap_len)
        i = j

    return InterpolationResult(
        array=out.astype(np.float32),
        frames_interpolated=frames_interpolated,
        num_gaps_interpolated=num_gaps_interpolated,
        num_gaps_left_uninterpolated=num_gaps_left,
        longest_uninterpolated_gap=longest_left_gap,
    )


def run_phase8(manifest: pd.DataFrame, output_dir: Path = config.DATA_PROCESSED_FACIAL_SEQUENCES_DIR) -> pd.DataFrame:
    accepted = manifest[manifest["split"] != "excluded"].copy()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for _, r in accepted.iterrows():
        arr = np.load(r["feature_path"])
        result = interpolate_short_gaps(arr)
        out_path = output_dir / f"{r['sample_id']}.npy"
        np.save(out_path, result.array)
        rows.append(
            {
                "sample_id": r["sample_id"],
                "split": r["split"],
                "original_frames": int(arr.shape[0]),
                "frames_interpolated": result.frames_interpolated,
                "num_gaps_interpolated": result.num_gaps_interpolated,
                "num_gaps_left_uninterpolated": result.num_gaps_left_uninterpolated,
                "longest_uninterpolated_gap": result.longest_uninterpolated_gap,
                "processed_path": str(out_path),
            }
        )
    return pd.DataFrame(rows, columns=PREPROCESSING_MANIFEST_COLUMNS)


# --- Phase 9: feature scaling -------------------------------------------------


class FacialFeatureScaler:
    """Per-column (x - mean_) / scale_. Binary columns (config.
    BINARY_FEATURE_COLUMNS) get mean_=0, scale_=1 baked in at fit time, so
    transform() is a single uniform elementwise op with no per-column
    branching - and is exactly its own inverse-safe round trip."""

    def __init__(self, feature_columns: list[str], mean_: np.ndarray, scale_: np.ndarray):
        self.feature_columns = list(feature_columns)
        self.mean_ = np.asarray(mean_, dtype=np.float64)
        self.scale_ = np.asarray(scale_, dtype=np.float64)

    def transform(self, arr: np.ndarray) -> np.ndarray:
        return ((arr - self.mean_) / self.scale_).astype(np.float32)

    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        return (arr * self.scale_ + self.mean_).astype(np.float32)

    def save(self, pkl_path: Path, json_path: Path) -> None:
        pkl_path, json_path = Path(pkl_path), Path(json_path)
        pkl_path.parent.mkdir(parents=True, exist_ok=True)
        with pkl_path.open("wb") as f:
            pickle.dump(self, f)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(
                {
                    "feature_columns": self.feature_columns,
                    "mean_": self.mean_.tolist(),
                    "scale_": self.scale_.tolist(),
                    "binary_columns": config.BINARY_FEATURE_COLUMNS,
                    "fitted_on": "train split only, face_detected == 1 frames",
                    "method": config.FEATURE_SCALING_METHOD,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, pkl_path: Path) -> "FacialFeatureScaler":
        with Path(pkl_path).open("rb") as f:
            return pickle.load(f)


def fit_scaler(train_paths: list[str]) -> FacialFeatureScaler:
    """Fits mean_/scale_ using ONLY frames with face_detected == 1 from the
    training split - never validation/test, and never missing-face zero
    rows, which would otherwise pull the mean toward zero and distort every
    other feature's scale."""
    stacked = []
    for path in train_paths:
        arr = np.load(path)
        mask = arr[:, _FACE_DETECTED_IDX] > 0.5
        if mask.any():
            stacked.append(arr[mask])
    if not stacked:
        raise ValueError("No detected frames found in the training split - cannot fit a scaler.")
    data = np.concatenate(stacked, axis=0)

    mean_ = data.mean(axis=0)
    scale_ = data.std(axis=0)
    scale_[scale_ == 0] = 1.0  # protect against zero std (constant column)

    for idx in _BINARY_INDICES:
        mean_[idx] = 0.0
        scale_[idx] = 1.0

    return FacialFeatureScaler(CLEAN_FEATURE_COLUMNS, mean_, scale_)


# --- Phase 10: sequence-length normalization ----------------------------------


def compute_sequence_length_stats(lengths: np.ndarray) -> dict:
    return {
        "count": int(len(lengths)),
        "min": int(np.min(lengths)),
        "max": int(np.max(lengths)),
        "mean": float(np.mean(lengths)),
        "median": float(np.median(lengths)),
        "std": float(np.std(lengths)),
        "p75": float(np.percentile(lengths, 75)),
        "p90": float(np.percentile(lengths, 90)),
        "p95": float(np.percentile(lengths, 95)),
        "p99": float(np.percentile(lengths, 99)),
    }


def choose_target_length(train_lengths: np.ndarray, percentile: int = config.SEQUENCE_LENGTH_PERCENTILE) -> int:
    """Rounds UP to the nearest 10 frames (never down), so the target length
    is always >= the requested percentile of the training distribution -
    e.g. p95=161.0 rounds up to 170, not down to 160. Rounding to the
    nearest 10 instead of always up would occasionally land below the
    percentile it's supposed to represent (161 -> 160 covers only ~94.75%
    of training clips, not >=95%) - see the Milestone 3 audit report,
    Finding 4, for the coverage figures that motivated always-ceiling here."""
    if config.TARGET_SEQUENCE_LENGTH is not None:
        return int(config.TARGET_SEQUENCE_LENGTH)
    raw = np.percentile(train_lengths, percentile)
    return int(max(10, math.ceil(raw / 10.0) * 10))


def pad_or_truncate(arr: np.ndarray, target_len: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Returns (padded_features (target_len, F), mask (target_len,), effective_length)."""
    n = arr.shape[0]
    num_features = arr.shape[1]
    effective_length = min(n, target_len)

    out = np.zeros((target_len, num_features), dtype=np.float32)
    mask = np.zeros((target_len,), dtype=np.float32)
    out[:effective_length] = arr[:effective_length]
    mask[:effective_length] = 1.0
    return out, mask, effective_length


def build_split_arrays(
    manifest: pd.DataFrame,
    preprocessing_manifest: pd.DataFrame,
    split: str,
    scaler: FacialFeatureScaler,
    target_len: int,
) -> dict[str, np.ndarray]:
    subset = manifest[manifest["split"] == split].merge(
        preprocessing_manifest[["sample_id", "processed_path"]], on="sample_id", how="inner"
    )
    features_list, masks_list, lengths_list, labels_list = [], [], [], []
    for _, r in subset.iterrows():
        arr = np.load(r["processed_path"])
        scaled = scaler.transform(arr)
        padded, mask, length = pad_or_truncate(scaled, target_len)
        features_list.append(padded)
        masks_list.append(mask)
        lengths_list.append(length)
        labels_list.append(int(r["encoded_label"]))

    return {
        "features": np.stack(features_list, axis=0).astype(np.float32),
        "masks": np.stack(masks_list, axis=0).astype(np.float32),
        "lengths": np.asarray(lengths_list, dtype=np.int64),
        "labels": np.asarray(labels_list, dtype=np.int64),
    }


def save_split_arrays(arrays: dict[str, np.ndarray], split: str, base_dir: Path = config.DATA_PROCESSED_MILESTONE3_DIR) -> None:
    split_dir = Path(base_dir) / split
    split_dir.mkdir(parents=True, exist_ok=True)
    np.save(split_dir / "features.npy", arrays["features"])
    np.save(split_dir / "labels.npy", arrays["labels"])
    np.save(split_dir / "masks.npy", arrays["masks"])
    np.save(split_dir / "lengths.npy", arrays["lengths"])


def write_sequence_length_report(train_stats: dict, target_len: int, train_lengths: np.ndarray, path: Path) -> None:
    actual_coverage = float(np.mean(train_lengths <= target_len))
    lines = []
    lines.append("=== Sequence-Length Normalization Report (Phase 10) ===")
    lines.append(f"Generated: {datetime.datetime.now().isoformat(timespec='seconds')}")
    lines.append("")
    lines.append("Distribution computed from the TRAINING split only (avoids leaking val/test length info):")
    for k, v in train_stats.items():
        lines.append(f"  {k}: {v}")
    lines.append("")
    lines.append(
        f"Target sequence length: {target_len} frames "
        f"(p{config.SEQUENCE_LENGTH_PERCENTILE} of train lengths = {train_stats['p95']:.1f}, "
        "rounded UP to the nearest 10 - see choose_target_length())."
    )
    lines.append(
        f"Actual coverage at this target length: {actual_coverage:.2%} of training clips have "
        f"<= {target_len} frames (i.e. are NOT truncated). Rounding up rather than to the "
        f"nearest 10 guarantees this is >= the requested p{config.SEQUENCE_LENGTH_PERCENTILE} - "
        "it is reported exactly here rather than approximated in prose (Milestone 3 audit, Finding 4)."
    )
    lines.append(
        "Strategy: pad_and_mask (config.SEQUENCE_NORMALIZATION_METHOD) - short sequences are "
        "zero-padded at the end; sequences longer than the target are truncated (temporal "
        "contiguity preserved, no frames skipped/sampled). A boolean mask array records which "
        "timesteps are real vs padded, separate from the face_detected feature column."
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def save_feature_order(path: Path = config.FACIAL_FEATURE_ORDER_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "feature_columns": CLEAN_FEATURE_COLUMNS,
                "face_detected_index": _FACE_DETECTED_IDX,
                "note": (
                    "face_detected remains INSIDE the feature vector at this index - it is not "
                    "exported as a separate array. The separate `masks.npy` array exported by "
                    "preprocess_facial_sequences.py is a distinct concept: it marks real vs "
                    "zero-padded TIMESTEPS after sequence-length normalization, not per-frame "
                    "detection quality."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess, normalize, and pad Milestone 3 facial sequences")
    parser.add_argument("--manifest", default=str(config.FACIAL_DATASET_MANIFEST_PATH))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = load_master_manifest(Path(args.manifest))
    if (manifest["split"] == "unassigned").any():
        raise SystemExit(
            "Master manifest has unassigned splits - run split_facial_dataset.py before this script."
        )

    print("Phase 8: interpolating short missing-face gaps...")
    preprocessing_manifest = run_phase8(manifest)
    preprocessing_manifest.to_csv(config.FACIAL_PREPROCESSING_MANIFEST_PATH, index=False)
    total_interp = preprocessing_manifest["frames_interpolated"].sum()
    print(f"  {total_interp} frames interpolated across {len(preprocessing_manifest)} samples")

    print("Phase 9: fitting feature scaler on the training split only...")
    train_paths = preprocessing_manifest.loc[preprocessing_manifest["split"] == "train", "processed_path"].tolist()
    scaler = fit_scaler(train_paths)
    scaler.save(config.FACIAL_FEATURE_SCALER_PATH, config.FACIAL_FEATURE_SCALER_PARAMS_PATH)
    save_feature_order()
    print(f"  Scaler fit on {len(train_paths)} training samples' detected frames")

    print("Phase 10: choosing target sequence length from the training split...")
    train_lengths = preprocessing_manifest.loc[preprocessing_manifest["split"] == "train", "original_frames"].to_numpy()
    train_stats = compute_sequence_length_stats(train_lengths)
    target_len = choose_target_length(train_lengths)
    write_sequence_length_report(
        train_stats, target_len, train_lengths, config.PREPROCESSING_REPORTS_DIR / "sequence_length_report.txt"
    )
    actual_coverage = float(np.mean(train_lengths <= target_len))
    print(
        f"  Target sequence length: {target_len} frames (train p{config.SEQUENCE_LENGTH_PERCENTILE}="
        f"{train_stats['p95']:.1f}, actual coverage={actual_coverage:.2%})"
    )

    for split in ("train", "validation", "test"):
        arrays = build_split_arrays(manifest, preprocessing_manifest, split, scaler, target_len)
        save_split_arrays(arrays, split)
        print(
            f"  {split}: features={arrays['features'].shape} labels={arrays['labels'].shape} "
            f"masks={arrays['masks'].shape} lengths={arrays['lengths'].shape}"
        )

    print(f"Preprocessing manifest saved to {config.FACIAL_PREPROCESSING_MANIFEST_PATH}")
    print(f"Scaler saved to {config.FACIAL_FEATURE_SCALER_PATH}")
    print(f"Feature order saved to {config.FACIAL_FEATURE_ORDER_PATH}")
    print(f"ML arrays saved under {config.DATA_PROCESSED_MILESTONE3_DIR}")


if __name__ == "__main__":
    main()

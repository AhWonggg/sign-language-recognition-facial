"""Milestone 3, Phase 3: validates every cleaned facial feature file
(data/features/facial_clean/*.npy) against the master manifest and
classifies each sample as valid / warning / excluded.

Checks performed per sample (see module-level CHECK constants):
  1.  file loads without error
  2.  array is 2-D
  3.  second dimension == len(CLEAN_FEATURE_COLUMNS) (20)
  4.  at least one frame
  5.  no NaN
  6.  no Inf
  7.  numeric dtype
  8.  face_detected column only contains {0, 1} (or safely-roundable values)
  9.  sequence is not entirely zero
  10. frame count agrees with the master manifest's number_of_frames
  11. continuous feature values stay within config.FEATURE_VALUE_BOUNDS
  12. no duplicate sample_id in the manifest (checked once, globally)

Classification rules (documented, configurable via src/config.py):
  - excluded: unreadable / wrong ndim / wrong feature dimension / empty
    sequence / NaN / Inf / non-numeric dtype / non-binary face_detected /
    frame-count mismatch / duplicate sample_id / OR detection_rate below
    config.CRITICAL_DETECTION_RATE *and* fewer than
    config.MIN_USABLE_DETECTED_FRAMES real detections (a low detection rate
    alone never excludes a sample - see write_summary()).
  - warning: passes every hard check but detection_rate < config.MIN_DETECTION_RATE,
    or has an out-of-bounds continuous value (soft check, already-clipped
    velocities aside).
  - valid: passes every check with an acceptable detection rate.

Input:  data/metadata/facial_dataset_manifest.csv (from build_facial_dataset.py)
        data/features/facial_clean/*.npy
Output: reports/preprocessing/milestone3_validation_report.csv (one row per sample)
        reports/preprocessing/milestone3_validation_summary.txt
        data/metadata/excluded_samples.csv
        data/metadata/facial_dataset_manifest.csv is rewritten in place with
        quality_status/exclusion_reason filled in (still the one
        authoritative Milestone 3 manifest).

Usage:
    python -m src.preprocessing.validate_facial_dataset
"""

from __future__ import annotations

import argparse
import datetime
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.face_features import CLEAN_FEATURE_COLUMNS, FACE_DETECTED_COLUMN
from src.preprocessing.build_facial_dataset import load_master_manifest, save_master_manifest

STATUS_VALID = "valid"
STATUS_WARNING = "warning"
STATUS_EXCLUDED = "excluded"

_NUM_FEATURES = len(CLEAN_FEATURE_COLUMNS)
_FACE_DETECTED_IDX = CLEAN_FEATURE_COLUMNS.index(FACE_DETECTED_COLUMN)
_BOUND_INDICES = {
    col: CLEAN_FEATURE_COLUMNS.index(col) for col in config.FEATURE_VALUE_BOUNDS if col in CLEAN_FEATURE_COLUMNS
}

REPORT_COLUMNS = [
    "sample_id",
    "clip_id",
    "loadable",
    "ndim_ok",
    "feature_dim_ok",
    "has_frames",
    "has_nan",
    "has_inf",
    "dtype_numeric",
    "face_detected_binary_ok",
    "not_all_zero",
    "frame_count_matches_metadata",
    "values_within_bounds",
    "out_of_bounds_columns",
    "unique_sample_id",
    "detection_rate",
    "num_frames",
    "classification",
    "issues",
]


@dataclass
class ValidationRow:
    sample_id: str
    clip_id: str
    loadable: bool = False
    ndim_ok: bool = False
    feature_dim_ok: bool = False
    has_frames: bool = False
    has_nan: bool = False
    has_inf: bool = False
    dtype_numeric: bool = False
    face_detected_binary_ok: bool = False
    not_all_zero: bool = False
    frame_count_matches_metadata: bool = False
    values_within_bounds: bool = True
    out_of_bounds_columns: list[str] = field(default_factory=list)
    unique_sample_id: bool = True
    detection_rate: float = -1.0
    num_frames: int = 0
    issues: list[str] = field(default_factory=list)

    @property
    def classification(self) -> str:
        hard_failures = (
            not self.loadable
            or not self.ndim_ok
            or not self.feature_dim_ok
            or not self.has_frames
            or self.has_nan
            or self.has_inf
            or not self.dtype_numeric
            or not self.face_detected_binary_ok
            or not self.not_all_zero
            or not self.frame_count_matches_metadata
            or not self.unique_sample_id
        )
        if hard_failures:
            return STATUS_EXCLUDED
        if "critical_detection_quality" in self.issues:
            return STATUS_EXCLUDED
        if self.detection_rate >= 0 and self.detection_rate < config.MIN_DETECTION_RATE:
            return STATUS_WARNING
        if not self.values_within_bounds:
            return STATUS_WARNING
        return STATUS_VALID


def _binary_ok(face_detected_col: np.ndarray) -> bool:
    """Values must be exactly 0/1, or safely round to 0/1 within 1e-6 (e.g.
    float rounding noise) - never silently coerced beyond that tolerance."""
    rounded = np.round(face_detected_col)
    if not np.all(np.isclose(face_detected_col, rounded, atol=1e-6)):
        return False
    return bool(np.all(np.isin(rounded, [0.0, 1.0])))


def validate_sample(sample_id: str, clip_id: str, feature_path: str, manifest_num_frames: int, detection_rate: float) -> ValidationRow:
    row = ValidationRow(sample_id=sample_id, clip_id=clip_id, detection_rate=detection_rate)
    path = Path(feature_path)

    if not path.exists():
        row.issues.append("file_missing")
        return row

    try:
        arr = np.load(path)
    except Exception as exc:
        row.issues.append(f"unreadable:{exc}")
        return row
    row.loadable = True

    if arr.ndim != 2:
        row.issues.append(f"wrong_ndim:{arr.ndim}")
        return row
    row.ndim_ok = True
    row.num_frames = int(arr.shape[0])

    if arr.shape[1] != _NUM_FEATURES:
        row.issues.append(f"feature_dim_mismatch:expected_{_NUM_FEATURES}_got_{arr.shape[1]}")
        return row
    row.feature_dim_ok = True

    row.has_frames = arr.shape[0] >= 1
    if not row.has_frames:
        row.issues.append("empty_sequence")
        return row

    if not np.issubdtype(arr.dtype, np.number):
        row.issues.append(f"non_numeric_dtype:{arr.dtype}")
        return row
    row.dtype_numeric = True

    row.has_nan = bool(np.isnan(arr).any())
    if row.has_nan:
        row.issues.append("nan_values")

    row.has_inf = bool(np.isinf(arr).any())
    if row.has_inf:
        row.issues.append("inf_values")

    row.not_all_zero = bool(np.any(arr != 0))
    if not row.not_all_zero:
        row.issues.append("all_zero_sequence")

    row.face_detected_binary_ok = _binary_ok(arr[:, _FACE_DETECTED_IDX])
    if not row.face_detected_binary_ok:
        row.issues.append("face_detected_not_binary")

    row.frame_count_matches_metadata = int(arr.shape[0]) == int(manifest_num_frames)
    if not row.frame_count_matches_metadata:
        row.issues.append(f"frame_count_mismatch:manifest_{manifest_num_frames}_actual_{arr.shape[0]}")

    out_of_bounds = []
    for col, idx in _BOUND_INDICES.items():
        lo, hi = config.FEATURE_VALUE_BOUNDS[col]
        column = arr[:, idx]
        if np.any((column < lo) | (column > hi)):
            out_of_bounds.append(col)
    row.out_of_bounds_columns = out_of_bounds
    row.values_within_bounds = not out_of_bounds
    if out_of_bounds:
        row.issues.append(f"out_of_bounds:{','.join(out_of_bounds)}")

    if row.detection_rate >= 0 and row.detection_rate < config.CRITICAL_DETECTION_RATE:
        detected_frames = int(round(row.detection_rate * row.num_frames)) if row.num_frames else 0
        # Recompute from the actual face_detected column rather than trusting
        # the manifest's frame count, in case of drift.
        detected_frames = int(arr[:, _FACE_DETECTED_IDX].sum())
        if detected_frames < config.MIN_USABLE_DETECTED_FRAMES:
            row.issues.append("critical_detection_quality")

    return row


def run_validation(manifest: pd.DataFrame) -> list[ValidationRow]:
    dup_mask = manifest["sample_id"].duplicated(keep="first")
    dup_ids = set(manifest.loc[dup_mask, "sample_id"])

    results = []
    for _, r in manifest.iterrows():
        result = validate_sample(
            sample_id=r["sample_id"],
            clip_id=r["clip_id"],
            feature_path=r["feature_path"],
            manifest_num_frames=r["number_of_frames"],
            detection_rate=float(r["detection_rate"]) if pd.notna(r["detection_rate"]) else -1.0,
        )
        if r["sample_id"] in dup_ids:
            result.unique_sample_id = False
            result.issues.append("duplicate_sample_id")
        results.append(result)
    return results


def write_report(results: list[ValidationRow], report_path: Path) -> None:
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in results:
        rows.append(
            {
                "sample_id": r.sample_id,
                "clip_id": r.clip_id,
                "loadable": r.loadable,
                "ndim_ok": r.ndim_ok,
                "feature_dim_ok": r.feature_dim_ok,
                "has_frames": r.has_frames,
                "has_nan": r.has_nan,
                "has_inf": r.has_inf,
                "dtype_numeric": r.dtype_numeric,
                "face_detected_binary_ok": r.face_detected_binary_ok,
                "not_all_zero": r.not_all_zero,
                "frame_count_matches_metadata": r.frame_count_matches_metadata,
                "values_within_bounds": r.values_within_bounds,
                "out_of_bounds_columns": ";".join(r.out_of_bounds_columns),
                "unique_sample_id": r.unique_sample_id,
                "detection_rate": r.detection_rate,
                "num_frames": r.num_frames,
                "classification": r.classification,
                "issues": ";".join(r.issues),
            }
        )
    pd.DataFrame(rows, columns=REPORT_COLUMNS).to_csv(report_path, index=False)


def write_excluded_samples(results: list[ValidationRow], path: Path) -> pd.DataFrame:
    excluded = [r for r in results if r.classification == STATUS_EXCLUDED]
    rows = [
        {
            "sample_id": r.sample_id,
            "clip_id": r.clip_id,
            "exclusion_reason": ";".join(r.issues) if r.issues else "unspecified",
            "detection_rate": r.detection_rate,
            "num_frames": r.num_frames,
        }
        for r in excluded
    ]
    df = pd.DataFrame(rows, columns=["sample_id", "clip_id", "exclusion_reason", "detection_rate", "num_frames"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def update_master_manifest(manifest: pd.DataFrame, results: list[ValidationRow]) -> pd.DataFrame:
    status_by_id = {r.sample_id: r.classification for r in results}
    reason_by_id = {r.sample_id: ";".join(r.issues) for r in results}
    manifest = manifest.copy()
    manifest["quality_status"] = manifest["sample_id"].map(status_by_id)
    manifest["exclusion_reason"] = manifest["sample_id"].map(
        lambda sid: reason_by_id.get(sid, "") if status_by_id.get(sid) == STATUS_EXCLUDED else ""
    )
    return manifest


def write_summary(results: list[ValidationRow], summary_path: Path) -> None:
    total = len(results)
    valid = [r for r in results if r.classification == STATUS_VALID]
    warning = [r for r in results if r.classification == STATUS_WARNING]
    excluded = [r for r in results if r.classification == STATUS_EXCLUDED]

    lines: list[str] = []
    lines.append("=== Milestone 3 Feature Validation Summary (Phase 3) ===")
    lines.append(f"Generated: {datetime.datetime.now().isoformat(timespec='seconds')}")
    lines.append("")
    lines.append(f"Total samples checked: {total}")
    lines.append(f"  valid:    {len(valid)} ({len(valid) / total:.1%})")
    lines.append(f"  warning:  {len(warning)} ({len(warning) / total:.1%})")
    lines.append(f"  excluded: {len(excluded)} ({len(excluded) / total:.1%})")
    lines.append("")
    lines.append("--- Exclusion rule ---")
    lines.append(
        f"A sample is excluded for low detection quality only when BOTH "
        f"detection_rate < {config.CRITICAL_DETECTION_RATE:.0%} AND fewer than "
        f"{config.MIN_USABLE_DETECTED_FRAMES} real detected frames remain. "
        "Detection rate alone never triggers exclusion - see write_summary() docstring."
    )
    lines.append(
        f"A sample is a 'warning' (usable but flagged) when detection_rate < "
        f"{config.MIN_DETECTION_RATE:.0%}, or a continuous feature exceeds its configured "
        "physiological bound, without any hard-corruption failure."
    )
    lines.append("")

    if has_nan := sum(r.has_nan for r in results):
        lines.append(f"Samples with NaN: {has_nan}")
    else:
        lines.append("Samples with NaN: 0")
    if has_inf := sum(r.has_inf for r in results):
        lines.append(f"Samples with Inf: {has_inf}")
    else:
        lines.append("Samples with Inf: 0")
    lines.append(f"Samples with wrong shape/dimension: {sum(not r.feature_dim_ok or not r.ndim_ok for r in results)}")
    lines.append(f"Samples with empty sequences: {sum(not r.has_frames for r in results)}")
    lines.append(f"Samples with non-binary face_detected: {sum(not r.face_detected_binary_ok for r in results)}")
    lines.append(f"Samples with frame-count/metadata mismatch: {sum(not r.frame_count_matches_metadata for r in results)}")
    lines.append(f"Duplicate sample IDs: {sum(not r.unique_sample_id for r in results)}")
    lines.append("")

    if excluded:
        lines.append("--- Excluded samples and reasons ---")
        for r in excluded:
            lines.append(f"  {r.sample_id}: {';'.join(r.issues)}")
        lines.append("")

    summary_path = Path(summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the Milestone 3 facial feature dataset")
    parser.add_argument("--manifest", default=str(config.FACIAL_DATASET_MANIFEST_PATH))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = load_master_manifest(Path(args.manifest))

    results = run_validation(manifest)
    write_report(results, config.MILESTONE3_VALIDATION_REPORT_PATH)
    excluded_df = write_excluded_samples(results, config.EXCLUDED_SAMPLES_PATH)
    write_summary(results, config.MILESTONE3_VALIDATION_SUMMARY_PATH)

    updated_manifest = update_master_manifest(manifest, results)
    save_master_manifest(updated_manifest, Path(args.manifest))

    valid = sum(1 for r in results if r.classification == STATUS_VALID)
    warning = sum(1 for r in results if r.classification == STATUS_WARNING)
    excluded = sum(1 for r in results if r.classification == STATUS_EXCLUDED)
    print(f"Validated {len(results)} samples: {valid} valid, {warning} warning, {excluded} excluded")
    print(f"Excluded samples saved to {config.EXCLUDED_SAMPLES_PATH} ({len(excluded_df)} rows)")
    print(f"Report: {config.MILESTONE3_VALIDATION_REPORT_PATH}")
    print(f"Summary: {config.MILESTONE3_VALIDATION_SUMMARY_PATH}")


if __name__ == "__main__":
    main()

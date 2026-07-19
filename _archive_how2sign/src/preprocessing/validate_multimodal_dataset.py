"""Milestone 4, Stage 4: validates every fused multimodal feature file
(data/features/multimodal/*.npy) against the fusion manifest.

Deliberately narrower than validate_facial_dataset.py's 12-check Milestone 3
validator (see that module for the fuller pattern this can grow into once
Milestone 4 has its own accepted/excluded sample-selection policy) - this
script's job is to catch pipeline-integrity problems (bad shapes, NaN/Inf,
manifest drift) before any dataset split or modelling work is planned on top
of it, not to make final inclusion/exclusion decisions.

Checks performed per sample:
  1. file loads without error
  2. array is 2-D
  3. second dimension == len(MULTIMODAL_FEATURE_COLUMNS) (184)
  4. at least one frame
  5. no NaN
  6. no Inf
  7. sequence is not entirely zero
  8. frame count agrees with the fusion manifest's fused_frames

Input:  data/metadata/multimodal_feature_manifest.csv (from build_multimodal_dataset.py)
        data/features/multimodal/*.npy
Output: reports/preprocessing/multimodal_validation_report.csv (one row per sample)
        reports/preprocessing/multimodal_validation_summary.txt

Usage:
    python -m src.preprocessing.validate_multimodal_dataset
"""

from __future__ import annotations

import argparse
import csv
import datetime
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.preprocessing.build_multimodal_dataset import MULTIMODAL_FEATURE_COLUMNS

STATUS_VALID = "valid"
STATUS_EXCLUDED = "excluded"

_NUM_FEATURES = len(MULTIMODAL_FEATURE_COLUMNS)

REPORT_COLUMNS = [
    "clip_id",
    "loadable",
    "ndim_ok",
    "feature_dim_ok",
    "has_frames",
    "has_nan",
    "has_inf",
    "not_all_zero",
    "frame_count_matches_manifest",
    "num_frames",
    "classification",
    "issues",
]


@dataclass
class ValidationRow:
    clip_id: str
    loadable: bool
    ndim_ok: bool
    feature_dim_ok: bool
    has_frames: bool
    has_nan: bool
    has_inf: bool
    not_all_zero: bool
    frame_count_matches_manifest: bool
    num_frames: int
    classification: str
    issues: str = field(default="")


def validate_sample(clip_id: str, feature_path: Path, expected_frames: int | None) -> ValidationRow:
    issues: list[str] = []

    try:
        arr = np.load(feature_path)
    except Exception as exc:
        return ValidationRow(
            clip_id=clip_id,
            loadable=False,
            ndim_ok=False,
            feature_dim_ok=False,
            has_frames=False,
            has_nan=False,
            has_inf=False,
            not_all_zero=False,
            frame_count_matches_manifest=False,
            num_frames=0,
            classification=STATUS_EXCLUDED,
            issues=f"failed to load: {exc}",
        )

    ndim_ok = arr.ndim == 2
    if not ndim_ok:
        issues.append(f"expected 2D array, got shape {arr.shape}")

    feature_dim_ok = ndim_ok and arr.shape[1] == _NUM_FEATURES
    if ndim_ok and not feature_dim_ok:
        issues.append(f"expected {_NUM_FEATURES} features, got {arr.shape[1]}")

    has_frames = ndim_ok and arr.shape[0] > 0
    if ndim_ok and not has_frames:
        issues.append("zero frames")

    has_nan = bool(np.isnan(arr).any()) if arr.size else False
    if has_nan:
        issues.append("contains NaN")

    has_inf = bool(np.isinf(arr).any()) if arr.size else False
    if has_inf:
        issues.append("contains Inf")

    not_all_zero = bool(np.any(arr != 0)) if arr.size else False
    if arr.size and not not_all_zero:
        issues.append("entire sequence is zero")

    num_frames = int(arr.shape[0]) if ndim_ok else 0
    frame_count_matches_manifest = expected_frames is None or num_frames == expected_frames
    if not frame_count_matches_manifest:
        issues.append(f"manifest says {expected_frames} frames, file has {num_frames}")

    hard_checks_passed = (
        ndim_ok and feature_dim_ok and has_frames and not has_nan and not has_inf and not_all_zero
    )
    classification = STATUS_VALID if hard_checks_passed else STATUS_EXCLUDED

    return ValidationRow(
        clip_id=clip_id,
        loadable=True,
        ndim_ok=ndim_ok,
        feature_dim_ok=feature_dim_ok,
        has_frames=has_frames,
        has_nan=has_nan,
        has_inf=has_inf,
        not_all_zero=not_all_zero,
        frame_count_matches_manifest=frame_count_matches_manifest,
        num_frames=num_frames,
        classification=classification,
        issues="; ".join(issues),
    )


def load_manifest(path: Path = config.MULTIMODAL_FEATURE_MANIFEST_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Multimodal fusion manifest not found: {path}\n"
            "Run `python -m src.preprocessing.build_multimodal_dataset` first."
        )
    return pd.read_csv(path)


def validate_dataset(manifest: pd.DataFrame) -> list[ValidationRow]:
    successful = manifest[manifest["status"].isin(["success", "skipped"])]
    rows = []
    for _, record in successful.iterrows():
        clip_id = record["clip_id"]
        feature_path = Path(record["multimodal_feature_path"])
        expected_frames = int(record["fused_frames"]) if record["fused_frames"] not in (-1, "") else None
        rows.append(validate_sample(clip_id, feature_path, expected_frames))
    return rows


def write_report(rows: list[ValidationRow], report_path: Path) -> None:
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: getattr(row, col) for col in REPORT_COLUMNS})


def write_summary(rows: list[ValidationRow], summary_path: Path) -> None:
    valid = [r for r in rows if r.classification == STATUS_VALID]
    excluded = [r for r in rows if r.classification == STATUS_EXCLUDED]
    frame_counts = [r.num_frames for r in valid]

    lines = [
        "=== Milestone 4 Multimodal Dataset Validation Summary ===",
        f"Generated: {datetime.datetime.now().isoformat(timespec='seconds')}",
        "",
        f"Total samples checked: {len(rows)}",
        f"Valid: {len(valid)}",
        f"Excluded: {len(excluded)}",
    ]
    if frame_counts:
        lines.append(
            f"Frame count (valid samples): min={min(frame_counts)}, "
            f"max={max(frame_counts)}, mean={sum(frame_counts) / len(frame_counts):.1f}"
        )
    if excluded:
        lines.append("")
        lines.append("Excluded samples:")
        for r in excluded:
            lines.append(f"  {r.clip_id}: {r.issues}")

    summary_path = Path(summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the fused multimodal feature dataset")
    parser.add_argument("--manifest", default=str(config.MULTIMODAL_FEATURE_MANIFEST_PATH))
    parser.add_argument(
        "--report", default=str(config.PREPROCESSING_REPORTS_DIR / "multimodal_validation_report.csv")
    )
    parser.add_argument(
        "--summary", default=str(config.PREPROCESSING_REPORTS_DIR / "multimodal_validation_summary.txt")
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = load_manifest(Path(args.manifest))
    rows = validate_dataset(manifest)
    write_report(rows, Path(args.report))
    write_summary(rows, Path(args.summary))

    valid = sum(1 for r in rows if r.classification == STATUS_VALID)
    print(f"Validated {len(rows)} samples: {valid} valid, {len(rows) - valid} excluded")
    print(f"Report: {args.report}")
    print(f"Summary: {args.summary}")


if __name__ == "__main__":
    main()

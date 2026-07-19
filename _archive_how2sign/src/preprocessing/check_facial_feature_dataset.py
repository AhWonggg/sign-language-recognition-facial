"""Facial feature dataset quality validation: checks every clip listed in
the feature manifest for missing/corrupted feature files, dimension
consistency against FEATURE_COLUMNS, NaN/Inf values, empty arrays, and
frame-count agreement with the raw landmark file - then summarizes the
detection-rate distribution across the checked clips.

Nothing here deletes or modifies data - flagged clips (zero/low detection
rate, corrupted files, shape mismatches) are only ever reported.

Input:  data/metadata/facial_feature_manifest.csv (written by extract_facial_features.py)
        data/metadata/facial_landmark_manifest.csv (written by extract_facial_landmarks.py,
        read only for the pipeline-wide totals in the summary)
Output: reports/preprocessing/facial_feature_quality_report.csv (one row per clip)
        reports/preprocessing/facial_feature_summary.txt (aggregate stats + flagged clips)

Usage:
    python -m src.preprocessing.check_facial_feature_dataset
    python -m src.preprocessing.check_facial_feature_dataset --manifest path/to/other_manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import datetime
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src import config
from src.face_features import FEATURE_COLUMNS

# A clip below this detection rate (but above 0%) is flagged as "low
# detection" for manual review - an arbitrary but documented cutoff, not a
# hard correctness threshold. Adjust freely; nothing downstream depends on
# this exact value.
LOW_DETECTION_THRESHOLD = 0.5

# A feature value with this magnitude is almost always a velocity spike
# across a run of skipped (undetected) frames, since eyebrow/eye/mouth
# ratios and head angles are all naturally bounded to a couple hundred at
# most. Empirically only ~2.6% of clips exceed this - a documented but
# arbitrary cutoff for manual review, not a hard correctness threshold.
ABNORMAL_VALUE_THRESHOLD = 500.0

REPORT_COLUMNS = [
    "clip_id",
    "feature_path",
    "landmark_path",
    "exists",
    "loadable",
    "num_frames",
    "num_features",
    "frames_match_landmarks",
    "has_nan",
    "has_inf",
    "has_abnormal_values",
    "is_empty",
    "detection_rate",
    "issues",
    "status",
]


@dataclass
class QualityRow:
    clip_id: str
    feature_path: str
    landmark_path: str
    exists: bool
    loadable: bool
    num_frames: int
    num_features: int
    frames_match_landmarks: bool
    has_nan: bool
    has_inf: bool
    has_abnormal_values: bool
    is_empty: bool
    detection_rate: float
    issues: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "ok" if not self.issues else "issues_found"


def _missing_row(clip_id: str, feature_path: Path, landmark_path: Path, detection_rate: float, issue: str) -> QualityRow:
    return QualityRow(
        clip_id=clip_id,
        feature_path=str(feature_path),
        landmark_path=str(landmark_path),
        exists=False,
        loadable=False,
        num_frames=0,
        num_features=0,
        frames_match_landmarks=False,
        has_nan=False,
        has_inf=False,
        has_abnormal_values=False,
        is_empty=True,
        detection_rate=detection_rate,
        issues=[issue],
    )


def check_clip(
    clip_id: str, feature_path: Path, landmark_path: Path, manifest_detection_rate: float
) -> QualityRow:
    """Validates one clip's feature file: existence, loadability, shape
    consistency with FEATURE_COLUMNS and the raw landmark frame count, and
    the presence of NaN/Inf/empty data."""
    if not feature_path.exists():
        return _missing_row(clip_id, feature_path, landmark_path, manifest_detection_rate, "feature_file_missing")

    try:
        features = np.load(feature_path)
    except Exception as exc:
        return _missing_row(
            clip_id, feature_path, landmark_path, manifest_detection_rate, f"corrupted_file:{exc}"
        )

    issues: list[str] = []

    is_empty = features.size == 0
    if is_empty:
        issues.append("empty_feature_array")

    if features.ndim != 2:
        issues.append(f"wrong_ndim:{features.ndim}")
        num_frames = int(features.shape[0]) if features.ndim >= 1 else 0
        num_features = 0
    else:
        num_frames, num_features = int(features.shape[0]), int(features.shape[1])
        if num_features != len(FEATURE_COLUMNS):
            issues.append(f"feature_dim_mismatch:expected_{len(FEATURE_COLUMNS)}_got_{num_features}")

    has_nan = bool(np.isnan(features).any()) if not is_empty else False
    if has_nan:
        issues.append("nan_values")

    has_inf = bool(np.isinf(features).any()) if not is_empty else False
    if has_inf:
        issues.append("inf_values")

    finite = features[np.isfinite(features)] if not is_empty else np.array([])
    has_abnormal_values = bool(finite.size and (np.abs(finite) > ABNORMAL_VALUE_THRESHOLD).any())
    if has_abnormal_values:
        issues.append(f"abnormal_values:max_abs={np.abs(finite).max():.1f}")

    frames_match_landmarks = False
    if not landmark_path.exists():
        issues.append("landmark_file_missing")
    else:
        try:
            landmarks = np.load(landmark_path, mmap_mode="r")
            frames_match_landmarks = int(landmarks.shape[0]) == num_frames
            if not frames_match_landmarks:
                issues.append(f"frame_count_mismatch:landmarks_{landmarks.shape[0]}_features_{num_frames}")
        except Exception:
            issues.append("landmark_file_unreadable")

    return QualityRow(
        clip_id=clip_id,
        feature_path=str(feature_path),
        landmark_path=str(landmark_path),
        exists=True,
        loadable=True,
        num_frames=num_frames,
        num_features=num_features,
        frames_match_landmarks=frames_match_landmarks,
        has_nan=has_nan,
        has_inf=has_inf,
        has_abnormal_values=has_abnormal_values,
        is_empty=is_empty,
        detection_rate=manifest_detection_rate,
        issues=issues,
    )


def load_manifest(manifest_path: Path) -> list[dict]:
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Feature manifest not found: {manifest_path}\n"
            "Run `python -m src.preprocessing.extract_facial_features` first."
        )
    with manifest_path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_quality_check(manifest_path: Path = config.FACIAL_FEATURE_MANIFEST_PATH) -> list[QualityRow]:
    rows = load_manifest(manifest_path)
    results = []
    for row in rows:
        raw_rate = row.get("detection_rate")
        manifest_rate = float(raw_rate) if raw_rate not in (None, "") else -1.0
        results.append(
            check_clip(
                clip_id=row["clip_id"],
                feature_path=Path(row["feature_path"]),
                landmark_path=Path(row["landmark_path"]),
                manifest_detection_rate=manifest_rate,
            )
        )
    return results


def write_report(results: list[QualityRow], report_path: Path) -> None:
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "clip_id": result.clip_id,
                    "feature_path": result.feature_path,
                    "landmark_path": result.landmark_path,
                    "exists": result.exists,
                    "loadable": result.loadable,
                    "num_frames": result.num_frames,
                    "num_features": result.num_features,
                    "frames_match_landmarks": result.frames_match_landmarks,
                    "has_nan": result.has_nan,
                    "has_inf": result.has_inf,
                    "has_abnormal_values": result.has_abnormal_values,
                    "is_empty": result.is_empty,
                    "detection_rate": result.detection_rate,
                    "issues": ";".join(result.issues),
                    "status": result.status,
                }
            )


def summarize_detection_rate(results: list[QualityRow]) -> dict:
    """Distribution stats over clips with a known detection rate (manifest
    rows with detection_rate == -1, e.g. an unreadable skipped entry, are
    excluded rather than skewing the average)."""
    rates = [r.detection_rate for r in results if r.detection_rate >= 0]
    if not rates:
        return {}
    return {
        "count": len(rates),
        "min": min(rates),
        "max": max(rates),
        "mean": round(statistics.mean(rates), 4),
        "median": round(statistics.median(rates), 4),
    }


def _read_csv_rows(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _stage_counts(rows: list[dict]) -> Counter:
    return Counter(row.get("status", "unknown") for row in rows)


def feature_dimension_distribution(results: list[QualityRow]) -> Counter:
    """How many clips ended up with each feature-column count. Ideally a
    single bucket at len(FEATURE_COLUMNS); any other bucket signals a bug
    in feature engineering rather than a normal per-clip variation."""
    return Counter(r.num_features for r in results if r.exists and r.loadable and not r.is_empty)


def flag_clips(results: list[QualityRow], low_detection_threshold: float = LOW_DETECTION_THRESHOLD) -> dict:
    """Groups clips needing manual review. Nothing here is deleted or
    modified - these lists exist purely so a human can go look."""
    return {
        "zero_detection": sorted(r.clip_id for r in results if r.detection_rate == 0.0),
        "low_detection": sorted(
            r.clip_id for r in results if 0.0 < r.detection_rate < low_detection_threshold
        ),
        "corrupted": sorted(
            r.clip_id for r in results if any(issue.startswith("corrupted_file") for issue in r.issues)
        ),
        "shape_mismatch": sorted(
            r.clip_id
            for r in results
            if any(
                issue.startswith(("feature_dim_mismatch", "frame_count_mismatch", "wrong_ndim"))
                for issue in r.issues
            )
        ),
        "abnormal_values": sorted(r.clip_id for r in results if r.has_abnormal_values),
    }


def write_summary(
    results: list[QualityRow],
    summary_path: Path,
    landmark_manifest_path: Path = config.FACIAL_LANDMARK_MANIFEST_PATH,
    feature_manifest_path: Path = config.FACIAL_FEATURE_MANIFEST_PATH,
    source_clip_count: int | None = None,
) -> None:
    """Writes a human-readable pipeline summary covering every stage (source
    clips -> landmark extraction -> feature extraction -> quality check),
    not just the quality-check results passed in, since a clip can fail
    before it ever reaches the feature manifest that `results` is built from.
    """
    landmark_rows = _read_csv_rows(landmark_manifest_path)
    feature_rows = _read_csv_rows(feature_manifest_path)
    landmark_counts = _stage_counts(landmark_rows)
    feature_counts = _stage_counts(feature_rows)

    if source_clip_count is None:
        source_clip_count = len(list(config.DATA_CLIPS_DIR.glob("*.mp4")))

    quality_ok = sum(1 for r in results if r.status == "ok")
    quality_issues = len(results) - quality_ok

    detection_stats = summarize_detection_rate(results)
    dimension_dist = feature_dimension_distribution(results)
    flagged = flag_clips(results)

    lines: list[str] = []
    lines.append("=== Facial Feature Dataset Summary ===")
    lines.append(f"Generated: {datetime.datetime.now().isoformat(timespec='seconds')}")
    lines.append("")
    lines.append("--- Pipeline totals ---")
    lines.append(f"Source clips (data/processed/clips): {source_clip_count}")
    lines.append(
        f"Landmark extraction: {landmark_counts.get('success', 0)} success, "
        f"{landmark_counts.get('skipped', 0)} skipped, {landmark_counts.get('error', 0)} error "
        f"(manifest rows: {len(landmark_rows)})"
    )
    lines.append(
        f"Feature extraction:  {feature_counts.get('success', 0)} success, "
        f"{feature_counts.get('skipped', 0)} skipped, {feature_counts.get('error', 0)} error "
        f"(manifest rows: {len(feature_rows)})"
    )
    lines.append(f"Quality check:       {quality_ok} ok, {quality_issues} issues_found (checked: {len(results)})")
    lines.append("")

    lines.append("--- Detection rate statistics (clips with a known rate) ---")
    if detection_stats:
        lines.append(f"count:  {detection_stats['count']}")
        lines.append(f"mean:   {detection_stats['mean']:.1%}")
        lines.append(f"min:    {detection_stats['min']:.1%}")
        lines.append(f"max:    {detection_stats['max']:.1%}")
        lines.append(f"median: {detection_stats['median']:.1%}")
    else:
        lines.append("(no clips with a known detection rate)")
    lines.append("")

    lines.append("--- Feature dimension distribution ---")
    if dimension_dist:
        for num_features, count in sorted(dimension_dist.items()):
            flag = "" if num_features == len(FEATURE_COLUMNS) else "  <-- unexpected"
            lines.append(f"{num_features} features: {count} clips{flag}")
    else:
        lines.append("(no loadable feature files)")
    lines.append("")

    lines.append("--- Flagged clips (not deleted, for manual review) ---")
    lines.append(f"Zero detection rate (0%): {len(flagged['zero_detection'])} clips")
    lines.append(
        f"Low detection rate (0% < rate < {LOW_DETECTION_THRESHOLD:.0%}): {len(flagged['low_detection'])} clips"
    )
    lines.append(f"Corrupted feature files: {len(flagged['corrupted'])} clips")
    lines.append(f"Shape/dimension mismatches: {len(flagged['shape_mismatch'])} clips")
    lines.append(
        f"Abnormal feature values (|value| > {ABNORMAL_VALUE_THRESHOLD:.0f}): {len(flagged['abnormal_values'])} clips"
    )
    lines.append("")
    for label, key in (
        ("Zero detection rate", "zero_detection"),
        ("Low detection rate", "low_detection"),
        ("Corrupted feature files", "corrupted"),
        ("Shape/dimension mismatches", "shape_mismatch"),
        ("Abnormal feature values", "abnormal_values"),
    ):
        clip_ids = flagged[key]
        if not clip_ids:
            continue
        lines.append(f"[{label}]")
        for clip_id in clip_ids:
            lines.append(f"  {clip_id}")
        lines.append("")

    summary_path = Path(summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the facial feature dataset")
    parser.add_argument("--manifest", default=str(config.FACIAL_FEATURE_MANIFEST_PATH))
    parser.add_argument("--report", default=str(config.FACIAL_FEATURE_QUALITY_REPORT_PATH))
    parser.add_argument("--summary", default=str(config.FACIAL_FEATURE_SUMMARY_PATH))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    results = run_quality_check(Path(args.manifest))
    write_report(results, Path(args.report))
    write_summary(results, Path(args.summary))

    ok_count = sum(1 for r in results if r.status == "ok")
    issue_count = len(results) - ok_count
    print(f"Checked {len(results)} clips: {ok_count} ok, {issue_count} with issues")

    stats = summarize_detection_rate(results)
    if stats:
        print(
            f"Detection rate distribution: min={stats['min']:.1%} max={stats['max']:.1%} "
            f"mean={stats['mean']:.1%} median={stats['median']:.1%} (n={stats['count']})"
        )

    flagged = flag_clips(results)
    print(
        f"Flagged: {len(flagged['zero_detection'])} zero-detection, "
        f"{len(flagged['low_detection'])} low-detection, "
        f"{len(flagged['corrupted'])} corrupted, "
        f"{len(flagged['shape_mismatch'])} shape-mismatch, "
        f"{len(flagged['abnormal_values'])} abnormal-values"
    )

    print(f"Report saved to {args.report}")
    print(f"Summary saved to {args.summary}")


if __name__ == "__main__":
    main()

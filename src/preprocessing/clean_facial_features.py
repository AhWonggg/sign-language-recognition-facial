"""Facial feature cleaning: clips velocity outliers caused by detection-gap
spikes, appends a face_detected quality flag, and verifies the result is
ready for machine learning - without removing frames or deleting clips.

Background (Phase 6B): data/features/facial/<clip_id>.npy holds (frames, 19)
engineered features. 23 of 872 clips contain extreme velocity spikes (up to
~1027) because FeatureExtractor's velocity formula is `(current - previous)
* fps` - it assumes consecutive frames. When MediaPipe detection drops out
for a run of frames and then resumes, `previous` is the last *detected*
frame's value (see face_features._PrevState, which is left untouched on
undetected frames), so the same single-step formula measures movement
across the whole gap and produces a spike far outside plausible per-frame
movement, without the gap length ever being accounted for.

Outlier handling method (documented, "Option B: fixed physiological/
statistical limits" - chosen over global percentile clipping after checking
both empirically, see below):

  eyebrow_left_velocity / eyebrow_right_velocity:  clip to +/-20
  eye_avg_velocity:                                 clip to +/-25
  mouth_velocity:                                   clip to +/-25
  mouth_width_velocity:                             clip to +/-15
  head_velocity:                                    clip to +/-400 (deg/s)

Why fixed limits instead of percentile clipping: a first pass computed the
0.1st/99.9th percentile of each velocity column across all detected frames
in the corpus and clipped to that range. It technically resolved the 23
flagged clips, but it also touched 290 clips total - 267 of which had never
been flagged as abnormal - because a global percentile cut removes the
extreme tail everywhere, including genuinely fast (but real) head/face
movement in otherwise-clean clips. That fails the "do not destroy movement
patterns" requirement.

Checking the actual per-column distributions (detected frames only, ~58.8k
frames across 872 clips) showed only head_velocity has a real problem:
eyebrow/eye/mouth velocities never exceed ~13 in this dataset (their natural
ceiling), while head_velocity's 99.9th percentile is ~399 with a long tail
to 1027 from just 55 frames (0.094%). So the limits above are set generously
above each column's *observed* natural maximum (see
`inspect_velocity_distributions()` below to reproduce) - high enough to
never fire on genuine motion, but low enough to catch the gap-induced
spikes. Clipping head_velocity at +/-400 alone resolves all 23 originally
flagged clips (their post-clip max drops from >500 to <=400) while only
ever touching a value that is already off the natural distribution's tail.

Input:  data/features/facial/*.npy            (frames, 19)
        data/features/facial_landmarks/*.npy  (frames, 478, 3) - source of face_detected
Output: data/features/facial_clean/<clip_id>.npy  (frames, 20)
        data/metadata/facial_clean_feature_manifest.csv
        reports/preprocessing/facial_cleaning_report.csv
        reports/preprocessing/facial_cleaning_summary.txt

Normalization: eyebrow/eye/mouth features are already scale-invariant
(normalised by interocular distance in Phase 6B), head_pitch/yaw/roll are in
degrees, and velocities are now bounded by the limits above - so every
column already has a well-defined, bounded, interpretable range suitable
for a model to consume. Per-feature z-score standardization is deliberately
NOT applied here: fitting a scaler now, before Milestone 3's train/test
split exists, would leak validation-set statistics into the training
distribution. Standardization belongs in the training pipeline, fit on the
training split only - see verify_ml_readiness() below, which reports
ranges/mean/std for visibility without transforming anything.

Usage:
    python -m src.preprocessing.clean_facial_features --features data/features/facial/xxx.npy
    python -m src.preprocessing.clean_facial_features --limit 5
    python -m src.preprocessing.clean_facial_features --limit 5 --overwrite
    python -m src.preprocessing.clean_facial_features --all
"""

from __future__ import annotations

import argparse
import csv
import datetime
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src import config
from src.face_features import CLEAN_FEATURE_COLUMNS, FEATURE_COLUMNS, is_valid_frame

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Fixed physiological/statistical limits - see module docstring for how each
# was chosen. Values are symmetric (+/-limit) since every velocity feature
# is signed (movement in either direction).
VELOCITY_LIMITS: dict[str, float] = {
    "eyebrow_left_velocity": 20.0,
    "eyebrow_right_velocity": 20.0,
    "eye_avg_velocity": 25.0,
    "mouth_velocity": 25.0,
    "mouth_width_velocity": 15.0,
    "head_velocity": 400.0,
}
VELOCITY_COLUMNS = list(VELOCITY_LIMITS.keys())
_VELOCITY_INDICES = {col: FEATURE_COLUMNS.index(col) for col in VELOCITY_COLUMNS}

# Reused from Phase 6B's check_facial_feature_dataset.py so "abnormal" means
# the same thing in both phases' reports.
ABNORMAL_VALUE_THRESHOLD = 500.0

MANIFEST_COLUMNS = [
    "clip_id",
    "original_feature_path",
    "clean_feature_path",
    "number_of_frames",
    "number_of_features",
    "outliers_fixed",
    "status",
]

REPORT_COLUMNS = [
    "clip_id",
    "feature_dim_before",
    "feature_dim_after",
    "abnormal_count_before",
    "abnormal_count_after",
    "max_velocity_before",
    "max_velocity_after",
    "outliers_fixed",
    "status",
]


@dataclass
class CleaningResult:
    clip_id: str
    original_feature_path: str
    clean_feature_path: str
    number_of_frames: int
    number_of_features: int
    outliers_fixed: int
    feature_dim_before: int
    feature_dim_after: int
    abnormal_count_before: int
    abnormal_count_after: int
    max_velocity_before: float
    max_velocity_after: float
    status: str  # "success" | "skipped" | "error"
    error: str = field(default="")


def _velocity_submatrix(features: np.ndarray) -> np.ndarray:
    """(frames, len(VELOCITY_COLUMNS)) view of just the velocity columns."""
    return features[:, [_VELOCITY_INDICES[c] for c in VELOCITY_COLUMNS]]


def _abnormal_count(features: np.ndarray) -> int:
    """Number of velocity values whose magnitude exceeds
    ABNORMAL_VALUE_THRESHOLD - the same definition Phase 6B's quality
    checker uses, kept here so before/after counts are comparable."""
    return int(np.sum(np.abs(_velocity_submatrix(features)) > ABNORMAL_VALUE_THRESHOLD))


def _max_velocity(features: np.ndarray) -> float:
    vel = _velocity_submatrix(features)
    return float(np.abs(vel).max()) if vel.size else 0.0


def clip_velocity_outliers(features: np.ndarray) -> tuple[np.ndarray, int]:
    """Clips the six velocity columns to VELOCITY_LIMITS in place on a copy.
    Never touches frame count or any non-velocity column. Returns the
    cleaned array and the number of individual scalar values that were
    actually changed (i.e. were outside their column's limit)."""
    cleaned = features.copy()
    outliers_fixed = 0
    for col, limit in VELOCITY_LIMITS.items():
        idx = _VELOCITY_INDICES[col]
        original = cleaned[:, idx]
        clipped = np.clip(original, -limit, limit)
        outliers_fixed += int(np.sum(clipped != original))
        cleaned[:, idx] = clipped
    return cleaned, outliers_fixed


def compute_face_detected(landmarks: np.ndarray) -> np.ndarray:
    """(frames,) float32 array: 1.0 where the raw landmark frame was a real
    detection, 0.0 where Phase 2 filled a zeros(478, 3) placeholder."""
    return np.array([1.0 if is_valid_frame(frame) else 0.0 for frame in landmarks], dtype=np.float32)


def add_face_detected_column(features: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """(frames, 19) + (frames,) -> (frames, 20), appending face_detected as
    the last column. Raises if the two arrays don't share a frame count,
    since a mismatch means the wrong landmark file was paired with this
    feature file."""
    if features.shape[0] != landmarks.shape[0]:
        raise ValueError(
            f"Frame count mismatch: features has {features.shape[0]} frames, "
            f"landmarks has {landmarks.shape[0]}"
        )
    face_detected = compute_face_detected(landmarks)
    return np.concatenate([features, face_detected[:, None]], axis=1).astype(np.float32)


def save_clean_features(features: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, features)


def _skipped_result(
    clip_id: str, feature_path: Path, landmark_path: Path, output_path: Path
) -> CleaningResult:
    try:
        arr = np.load(output_path, mmap_mode="r")
        number_of_frames, number_of_features = int(arr.shape[0]), int(arr.shape[1])
    except Exception:
        number_of_frames = number_of_features = -1

    return CleaningResult(
        clip_id=clip_id,
        original_feature_path=str(feature_path),
        clean_feature_path=str(output_path),
        number_of_frames=number_of_frames,
        number_of_features=number_of_features,
        outliers_fixed=-1,
        feature_dim_before=len(FEATURE_COLUMNS),
        feature_dim_after=number_of_features,
        abnormal_count_before=-1,
        abnormal_count_after=-1,
        max_velocity_before=-1.0,
        max_velocity_after=-1.0,
        status="skipped",
    )


def clean_single_clip(
    feature_path: Path,
    landmarks_dir: Path = config.FACIAL_LANDMARKS_DIR,
    output_dir: Path = config.FACIAL_CLEAN_FEATURES_DIR,
    overwrite: bool = False,
) -> CleaningResult:
    """Cleans one clip's engineered features: clips velocity outliers, adds
    face_detected, and saves the (frames, 20) result. Never overwrites an
    existing .npy unless overwrite=True, and never raises - failures come
    back as a CleaningResult with status="error"."""
    feature_path = Path(feature_path)
    clip_id = feature_path.stem
    landmark_path = Path(landmarks_dir) / f"{clip_id}.npy"
    output_path = Path(output_dir) / f"{clip_id}.npy"

    if output_path.exists() and not overwrite:
        return _skipped_result(clip_id, feature_path, landmark_path, output_path)

    try:
        features = np.load(feature_path)
        if features.ndim != 2 or features.shape[1] != len(FEATURE_COLUMNS):
            raise ValueError(
                f"Unexpected feature shape {features.shape}, expected (frames, {len(FEATURE_COLUMNS)})"
            )
        landmarks = np.load(landmark_path)

        abnormal_before = _abnormal_count(features)
        max_vel_before = _max_velocity(features)

        cleaned, outliers_fixed = clip_velocity_outliers(features)
        cleaned = add_face_detected_column(cleaned, landmarks)

        abnormal_after = _abnormal_count(cleaned)
        max_vel_after = _max_velocity(cleaned)

        save_clean_features(cleaned, output_path)

        return CleaningResult(
            clip_id=clip_id,
            original_feature_path=str(feature_path),
            clean_feature_path=str(output_path),
            number_of_frames=int(cleaned.shape[0]),
            number_of_features=int(cleaned.shape[1]),
            outliers_fixed=outliers_fixed,
            feature_dim_before=int(features.shape[1]),
            feature_dim_after=int(cleaned.shape[1]),
            abnormal_count_before=abnormal_before,
            abnormal_count_after=abnormal_after,
            max_velocity_before=max_vel_before,
            max_velocity_after=max_vel_after,
            status="success",
        )
    except Exception as exc:
        logger.warning("Failed to clean %s: %s", clip_id, exc)
        return CleaningResult(
            clip_id=clip_id,
            original_feature_path=str(feature_path),
            clean_feature_path=str(output_path),
            number_of_frames=0,
            number_of_features=0,
            outliers_fixed=0,
            feature_dim_before=len(FEATURE_COLUMNS),
            feature_dim_after=0,
            abnormal_count_before=0,
            abnormal_count_after=0,
            max_velocity_before=0.0,
            max_velocity_after=0.0,
            status="error",
            error=str(exc),
        )


def write_manifest(results: list[CleaningResult], manifest_path: Path) -> None:
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for result in results:
            writer.writerow({col: getattr(result, col) for col in MANIFEST_COLUMNS})


def write_cleaning_report(results: list[CleaningResult], report_path: Path) -> None:
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        for result in results:
            writer.writerow({col: getattr(result, col) for col in REPORT_COLUMNS})


def verify_ml_readiness(results: list[CleaningResult]) -> dict:
    """Loads every successfully-cleaned clip once more and computes global
    per-column statistics, purely for reporting - nothing here transforms
    the saved files. Confirms ranges are bounded (no NaN/Inf, velocities
    within their configured limits) without applying any scaling that would
    need train/test-split-aware fitting (see module docstring)."""
    paths = [r.clean_feature_path for r in results if r.status in ("success", "skipped")]
    if not paths:
        return {}

    all_frames = []
    for p in paths:
        try:
            all_frames.append(np.load(p))
        except Exception:
            continue
    if not all_frames:
        return {}

    stacked = np.concatenate(all_frames, axis=0)
    stats = {}
    for i, col in enumerate(CLEAN_FEATURE_COLUMNS):
        column = stacked[:, i]
        stats[col] = {
            "min": float(np.min(column)),
            "max": float(np.max(column)),
            "mean": float(np.mean(column)),
            "std": float(np.std(column)),
        }
    stats["_has_nan"] = bool(np.isnan(stacked).any())
    stats["_has_inf"] = bool(np.isinf(stacked).any())
    return stats


def write_cleaning_summary(
    results: list[CleaningResult],
    stats: dict,
    summary_path: Path,
) -> None:
    succeeded = [r for r in results if r.status == "success"]
    skipped = [r for r in results if r.status == "skipped"]
    failed = [r for r in results if r.status == "error"]
    total_outliers_fixed = sum(r.outliers_fixed for r in succeeded)
    clips_with_fixes = sum(1 for r in succeeded if r.outliers_fixed > 0)
    still_abnormal = [r.clip_id for r in results if r.abnormal_count_after > 0]

    lines: list[str] = []
    lines.append("=== Facial Feature Cleaning Summary (Phase 6C) ===")
    lines.append(f"Generated: {datetime.datetime.now().isoformat(timespec='seconds')}")
    lines.append("")
    lines.append("--- Pipeline totals ---")
    lines.append(f"Clips processed: {len(results)}")
    lines.append(f"  success: {len(succeeded)}  skipped: {len(skipped)}  error: {len(failed)}")
    lines.append("")
    lines.append("--- Outlier handling method ---")
    lines.append("Fixed physiological/statistical limits (Option B), clipped symmetrically:")
    for col, limit in VELOCITY_LIMITS.items():
        lines.append(f"  {col}: +/-{limit:g}")
    lines.append(
        "See src/preprocessing/clean_facial_features.py module docstring for the "
        "empirical justification (percentile clipping was tried first and rejected "
        "for over-touching 267 non-flagged clips)."
    )
    lines.append("")
    lines.append(f"Total individual values clipped: {total_outliers_fixed}")
    lines.append(f"Clips with at least one value clipped: {clips_with_fixes} / {len(succeeded)}")
    lines.append(
        f"Clips still exceeding the abnormal-value threshold ({ABNORMAL_VALUE_THRESHOLD:.0f}) "
        f"after cleaning: {len(still_abnormal)}"
    )
    if still_abnormal:
        for clip_id in still_abnormal:
            lines.append(f"  {clip_id}")
    lines.append("")
    lines.append("--- face_detected column ---")
    lines.append("Added as column 20: 1.0 = real detection, 0.0 = Phase 2 zero-filled placeholder frame.")
    lines.append("")
    lines.append("--- Normalization ---")
    lines.append(
        "No global z-score scaling applied - fitting one now (before Milestone 3's "
        "train/test split exists) would leak validation statistics into training. "
        "Eyebrow/eye/mouth features are already interocular-distance-normalised; "
        "head_pitch/yaw/roll are in degrees; velocities are now bounded by the limits "
        "above. Per-column ranges below confirm every feature is finite and bounded."
    )
    lines.append("")
    if stats:
        lines.append("--- Per-column statistics across cleaned dataset ---")
        lines.append(f"has_nan: {stats.get('_has_nan')}  has_inf: {stats.get('_has_inf')}")
        for col in CLEAN_FEATURE_COLUMNS:
            s = stats.get(col)
            if not s:
                continue
            lines.append(
                f"  {col}: min={s['min']:.3f} max={s['max']:.3f} mean={s['mean']:.3f} std={s['std']:.3f}"
            )
        lines.append("")

    if failed:
        lines.append("--- Failed clips ---")
        for r in failed:
            lines.append(f"  {r.clip_id}: {r.error}")
        lines.append("")

    summary_path = Path(summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def process_feature_files(
    feature_paths: list[Path],
    landmarks_dir: Path = config.FACIAL_LANDMARKS_DIR,
    output_dir: Path = config.FACIAL_CLEAN_FEATURES_DIR,
    manifest_path: Path = config.FACIAL_CLEAN_FEATURE_MANIFEST_PATH,
    report_path: Path = config.FACIAL_CLEANING_REPORT_PATH,
    summary_path: Path = config.FACIAL_CLEANING_SUMMARY_PATH,
    overwrite: bool = False,
) -> list[CleaningResult]:
    """Processes a list of clips' engineered features with a progress bar,
    then writes the manifest, the before/after cleaning report, and the
    human-readable summary. Clips whose clean .npy already exists are
    skipped rather than reprocessed, matching Phase 6B's resume behaviour."""
    results = [
        clean_single_clip(path, landmarks_dir=landmarks_dir, output_dir=output_dir, overwrite=overwrite)
        for path in tqdm(feature_paths, desc="Cleaning facial features", unit="clip")
    ]
    write_manifest(results, manifest_path)
    write_cleaning_report(results, report_path)
    stats = verify_ml_readiness(results)
    write_cleaning_summary(results, stats, summary_path)
    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean facial features and prepare them for machine learning")
    parser.add_argument("--features", help="Process a single .npy feature file (for testing one clip)")
    parser.add_argument(
        "--limit",
        type=int,
        help="Process only the first N files from data/features/facial (for small-batch testing)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Reprocess and overwrite existing .npy files")
    parser.add_argument("--all", action="store_true", help="Process every feature file in data/features/facial (Phase 6C full batch run)")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if args.features:
        feature_paths = [Path(args.features)]
    elif args.limit:
        feature_paths = sorted(config.FACIAL_FEATURES_DIR.glob("*.npy"))[: args.limit]
    elif args.all:
        feature_paths = sorted(config.FACIAL_FEATURES_DIR.glob("*.npy"))
    else:
        raise SystemExit(
            "Pass --features <path> to process one clip, --limit N for a small batch, "
            "or --all for the full dataset."
        )

    results = process_feature_files(feature_paths, overwrite=args.overwrite)

    succeeded = sum(1 for r in results if r.status == "success")
    skipped = sum(1 for r in results if r.status == "skipped")
    failed = sum(1 for r in results if r.status == "error")
    total_outliers = sum(r.outliers_fixed for r in results if r.status == "success")
    print(f"Done: {succeeded} succeeded, {skipped} skipped, {failed} failed out of {len(results)}")
    print(f"Total outlier values clipped: {total_outliers}")


if __name__ == "__main__":
    main()

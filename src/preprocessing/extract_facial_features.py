"""Facial region feature engineering: converts raw (frames, 478, 3) landmark
arrays into engineered (frames, 20) expression-feature arrays using the
eyebrow/eye/mouth/head-pose measures defined in face_features.py.

Migrated from the How2Sign Milestone 3 project - I/O paths changed
(data/features/facial_landmarks -> dataset/processed/landmarks/face,
data/features/facial -> dataset/processed/face). The feature computation
itself (FeatureExtractor, 19 columns) is unchanged.

One addition versus the original: the old project only appended the
`face_detected` binary flag (FACE_DETECTED_COLUMN / CLEAN_FEATURE_COLUMNS
in face_features.py) during its later Phase 8 cleaning/interpolation stage.
WLASL's target output is the full 20-dim vector (19 engineered features +
face_detected) per video without waiting for that later stage, so this
script appends the flag directly from the same per-frame detection check
(is_valid_frame) the landmark stage already used - no interpolation or
gap-filling logic is pulled in, just the flag.

This stage does NOT re-run MediaPipe or touch the source videos - it only
reads what the landmark-extraction stage already saved, and does not compute
a facial transformation matrix, so head pose is estimated from landmark
geometry (see face_features.estimate_head_pose_from_landmarks).

Input:  dataset/processed/landmarks/face/*.npy
Output: dataset/processed/face/<video_id>.npy   shape (frames, 20)
        dataset/metadata/facial_feature_manifest.csv

Usage:
    python -m src.preprocessing.extract_facial_features --landmarks dataset/processed/landmarks/face/69241.npy
    python -m src.preprocessing.extract_facial_features --limit 5
    python -m src.preprocessing.extract_facial_features --limit 5 --overwrite
"""

from __future__ import annotations

import argparse
import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src import config
from src.face_features import CLEAN_FEATURE_COLUMNS, FeatureExtractor, is_valid_frame

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

MANIFEST_COLUMNS = [
    "clip_id",
    "video_path",
    "landmark_path",
    "feature_path",
    "number_of_frames",
    "number_of_features",
    "detection_rate",
    "status",
]


@dataclass
class FeatureResult:
    clip_id: str
    video_path: str
    landmark_path: str
    feature_path: str
    number_of_frames: int
    number_of_features: int
    detection_rate: float
    status: str  # "success" | "skipped" | "error"
    error: str = field(default="")


def _detection_rate(landmarks: np.ndarray) -> float:
    """Fraction of frames with a real (non-zero-filled) detection, recomputed
    directly from the raw landmarks so it doesn't depend on the landmark
    stage's manifest staying in sync with what's actually on disk."""
    total = landmarks.shape[0]
    if total == 0:
        return 0.0
    detected = sum(1 for frame in landmarks if is_valid_frame(frame))
    return round(detected / total, 4)


def compute_features_for_clip(landmarks: np.ndarray, fps: float = config.FPS_DEFAULT) -> np.ndarray:
    """Runs the engineered-feature pipeline over every frame of one clip's
    raw landmarks, in original frame order, so velocity features see a
    consistent sequence. Appends the face_detected flag (1.0 for a real
    detection, 0.0 for a zero-filled missing frame - see is_valid_frame)
    as the 20th column. Returns a (frames, len(CLEAN_FEATURE_COLUMNS)) array."""
    extractor = FeatureExtractor(fps=fps)
    rows = [extractor.extract_from_array(frame) for frame in landmarks]
    for row, frame in zip(rows, landmarks):
        row["face_detected"] = 1.0 if is_valid_frame(frame) else 0.0
    return np.array([[row[col] for col in CLEAN_FEATURE_COLUMNS] for row in rows], dtype=np.float32)


def save_features(features: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, features)


def _skipped_result(clip_id: str, video_path: Path, landmark_path: Path, output_path: Path) -> FeatureResult:
    try:
        arr = np.load(output_path, mmap_mode="r")
        number_of_frames, number_of_features = int(arr.shape[0]), int(arr.shape[1])
    except Exception:
        number_of_frames = number_of_features = -1

    detection_rate = -1.0
    try:
        landmarks = np.load(landmark_path, mmap_mode="r")
        detection_rate = _detection_rate(landmarks)
    except Exception:
        pass

    return FeatureResult(
        clip_id=clip_id,
        video_path=str(video_path),
        landmark_path=str(landmark_path),
        feature_path=str(output_path),
        number_of_frames=number_of_frames,
        number_of_features=number_of_features,
        detection_rate=detection_rate,
        status="skipped",
    )


def process_single_landmark_file(
    landmark_path: Path,
    output_dir: Path = config.FACIAL_FEATURES_DIR,
    overwrite: bool = False,
) -> FeatureResult:
    """Loads one clip's raw landmarks, engineers features for every frame,
    and saves the result. Never overwrites an existing .npy unless
    overwrite=True, and never raises - failures come back as a FeatureResult
    with status="error"."""
    landmark_path = Path(landmark_path)
    clip_id = landmark_path.stem
    video_path = config.DATA_VIDEOS_DIR / f"{clip_id}.mp4"
    output_path = Path(output_dir) / f"{clip_id}.npy"

    if output_path.exists() and not overwrite:
        return _skipped_result(clip_id, video_path, landmark_path, output_path)

    try:
        landmarks = np.load(landmark_path)
        if landmarks.ndim != 3 or landmarks.shape[1:] != (478, 3):
            raise ValueError(f"Unexpected landmark shape {landmarks.shape}, expected (frames, 478, 3)")

        detection_rate = _detection_rate(landmarks)
        features = compute_features_for_clip(landmarks)
        save_features(features, output_path)

        return FeatureResult(
            clip_id=clip_id,
            video_path=str(video_path),
            landmark_path=str(landmark_path),
            feature_path=str(output_path),
            number_of_frames=int(features.shape[0]),
            number_of_features=int(features.shape[1]),
            detection_rate=detection_rate,
            status="success",
        )
    except Exception as exc:
        logger.warning("Failed to process %s: %s", clip_id, exc)
        return FeatureResult(
            clip_id=clip_id,
            video_path=str(video_path),
            landmark_path=str(landmark_path),
            feature_path=str(output_path),
            number_of_frames=0,
            number_of_features=0,
            detection_rate=0.0,
            status="error",
            error=str(exc),
        )


def write_manifest(results: list[FeatureResult], manifest_path: Path) -> None:
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for result in results:
            writer.writerow({col: getattr(result, col) for col in MANIFEST_COLUMNS})


def write_errors(results: list[FeatureResult], errors_path: Path) -> None:
    """Writes only the failed rows to a separate CSV, so processing errors
    are easy to find without scanning the whole manifest."""
    errors = [r for r in results if r.status == "error"]
    if not errors:
        return

    errors_path = Path(errors_path)
    errors_path.parent.mkdir(parents=True, exist_ok=True)
    with errors_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["clip_id", "landmark_path", "error"])
        writer.writeheader()
        for result in errors:
            writer.writerow(
                {"clip_id": result.clip_id, "landmark_path": result.landmark_path, "error": result.error}
            )


def process_landmark_files(
    landmark_paths: list[Path],
    output_dir: Path = config.FACIAL_FEATURES_DIR,
    manifest_path: Path = config.FACIAL_FEATURE_MANIFEST_PATH,
    errors_path: Path = config.FACIAL_FEATURE_ERRORS_PATH,
    overwrite: bool = False,
) -> list[FeatureResult]:
    """Processes a list of clips' raw landmarks with a progress bar, then
    writes the manifest and (if any failures happened) the errors CSV.
    Clips whose feature .npy already exists are skipped rather than
    reprocessed, which is what makes re-running this after an interruption
    a resume rather than a restart."""
    results = [
        process_single_landmark_file(path, output_dir=output_dir, overwrite=overwrite)
        for path in tqdm(landmark_paths, desc="Extracting facial features", unit="clip")
    ]
    write_manifest(results, manifest_path)
    write_errors(results, errors_path)
    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Engineer facial expression features from raw landmarks")
    parser.add_argument("--landmarks", help="Process a single .npy landmark file (for testing one clip)")
    parser.add_argument(
        "--limit",
        type=int,
        help="Process only the first N files from dataset/processed/landmarks/face (for small-batch testing)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Reprocess and overwrite existing .npy files")
    parser.add_argument("--all", action="store_true", help="Process every landmark file in dataset/processed/landmarks/face (full batch run)")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if args.landmarks:
        landmark_paths = [Path(args.landmarks)]
    elif args.limit:
        landmark_paths = sorted(config.FACIAL_LANDMARKS_DIR.glob("*.npy"))[: args.limit]
    elif args.all:
        landmark_paths = sorted(config.FACIAL_LANDMARKS_DIR.glob("*.npy"))
    else:
        # --landmarks/--limit/--all must be explicit, so an accidental
        # no-argument run can't silently churn through every landmark file.
        raise SystemExit(
            "Pass --landmarks <path> to process one clip, --limit N for a small batch, "
            "or --all for the full dataset."
        )

    results = process_landmark_files(landmark_paths, overwrite=args.overwrite)

    succeeded = sum(1 for r in results if r.status == "success")
    skipped = sum(1 for r in results if r.status == "skipped")
    failed = sum(1 for r in results if r.status == "error")
    print(f"Done: {succeeded} succeeded, {skipped} skipped, {failed} failed out of {len(results)}")


if __name__ == "__main__":
    main()

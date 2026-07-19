"""Milestone 4, Stage 2: hand + pose movement-feature engineering.

Converts raw hand landmarks (frames, 2, 21, 3) and raw pose landmarks
(frames, 33, 4) into a single engineered (frames, len(BODY_FEATURE_COLUMNS))
array using BodyFeatureExtractor (src/hand_pose_features.py). Mirrors
src/preprocessing/extract_facial_features.py's structure.

This stage does NOT re-run MediaPipe or touch the source videos - it only
reads what Stage 1 (extract_hand_pose_landmarks.py) already saved.

Input:  data/features/hand_landmarks/*.npy
        data/features/pose_landmarks/*.npy
Output: data/features/body/<clip_id>.npy
        data/metadata/body_feature_manifest.csv

Usage:
    python -m src.preprocessing.extract_hand_pose_features --clip-id xxx
    python -m src.preprocessing.extract_hand_pose_features --limit 5
    python -m src.preprocessing.extract_hand_pose_features --limit 5 --overwrite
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
from src.hand_pose_features import BODY_FEATURE_COLUMNS, BodyFeatureExtractor, is_valid_hand, is_valid_pose

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

MANIFEST_COLUMNS = [
    "clip_id",
    "hand_landmark_path",
    "pose_landmark_path",
    "feature_path",
    "number_of_frames",
    "number_of_features",
    "either_hand_detection_rate",
    "pose_detection_rate",
    "status",
]


@dataclass
class BodyFeatureResult:
    clip_id: str
    hand_landmark_path: str
    pose_landmark_path: str
    feature_path: str
    number_of_frames: int
    number_of_features: int
    either_hand_detection_rate: float
    pose_detection_rate: float
    status: str  # "success" | "skipped" | "error"
    error: str = field(default="")


def _hand_detection_rate(hands: np.ndarray) -> float:
    total = hands.shape[0]
    if total == 0:
        return 0.0
    detected = sum(1 for frame in hands if is_valid_hand(frame[0]) or is_valid_hand(frame[1]))
    return round(detected / total, 4)


def _pose_detection_rate(poses: np.ndarray) -> float:
    total = poses.shape[0]
    if total == 0:
        return 0.0
    detected = sum(1 for frame in poses if is_valid_pose(frame))
    return round(detected / total, 4)


def compute_features_for_clip(
    hands: np.ndarray, poses: np.ndarray, fps: float = config.FPS_DEFAULT
) -> np.ndarray:
    """Runs BodyFeatureExtractor over every frame, in original frame order,
    so velocity/movement features see a consistent sequence. `hands` and
    `poses` must already have matching frame counts (see
    process_single_clip). Returns a (frames, len(BODY_FEATURE_COLUMNS))
    array."""
    extractor = BodyFeatureExtractor(fps=fps)
    rows = [
        extractor.extract_from_array(hands[i, 0], hands[i, 1], poses[i])
        for i in range(hands.shape[0])
    ]
    return np.array([[row[col] for col in BODY_FEATURE_COLUMNS] for row in rows], dtype=np.float32)


def save_features(features: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, features)


def _skipped_result(
    clip_id: str, hand_path: Path, pose_path: Path, output_path: Path
) -> BodyFeatureResult:
    try:
        arr = np.load(output_path, mmap_mode="r")
        number_of_frames, number_of_features = int(arr.shape[0]), int(arr.shape[1])
    except Exception:
        number_of_frames = number_of_features = -1

    hand_rate = pose_rate = -1.0
    try:
        hand_rate = _hand_detection_rate(np.load(hand_path, mmap_mode="r"))
        pose_rate = _pose_detection_rate(np.load(pose_path, mmap_mode="r"))
    except Exception:
        pass

    return BodyFeatureResult(
        clip_id=clip_id,
        hand_landmark_path=str(hand_path),
        pose_landmark_path=str(pose_path),
        feature_path=str(output_path),
        number_of_frames=number_of_frames,
        number_of_features=number_of_features,
        either_hand_detection_rate=hand_rate,
        pose_detection_rate=pose_rate,
        status="skipped",
    )


def process_single_clip(
    clip_id: str,
    hand_dir: Path = config.HAND_LANDMARKS_DIR,
    pose_dir: Path = config.POSE_LANDMARKS_DIR,
    output_dir: Path = config.BODY_FEATURES_DIR,
    overwrite: bool = False,
) -> BodyFeatureResult:
    """Loads one clip's raw hand+pose landmarks, engineers features for every
    frame, and saves the result. Never overwrites an existing .npy unless
    overwrite=True, and never raises - failures come back as a
    BodyFeatureResult with status="error"."""
    hand_path = Path(hand_dir) / f"{clip_id}.npy"
    pose_path = Path(pose_dir) / f"{clip_id}.npy"
    output_path = Path(output_dir) / f"{clip_id}.npy"

    if output_path.exists() and not overwrite:
        return _skipped_result(clip_id, hand_path, pose_path, output_path)

    try:
        if not hand_path.exists():
            raise FileNotFoundError(f"Missing hand landmark file: {hand_path}")
        if not pose_path.exists():
            raise FileNotFoundError(f"Missing pose landmark file: {pose_path}")

        hands = np.load(hand_path)
        poses = np.load(pose_path)

        if hands.ndim != 4 or hands.shape[1:] != (2, config.NUM_HAND_LANDMARKS, 3):
            raise ValueError(f"Unexpected hand landmark shape {hands.shape}, expected (frames, 2, 21, 3)")
        if poses.ndim != 3 or poses.shape[1:] != (config.NUM_POSE_LANDMARKS, 4):
            raise ValueError(f"Unexpected pose landmark shape {poses.shape}, expected (frames, 33, 4)")

        if hands.shape[0] != poses.shape[0]:
            # Both come from the same Stage 1 pass over the same video, so a
            # mismatch means the two .npy files are out of sync (e.g. one was
            # regenerated with --overwrite and the other wasn't) - truncate
            # to the shorter length rather than guessing an alignment.
            min_frames = min(hands.shape[0], poses.shape[0])
            logger.warning(
                "%s: hand frames (%d) != pose frames (%d); truncating to %d",
                clip_id,
                hands.shape[0],
                poses.shape[0],
                min_frames,
            )
            hands = hands[:min_frames]
            poses = poses[:min_frames]

        hand_rate = _hand_detection_rate(hands)
        pose_rate = _pose_detection_rate(poses)
        features = compute_features_for_clip(hands, poses)
        save_features(features, output_path)

        return BodyFeatureResult(
            clip_id=clip_id,
            hand_landmark_path=str(hand_path),
            pose_landmark_path=str(pose_path),
            feature_path=str(output_path),
            number_of_frames=int(features.shape[0]),
            number_of_features=int(features.shape[1]),
            either_hand_detection_rate=hand_rate,
            pose_detection_rate=pose_rate,
            status="success",
        )
    except Exception as exc:
        logger.warning("Failed to process %s: %s", clip_id, exc)
        return BodyFeatureResult(
            clip_id=clip_id,
            hand_landmark_path=str(hand_path),
            pose_landmark_path=str(pose_path),
            feature_path=str(output_path),
            number_of_frames=0,
            number_of_features=0,
            either_hand_detection_rate=0.0,
            pose_detection_rate=0.0,
            status="error",
            error=str(exc),
        )


def write_manifest(results: list[BodyFeatureResult], manifest_path: Path) -> None:
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for result in results:
            writer.writerow({col: getattr(result, col) for col in MANIFEST_COLUMNS})


def write_errors(results: list[BodyFeatureResult], errors_path: Path) -> None:
    errors = [r for r in results if r.status == "error"]
    if not errors:
        return
    errors_path = Path(errors_path)
    errors_path.parent.mkdir(parents=True, exist_ok=True)
    with errors_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["clip_id", "error"])
        writer.writeheader()
        for result in errors:
            writer.writerow({"clip_id": result.clip_id, "error": result.error})


def process_clips(
    clip_ids: list[str],
    output_dir: Path = config.BODY_FEATURES_DIR,
    manifest_path: Path = config.BODY_FEATURE_MANIFEST_PATH,
    errors_path: Path = config.BODY_FEATURE_ERRORS_PATH,
    overwrite: bool = False,
) -> list[BodyFeatureResult]:
    results = [
        process_single_clip(clip_id, output_dir=output_dir, overwrite=overwrite)
        for clip_id in tqdm(clip_ids, desc="Extracting hand+pose features", unit="clip")
    ]
    write_manifest(results, manifest_path)
    write_errors(results, errors_path)
    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Engineer hand+pose movement features from raw landmarks")
    parser.add_argument("--clip-id", help="Process a single clip by id (for testing one clip)")
    parser.add_argument(
        "--limit",
        type=int,
        help="Process only the first N clips from data/features/hand_landmarks (for small-batch testing)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Reprocess and overwrite existing .npy files")
    parser.add_argument("--all", action="store_true", help="Process every clip in data/features/hand_landmarks")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if args.clip_id:
        clip_ids = [args.clip_id]
    elif args.limit:
        clip_ids = sorted(p.stem for p in config.HAND_LANDMARKS_DIR.glob("*.npy"))[: args.limit]
    elif args.all:
        clip_ids = sorted(p.stem for p in config.HAND_LANDMARKS_DIR.glob("*.npy"))
    else:
        raise SystemExit(
            "Pass --clip-id <id> to process one clip, --limit N for a small batch, "
            "or --all for the full dataset."
        )

    results = process_clips(clip_ids, overwrite=args.overwrite)

    succeeded = sum(1 for r in results if r.status == "success")
    skipped = sum(1 for r in results if r.status == "skipped")
    failed = sum(1 for r in results if r.status == "error")
    print(f"Done: {succeeded} succeeded, {skipped} skipped, {failed} failed out of {len(results)}")


if __name__ == "__main__":
    main()

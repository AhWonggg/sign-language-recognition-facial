"""Hand + pose movement-feature engineering.

Converts raw hand landmarks (frames, 2, 21, 3) and raw pose landmarks
(frames, 33, 4) into engineered feature arrays using BodyFeatureExtractor
(src/hand_pose_features.py). Mirrors
src/preprocessing/extract_facial_features.py's structure.

Migrated from the How2Sign Milestone 4 project with one structural change:
the old project saved a single fused (frames, 198) "body" array
(HAND_FEATURE_COLUMNS + POSE_FEATURE_COLUMNS concatenated). WLASL's target
layout keeps hand and pose as separate modalities (dataset/processed/hand,
dataset/processed/pose), matching the face branch's own directory, so this
version splits BodyFeatureExtractor's per-frame row into two arrays instead
of concatenating them - HAND_FEATURE_COLUMNS (132 dims: 66 left + 66 right)
and POSE_FEATURE_COLUMNS (32 dims) unchanged. No feature, formula, or
column-order changes; only how the row dict is assembled into arrays.

This stage does NOT re-run MediaPipe or touch the source videos - it only
reads what Stage 1 (extract_hand_pose_landmarks.py) already saved.

Input:  dataset/processed/landmarks/hand/*.npy
        dataset/processed/landmarks/pose/*.npy
Output: dataset/processed/hand/<video_id>.npy   shape (frames, 132)
        dataset/processed/pose/<video_id>.npy   shape (frames, 32)
        dataset/metadata/hand_feature_manifest.csv
        dataset/metadata/pose_feature_manifest.csv

Usage:
    python -m src.preprocessing.extract_hand_pose_features --clip-id 69241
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
from src.hand_pose_features import (
    BodyFeatureExtractor,
    HAND_FEATURE_COLUMNS,
    POSE_FEATURE_COLUMNS,
    is_valid_hand,
    is_valid_pose,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

MANIFEST_COLUMNS = [
    "clip_id",
    "hand_landmark_path",
    "pose_landmark_path",
    "hand_feature_path",
    "pose_feature_path",
    "number_of_frames",
    "number_of_hand_features",
    "number_of_pose_features",
    "either_hand_detection_rate",
    "pose_detection_rate",
    "status",
]


@dataclass
class BodyFeatureResult:
    clip_id: str
    hand_landmark_path: str
    pose_landmark_path: str
    hand_feature_path: str
    pose_feature_path: str
    number_of_frames: int
    number_of_hand_features: int
    number_of_pose_features: int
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
) -> tuple[np.ndarray, np.ndarray]:
    """Runs BodyFeatureExtractor over every frame, in original frame order,
    so velocity/movement features see a consistent sequence. `hands` and
    `poses` must already have matching frame counts (see
    process_single_clip). Returns (hand_features, pose_features):
    (frames, 132) and (frames, 32) arrays respectively - the same per-frame
    dict BodyFeatureExtractor always produced, just split by column group
    instead of concatenated into one fused array."""
    extractor = BodyFeatureExtractor(fps=fps)
    rows = [
        extractor.extract_from_array(hands[i, 0], hands[i, 1], poses[i])
        for i in range(hands.shape[0])
    ]
    hand_features = np.array([[row[col] for col in HAND_FEATURE_COLUMNS] for row in rows], dtype=np.float32)
    pose_features = np.array([[row[col] for col in POSE_FEATURE_COLUMNS] for row in rows], dtype=np.float32)
    return hand_features, pose_features


def save_features(features: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, features)


def _skipped_result(
    clip_id: str, hand_landmark_path: Path, pose_landmark_path: Path, hand_feature_path: Path, pose_feature_path: Path
) -> BodyFeatureResult:
    try:
        hand_arr = np.load(hand_feature_path, mmap_mode="r")
        pose_arr = np.load(pose_feature_path, mmap_mode="r")
        number_of_frames = int(hand_arr.shape[0])
        number_of_hand_features = int(hand_arr.shape[1])
        number_of_pose_features = int(pose_arr.shape[1])
    except Exception:
        number_of_frames = number_of_hand_features = number_of_pose_features = -1

    hand_rate = pose_rate = -1.0
    try:
        hand_rate = _hand_detection_rate(np.load(hand_landmark_path, mmap_mode="r"))
        pose_rate = _pose_detection_rate(np.load(pose_landmark_path, mmap_mode="r"))
    except Exception:
        pass

    return BodyFeatureResult(
        clip_id=clip_id,
        hand_landmark_path=str(hand_landmark_path),
        pose_landmark_path=str(pose_landmark_path),
        hand_feature_path=str(hand_feature_path),
        pose_feature_path=str(pose_feature_path),
        number_of_frames=number_of_frames,
        number_of_hand_features=number_of_hand_features,
        number_of_pose_features=number_of_pose_features,
        either_hand_detection_rate=hand_rate,
        pose_detection_rate=pose_rate,
        status="skipped",
    )


def process_single_clip(
    clip_id: str,
    hand_landmark_dir: Path = config.HAND_LANDMARKS_DIR,
    pose_landmark_dir: Path = config.POSE_LANDMARKS_DIR,
    hand_output_dir: Path = config.HAND_FEATURES_DIR,
    pose_output_dir: Path = config.POSE_FEATURES_DIR,
    overwrite: bool = False,
) -> BodyFeatureResult:
    """Loads one clip's raw hand+pose landmarks, engineers features for every
    frame, and saves hand/pose feature arrays separately. Never overwrites
    existing .npy files unless overwrite=True, and never raises - failures
    come back as a BodyFeatureResult with status="error"."""
    hand_landmark_path = Path(hand_landmark_dir) / f"{clip_id}.npy"
    pose_landmark_path = Path(pose_landmark_dir) / f"{clip_id}.npy"
    hand_feature_path = Path(hand_output_dir) / f"{clip_id}.npy"
    pose_feature_path = Path(pose_output_dir) / f"{clip_id}.npy"

    if hand_feature_path.exists() and pose_feature_path.exists() and not overwrite:
        return _skipped_result(clip_id, hand_landmark_path, pose_landmark_path, hand_feature_path, pose_feature_path)

    try:
        if not hand_landmark_path.exists():
            raise FileNotFoundError(f"Missing hand landmark file: {hand_landmark_path}")
        if not pose_landmark_path.exists():
            raise FileNotFoundError(f"Missing pose landmark file: {pose_landmark_path}")

        hands = np.load(hand_landmark_path)
        poses = np.load(pose_landmark_path)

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
        hand_features, pose_features = compute_features_for_clip(hands, poses)
        save_features(hand_features, hand_feature_path)
        save_features(pose_features, pose_feature_path)

        return BodyFeatureResult(
            clip_id=clip_id,
            hand_landmark_path=str(hand_landmark_path),
            pose_landmark_path=str(pose_landmark_path),
            hand_feature_path=str(hand_feature_path),
            pose_feature_path=str(pose_feature_path),
            number_of_frames=int(hand_features.shape[0]),
            number_of_hand_features=int(hand_features.shape[1]),
            number_of_pose_features=int(pose_features.shape[1]),
            either_hand_detection_rate=hand_rate,
            pose_detection_rate=pose_rate,
            status="success",
        )
    except Exception as exc:
        logger.warning("Failed to process %s: %s", clip_id, exc)
        return BodyFeatureResult(
            clip_id=clip_id,
            hand_landmark_path=str(hand_landmark_path),
            pose_landmark_path=str(pose_landmark_path),
            hand_feature_path=str(hand_feature_path),
            pose_feature_path=str(pose_feature_path),
            number_of_frames=0,
            number_of_hand_features=0,
            number_of_pose_features=0,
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
    hand_landmark_dir: Path = config.HAND_LANDMARKS_DIR,
    pose_landmark_dir: Path = config.POSE_LANDMARKS_DIR,
    hand_output_dir: Path = config.HAND_FEATURES_DIR,
    pose_output_dir: Path = config.POSE_FEATURES_DIR,
    hand_manifest_path: Path = config.HAND_FEATURE_MANIFEST_PATH,
    pose_manifest_path: Path = config.POSE_FEATURE_MANIFEST_PATH,
    hand_errors_path: Path = config.HAND_FEATURE_ERRORS_PATH,
    pose_errors_path: Path = config.POSE_FEATURE_ERRORS_PATH,
    overwrite: bool = False,
) -> list[BodyFeatureResult]:
    results = [
        process_single_clip(
            clip_id,
            hand_landmark_dir=hand_landmark_dir,
            pose_landmark_dir=pose_landmark_dir,
            hand_output_dir=hand_output_dir,
            pose_output_dir=pose_output_dir,
            overwrite=overwrite,
        )
        for clip_id in tqdm(clip_ids, desc="Extracting hand+pose features", unit="clip")
    ]
    # One combined manifest covers both modalities (mirrors the old project's
    # single body-feature manifest); write it under both configured paths
    # only if they differ, otherwise once.
    write_manifest(results, hand_manifest_path)
    if pose_manifest_path != hand_manifest_path:
        write_manifest(results, pose_manifest_path)
    write_errors(results, hand_errors_path)
    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Engineer hand+pose movement features from raw landmarks")
    parser.add_argument("--clip-id", help="Process a single clip by id (for testing one clip)")
    parser.add_argument(
        "--limit",
        type=int,
        help="Process only the first N clips from dataset/processed/landmarks/hand (for small-batch testing)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Reprocess and overwrite existing .npy files")
    parser.add_argument("--all", action="store_true", help="Process every clip in dataset/processed/landmarks/hand")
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

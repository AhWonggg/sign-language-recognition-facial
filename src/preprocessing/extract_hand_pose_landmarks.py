"""Raw hand + pose landmark extraction.

MediaPipe HandLandmarker (2 hands) and PoseLandmarker (1 person) -> per-frame
raw arrays saved as .npy, plus a CSV manifest of detection stats. Mirrors
src/preprocessing/extract_facial_landmarks.py's structure and does NOT
engineer movement features - see src/hand_pose_features.py /
extract_hand_pose_features.py for that.

Migrated from the How2Sign Milestone 4 project - only the I/O paths changed
(data/processed/clips -> dataset/videos, data/features/hand_landmarks ->
dataset/processed/landmarks/hand, data/features/pose_landmarks ->
dataset/processed/landmarks/pose). Detection logic unchanged.

Unlike face detection, hand/pose detection runs on the *full* video frame,
not the upper-center face crop used by FaceLandmarker (config.FACE_CROP_*) -
see config.HAND_POSE_CROP_ENABLED.

Input:  dataset/videos/*.mp4
Output: dataset/processed/landmarks/hand/<video_id>.npy  shape (frames, 2, 21, 3)
                                                           axis 1: [left, right]
        dataset/processed/landmarks/pose/<video_id>.npy  shape (frames, 33, 4)
                                                           (x, y, z, visibility)
        dataset/metadata/hand_landmark_manifest.csv
        dataset/metadata/pose_landmark_manifest.csv
        reports/preprocessing/hand_landmark_errors.csv (only if failures occur)
        reports/preprocessing/pose_landmark_errors.csv (only if failures occur)

Usage:
    python -m src.preprocessing.extract_hand_pose_landmarks --video dataset/videos/69241.mp4
    python -m src.preprocessing.extract_hand_pose_landmarks --limit 5
    python -m src.preprocessing.extract_hand_pose_landmarks --limit 5 --overwrite
"""

from __future__ import annotations

import argparse
import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from src import config
from src.frame_preprocessing import prepare_detection_frame
from src.hand_pose_features import (
    HandLandmarkerModel,
    PoseLandmarkerModel,
    is_valid_hand,
    is_valid_pose,
    pose_landmarks_to_array,
    split_hands_by_side,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

HAND_MANIFEST_COLUMNS = [
    "clip_id",
    "video_path",
    "output_path",
    "total_frames",
    "left_hand_detected_frames",
    "right_hand_detected_frames",
    "either_hand_detection_rate",
    "landmark_shape",
    "status",
]

POSE_MANIFEST_COLUMNS = [
    "clip_id",
    "video_path",
    "output_path",
    "total_frames",
    "detected_frames",
    "detection_rate",
    "landmark_shape",
    "status",
]


@dataclass
class HandExtractionResult:
    clip_id: str
    video_path: str
    output_path: str
    total_frames: int
    left_hand_detected_frames: int
    right_hand_detected_frames: int
    either_hand_detection_rate: float
    landmark_shape: str
    status: str  # "success" | "skipped" | "error"
    error: str = field(default="")


@dataclass
class PoseExtractionResult:
    clip_id: str
    video_path: str
    output_path: str
    total_frames: int
    detected_frames: int
    detection_rate: float
    landmark_shape: str
    status: str  # "success" | "skipped" | "error"
    error: str = field(default="")


def extract_hand_pose_from_video(
    video_path: Path, crop_enabled: bool | None = None
) -> tuple[np.ndarray, np.ndarray, int, int, int, int]:
    """Runs HandLandmarker and PoseLandmarker over every frame of a video.

    Returns (hand_landmarks, pose_landmarks, total_frames,
    left_detected_frames, right_detected_frames, pose_detected_frames), where
    hand_landmarks has shape (total_frames, 2, 21, 3) (axis 1: left, right)
    and pose_landmarks has shape (total_frames, 33, 4). Undetected
    frames/hands are zero-filled so every array keeps exactly one row per
    video frame, matching extract_facial_landmarks.py's convention.

    `crop_enabled` defaults to config.HAND_POSE_CROP_ENABLED (False - the
    full frame is used; see module docstring).
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    hand_frames: list[np.ndarray] = []
    pose_frames: list[np.ndarray] = []
    left_detected = 0
    right_detected = 0
    pose_detected = 0

    with HandLandmarkerModel(running_mode="VIDEO") as hand_model, PoseLandmarkerModel(
        running_mode="VIDEO"
    ) as pose_model:
        while True:
            success, frame = capture.read()
            if not success:
                break

            timestamp_ms = int(capture.get(cv2.CAP_PROP_POS_MSEC))
            detection_frame, _crop_box = prepare_detection_frame(
                frame, enabled=config.HAND_POSE_CROP_ENABLED if crop_enabled is None else crop_enabled
            )
            rgb = cv2.cvtColor(detection_frame, cv2.COLOR_BGR2RGB)

            hand_result = hand_model.detect(rgb, timestamp_ms)
            left, right = split_hands_by_side(hand_result)
            if is_valid_hand(left):
                left_detected += 1
            if is_valid_hand(right):
                right_detected += 1
            hand_frames.append(np.stack([left, right], axis=0))

            pose_result = pose_model.detect(rgb, timestamp_ms)
            if pose_result.pose_landmarks:
                pose_coords = pose_landmarks_to_array(pose_result.pose_landmarks[0])
                pose_detected += 1
            else:
                pose_coords = np.zeros((config.NUM_POSE_LANDMARKS, 4), dtype=np.float32)
            pose_frames.append(pose_coords)

    capture.release()

    if not hand_frames:
        empty_hands = np.zeros((0, 2, config.NUM_HAND_LANDMARKS, 3), dtype=np.float32)
        empty_pose = np.zeros((0, config.NUM_POSE_LANDMARKS, 4), dtype=np.float32)
        return empty_hands, empty_pose, 0, 0, 0, 0

    hand_array = np.stack(hand_frames, axis=0)
    pose_array = np.stack(pose_frames, axis=0)
    total_frames = len(hand_frames)
    return hand_array, pose_array, total_frames, left_detected, right_detected, pose_detected


def _skipped_hand_result(clip_id: str, video_path: Path, output_path: Path) -> HandExtractionResult:
    try:
        arr = np.load(output_path, mmap_mode="r")
        total_frames = int(arr.shape[0])
        shape = tuple(int(d) for d in arr.shape)
    except Exception:
        total_frames = -1
        shape = ()
    return HandExtractionResult(
        clip_id=clip_id,
        video_path=str(video_path),
        output_path=str(output_path),
        total_frames=total_frames,
        left_hand_detected_frames=-1,
        right_hand_detected_frames=-1,
        either_hand_detection_rate=-1.0,
        landmark_shape=str(shape),
        status="skipped",
    )


def _skipped_pose_result(clip_id: str, video_path: Path, output_path: Path) -> PoseExtractionResult:
    try:
        arr = np.load(output_path, mmap_mode="r")
        total_frames = int(arr.shape[0])
        shape = tuple(int(d) for d in arr.shape)
    except Exception:
        total_frames = -1
        shape = ()
    return PoseExtractionResult(
        clip_id=clip_id,
        video_path=str(video_path),
        output_path=str(output_path),
        total_frames=total_frames,
        detected_frames=-1,
        detection_rate=-1.0,
        landmark_shape=str(shape),
        status="skipped",
    )


def process_single_video(
    video_path: Path,
    hand_output_dir: Path = config.HAND_LANDMARKS_DIR,
    pose_output_dir: Path = config.POSE_LANDMARKS_DIR,
    overwrite: bool = False,
) -> tuple[HandExtractionResult, PoseExtractionResult]:
    """Extracts and saves raw hand + pose landmarks for one clip. Never
    overwrites existing .npy files unless overwrite=True, and never raises -
    failures are reported back as a result with status="error"."""
    video_path = Path(video_path)
    clip_id = video_path.stem
    hand_output_path = Path(hand_output_dir) / f"{clip_id}.npy"
    pose_output_path = Path(pose_output_dir) / f"{clip_id}.npy"

    if hand_output_path.exists() and pose_output_path.exists() and not overwrite:
        return (
            _skipped_hand_result(clip_id, video_path, hand_output_path),
            _skipped_pose_result(clip_id, video_path, pose_output_path),
        )

    try:
        hands, poses, total_frames, left_det, right_det, pose_det = extract_hand_pose_from_video(
            video_path
        )
        if total_frames == 0:
            raise RuntimeError("No frames could be read from the video")

        hand_output_path.parent.mkdir(parents=True, exist_ok=True)
        pose_output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(hand_output_path, hands)
        np.save(pose_output_path, poses)

        either_rate = round(
            sum(1 for i in range(total_frames) if is_valid_hand(hands[i, 0]) or is_valid_hand(hands[i, 1]))
            / total_frames,
            4,
        )
        pose_rate = round(pose_det / total_frames, 4)

        hand_result = HandExtractionResult(
            clip_id=clip_id,
            video_path=str(video_path),
            output_path=str(hand_output_path),
            total_frames=total_frames,
            left_hand_detected_frames=left_det,
            right_hand_detected_frames=right_det,
            either_hand_detection_rate=either_rate,
            landmark_shape=str(hands.shape),
            status="success",
        )
        pose_result = PoseExtractionResult(
            clip_id=clip_id,
            video_path=str(video_path),
            output_path=str(pose_output_path),
            total_frames=total_frames,
            detected_frames=pose_det,
            detection_rate=pose_rate,
            landmark_shape=str(poses.shape),
            status="success",
        )
        return hand_result, pose_result
    except Exception as exc:
        logger.warning("Failed to process %s: %s", clip_id, exc)
        error = str(exc)
        hand_result = HandExtractionResult(
            clip_id=clip_id,
            video_path=str(video_path),
            output_path=str(hand_output_path),
            total_frames=0,
            left_hand_detected_frames=0,
            right_hand_detected_frames=0,
            either_hand_detection_rate=0.0,
            landmark_shape="",
            status="error",
            error=error,
        )
        pose_result = PoseExtractionResult(
            clip_id=clip_id,
            video_path=str(video_path),
            output_path=str(pose_output_path),
            total_frames=0,
            detected_frames=0,
            detection_rate=0.0,
            landmark_shape="",
            status="error",
            error=error,
        )
        return hand_result, pose_result


def write_manifest(results: list, manifest_path: Path, columns: list[str]) -> None:
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for result in results:
            writer.writerow({col: getattr(result, col) for col in columns})


def write_errors(results: list, errors_path: Path) -> None:
    errors = [r for r in results if r.status == "error"]
    if not errors:
        return
    errors_path = Path(errors_path)
    errors_path.parent.mkdir(parents=True, exist_ok=True)
    with errors_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["clip_id", "video_path", "error"])
        writer.writeheader()
        for result in errors:
            writer.writerow(
                {"clip_id": result.clip_id, "video_path": result.video_path, "error": result.error}
            )


def process_videos(
    video_paths: list[Path],
    hand_output_dir: Path = config.HAND_LANDMARKS_DIR,
    pose_output_dir: Path = config.POSE_LANDMARKS_DIR,
    hand_manifest_path: Path = config.HAND_LANDMARK_MANIFEST_PATH,
    pose_manifest_path: Path = config.POSE_LANDMARK_MANIFEST_PATH,
    hand_errors_path: Path = config.HAND_LANDMARK_ERRORS_PATH,
    pose_errors_path: Path = config.POSE_LANDMARK_ERRORS_PATH,
    overwrite: bool = False,
) -> tuple[list[HandExtractionResult], list[PoseExtractionResult]]:
    hand_results: list[HandExtractionResult] = []
    pose_results: list[PoseExtractionResult] = []

    for video_path in tqdm(video_paths, desc="Extracting hand+pose landmarks", unit="clip"):
        hand_result, pose_result = process_single_video(
            video_path, hand_output_dir=hand_output_dir, pose_output_dir=pose_output_dir, overwrite=overwrite
        )
        hand_results.append(hand_result)
        pose_results.append(pose_result)

    write_manifest(hand_results, hand_manifest_path, HAND_MANIFEST_COLUMNS)
    write_manifest(pose_results, pose_manifest_path, POSE_MANIFEST_COLUMNS)
    write_errors(hand_results, hand_errors_path)
    write_errors(pose_results, pose_errors_path)
    return hand_results, pose_results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract raw hand + pose landmarks from WLASL clips")
    parser.add_argument("--video", help="Process a single video file (for testing one clip)")
    parser.add_argument(
        "--limit",
        type=int,
        help="Process only the first N clips from dataset/videos (for small-batch testing)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Reprocess and overwrite existing .npy files")
    parser.add_argument("--all", action="store_true", help="Process every clip in dataset/videos")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if args.video:
        video_paths = [Path(args.video)]
    elif args.limit:
        video_paths = sorted(config.DATA_VIDEOS_DIR.glob("*.mp4"))[: args.limit]
    elif args.all:
        video_paths = sorted(config.DATA_VIDEOS_DIR.glob("*.mp4"))
    else:
        raise SystemExit(
            "Pass --video <path> to process one clip, --limit N for a small batch, "
            "or --all for the full dataset."
        )

    hand_results, pose_results = process_videos(video_paths, overwrite=args.overwrite)

    succeeded = sum(1 for r in hand_results if r.status == "success")
    skipped = sum(1 for r in hand_results if r.status == "skipped")
    failed = sum(1 for r in hand_results if r.status == "error")
    print(f"Done: {succeeded} succeeded, {skipped} skipped, {failed} failed out of {len(hand_results)}")


if __name__ == "__main__":
    main()

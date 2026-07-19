"""Single-video smoke test for the migrated WLASL multimodal pipeline.

Runs the full face + hand + pose extraction pipeline on exactly one video
(default: dataset/videos/69241.mp4, gloss "book") and validates the outputs
against the Milestone 3/4 quality-control rules ported from the How2Sign
project: correct shapes, no NaN/Inf, matching frame counts across
modalities, and binary detection flags staying in {0.0, 1.0}.

Do NOT pass --all or loop this over the full 723-video set - this script is
intentionally single-video only; full-corpus batch runs go through
src/preprocessing/*.py directly with --all once this smoke test passes.

Usage:
    python scripts/test_single_video.py
    python scripts/test_single_video.py --video-id 69241
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from src import config, labels
from src.face_features import CLEAN_FEATURE_COLUMNS as FACE_COLUMNS
from src.hand_pose_features import HAND_FEATURE_COLUMNS, POSE_FEATURE_COLUMNS
from src.preprocessing import (
    extract_facial_features,
    extract_facial_landmarks,
    extract_hand_pose_features,
    extract_hand_pose_landmarks,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

EXPECTED_FACE_DIM = 20
EXPECTED_HAND_DIM = 132
EXPECTED_POSE_DIM = 32

# face_detected is appended after FeatureExtractor's own FEATURE_COLUMNS by
# the manifest/label stage in the old project; here we validate the raw
# FeatureExtractor output (19 dims) plus the face_detected flag we derive
# from the same detection-rate signal the landmark stage already computed.
BINARY_FACE_COLUMNS = ["blink_left", "blink_right"]
BINARY_HAND_COLUMNS = ["left_hand_detected", "right_hand_detected"]
BINARY_POSE_COLUMNS = ["pose_detected"]


class SmokeTestFailure(Exception):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeTestFailure(message)
    logger.info("PASS: %s", message)


def step_video_opens(video_path: Path) -> int:
    logger.info("--- Step 1: video I/O ---")
    check(video_path.exists(), f"video file exists: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    check(capture.isOpened(), f"video opens successfully: {video_path}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()

    check(frame_count > 0, f"frame count available and positive: {frame_count}")
    logger.info("Video: %s | frames=%d | fps=%.3f", video_path.name, frame_count, fps)
    return frame_count


def step_models_load() -> None:
    logger.info("--- Step 2: MediaPipe model loading ---")
    for name, path in (
        ("face_landmarker.task", config.MODEL_PATH),
        ("hand_landmarker.task", config.HAND_MODEL_PATH),
        ("pose_landmarker.task", config.POSE_MODEL_PATH),
    ):
        check(path.exists(), f"model file exists: {name} ({path})")

    from src.face_features import FaceLandmarkerModel
    from src.hand_pose_features import HandLandmarkerModel, PoseLandmarkerModel

    with FaceLandmarkerModel(running_mode="IMAGE"):
        pass
    check(True, "FaceLandmarker loads successfully")

    with HandLandmarkerModel(running_mode="IMAGE"):
        pass
    check(True, "HandLandmarker loads successfully")

    with PoseLandmarkerModel(running_mode="IMAGE"):
        pass
    check(True, "PoseLandmarker loads successfully")


def step_run_pipeline(video_id: str, video_path: Path, overwrite: bool) -> None:
    logger.info("--- Step 3: running extraction pipeline for %s ---", video_id)

    face_landmark_result = extract_facial_landmarks.process_single_video(video_path, overwrite=overwrite)
    check(face_landmark_result.status in ("success", "skipped"), f"facial landmark extraction: {face_landmark_result.status}")

    face_feature_result = extract_facial_features.process_single_landmark_file(
        config.FACIAL_LANDMARKS_DIR / f"{video_id}.npy", overwrite=overwrite
    )
    check(face_feature_result.status in ("success", "skipped"), f"facial feature engineering: {face_feature_result.status}")

    hand_landmark_result, pose_landmark_result = extract_hand_pose_landmarks.process_single_video(
        video_path, overwrite=overwrite
    )
    check(hand_landmark_result.status in ("success", "skipped"), f"hand landmark extraction: {hand_landmark_result.status}")
    check(pose_landmark_result.status in ("success", "skipped"), f"pose landmark extraction: {pose_landmark_result.status}")

    body_feature_result = extract_hand_pose_features.process_single_clip(video_id, overwrite=overwrite)
    check(body_feature_result.status in ("success", "skipped"), f"hand+pose feature engineering: {body_feature_result.status}")


def _load_npy(path: Path, label: str) -> np.ndarray:
    check(path.exists(), f"{label} output file exists: {path}")
    return np.load(path)


def step_validate_outputs(video_id: str, expected_frames: int) -> dict:
    logger.info("--- Step 4: validating outputs ---")

    face = _load_npy(config.FACIAL_FEATURES_DIR / f"{video_id}.npy", "face feature")
    hand = _load_npy(config.HAND_FEATURES_DIR / f"{video_id}.npy", "hand feature")
    pose = _load_npy(config.POSE_FEATURES_DIR / f"{video_id}.npy", "pose feature")

    # --- shapes ---
    check(face.ndim == 2, f"face array is 2D: shape={face.shape}")
    check(hand.ndim == 2, f"hand array is 2D: shape={hand.shape}")
    check(pose.ndim == 2, f"pose array is 2D: shape={pose.shape}")

    check(
        face.shape[1] == EXPECTED_FACE_DIM,
        f"face feature dim = {EXPECTED_FACE_DIM} (19 engineered features + face_detected): got {face.shape[1]}",
    )
    check(hand.shape[1] == EXPECTED_HAND_DIM, f"hand feature dim = {EXPECTED_HAND_DIM}: got {hand.shape[1]}")
    check(pose.shape[1] == EXPECTED_POSE_DIM, f"pose feature dim = {EXPECTED_POSE_DIM}: got {pose.shape[1]}")

    # --- frame counts match across modalities and the source video ---
    check(face.shape[0] == expected_frames, f"face frame count matches video: {face.shape[0]} == {expected_frames}")
    check(hand.shape[0] == expected_frames, f"hand frame count matches video: {hand.shape[0]} == {expected_frames}")
    check(pose.shape[0] == expected_frames, f"pose frame count matches video: {pose.shape[0]} == {expected_frames}")

    # --- no NaN / Inf ---
    for name, arr in (("face", face), ("hand", hand), ("pose", pose)):
        check(not np.isnan(arr).any(), f"{name} array has no NaN values")
        check(not np.isinf(arr).any(), f"{name} array has no Inf values")

    # --- binary detection flags stay in {0.0, 1.0} ---
    for col in BINARY_FACE_COLUMNS + ["face_detected"]:
        idx = FACE_COLUMNS.index(col)
        values = set(np.unique(face[:, idx]))
        check(values.issubset({0.0, 1.0}), f"face column '{col}' stays binary: {sorted(values)}")

    for col in BINARY_HAND_COLUMNS:
        idx = HAND_FEATURE_COLUMNS.index(col)
        values = set(np.unique(hand[:, idx]))
        check(values.issubset({0.0, 1.0}), f"hand column '{col}' stays binary: {sorted(values)}")

    for col in BINARY_POSE_COLUMNS:
        idx = POSE_FEATURE_COLUMNS.index(col)
        values = set(np.unique(pose[:, idx]))
        check(values.issubset({0.0, 1.0}), f"pose column '{col}' stays binary: {sorted(values)}")

    return {"face": face, "hand": hand, "pose": pose}


def step_write_label(video_id: str) -> labels.VideoLabel:
    logger.info("--- Step 5: label lookup ---")
    label = labels.get_label(video_id)
    check(True, f"gloss label resolved: {video_id} -> '{label.gloss}' (signer {label.signer_id}, split {label.split})")

    config.LABELS_DIR.mkdir(parents=True, exist_ok=True)
    label_path = config.LABELS_DIR / f"{video_id}.json"
    label_path.write_text(
        json.dumps(
            {"video_id": label.video_id, "gloss": label.gloss, "signer_id": label.signer_id, "split": label.split},
            indent=2,
        ),
        encoding="utf-8",
    )
    check(label_path.exists(), f"label file written: {label_path}")
    return label


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-video smoke test for the WLASL multimodal pipeline")
    parser.add_argument("--video-id", default="69241", help="WLASL video_id to test (default: 69241)")
    parser.add_argument("--overwrite", action="store_true", help="Reprocess and overwrite existing .npy files")
    args = parser.parse_args()

    video_id = args.video_id
    video_path = config.DATA_VIDEOS_DIR / f"{video_id}.mp4"

    try:
        expected_frames = step_video_opens(video_path)
        step_models_load()
        step_run_pipeline(video_id, video_path, overwrite=args.overwrite)
        outputs = step_validate_outputs(video_id, expected_frames)
        label = step_write_label(video_id)
    except SmokeTestFailure as exc:
        logger.error("FAIL: %s", exc)
        print(f"\nSMOKE TEST FAILED: {exc}")
        raise SystemExit(1)

    face, hand, pose = outputs["face"], outputs["hand"], outputs["pose"]
    print("\n" + "=" * 60)
    print("SMOKE TEST PASSED")
    print("=" * 60)
    print(f"Video:   {video_id}.mp4")
    print(f"Gloss:   {label.gloss}  (signer {label.signer_id}, split {label.split})")
    print(f"Frames:  {expected_frames}")
    print(f"Face:    {face.shape}")
    print(f"Hand:    {hand.shape}")
    print(f"Pose:    {pose.shape}")
    print("=" * 60)


if __name__ == "__main__":
    main()

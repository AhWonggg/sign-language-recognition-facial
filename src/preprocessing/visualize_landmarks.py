"""Facial landmark visualization: draws MediaPipe Face Landmarker output on
a handful of sample frames per clip and saves them as images, so detection
accuracy, region alignment, and tracking gaps can be checked visually.

This does not save any numerical data - see extract_facial_landmarks.py and
extract_facial_features.py for that. It only re-runs MediaPipe on a few
selected frames per clip to produce human-checkable images.

Input:  data/processed/clips/*.mp4
Output: outputs/landmark_visualization/<clip_id>/frame_<NNN>.png

Usage:
    python -m src.preprocessing.visualize_landmarks --video data/processed/clips/xxx.mp4
    python -m src.preprocessing.visualize_landmarks --video data/processed/clips/xxx.mp4 --num-frames 5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src import config
from src.capture import draw_landmarks
from src.face_features import FaceLandmarkerModel

DEFAULT_NUM_FRAMES = 3
NO_FACE_TEXT = "NO FACE DETECTED"


def _select_frame_indices(total_frames: int, num_frames: int) -> list[int]:
    """Evenly spaced frame indices across the clip, including the first and
    last frame, so a small sample still shows tracking across the whole
    clip rather than three near-identical early frames."""
    if total_frames <= 0:
        return []
    if total_frames <= num_frames:
        return list(range(total_frames))
    return sorted(set(np.linspace(0, total_frames - 1, num=num_frames, dtype=int).tolist()))


def _annotate_missing_face(frame_bgr: np.ndarray) -> np.ndarray:
    """Marks a frame where MediaPipe found no face, so a tracking gap shows
    up as a labelled image instead of silently being skipped."""
    cv2.putText(
        frame_bgr, NO_FACE_TEXT, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA
    )
    return frame_bgr


def visualize_video(
    video_path: Path,
    output_dir: Path = config.LANDMARK_VISUALIZATION_DIR,
    num_frames: int = DEFAULT_NUM_FRAMES,
) -> list[Path]:
    """Draws landmarks on `num_frames` evenly-spaced frames of one clip and
    saves them under output_dir/<clip_id>/frame_<NNN>.png (NNN = 1-based
    frame index in the source video). Frames with no detected face are
    still saved, annotated, rather than silently skipped, so missed
    detections are visible too. Returns the list of saved image paths.
    """
    video_path = Path(video_path)
    clip_id = video_path.stem
    clip_output_dir = Path(output_dir) / clip_id
    clip_output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or config.FPS_DEFAULT

    # Read every frame once up front rather than trusting
    # CAP_PROP_FRAME_COUNT, which some containers report inaccurately -
    # these clips are short, so this is cheap.
    frames: list[np.ndarray] = []
    while True:
        success, frame = capture.read()
        if not success:
            break
        frames.append(frame)
    capture.release()

    target_indices = set(_select_frame_indices(len(frames), num_frames))

    # MediaPipe's VIDEO mode tracks the face ROI from one call to the next,
    # so detection must run over every frame in order - jumping straight to
    # only the target frames breaks that tracking continuity and makes
    # detection fail even on frames that track fine sequentially (verified:
    # doing so produced false "no face" results here that Phase 2's
    # sequential pass did not).
    saved_paths: list[Path] = []
    with FaceLandmarkerModel(running_mode="VIDEO") as model:
        for frame_idx, frame in enumerate(frames):
            timestamp_ms = int(1000 * frame_idx / fps)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = model.detect(rgb, timestamp_ms)

            if frame_idx not in target_indices:
                continue

            if result.face_landmarks:
                draw_landmarks(frame, result.face_landmarks[0])
            else:
                _annotate_missing_face(frame)

            output_path = clip_output_dir / f"frame_{frame_idx + 1:03d}.png"
            cv2.imwrite(str(output_path), frame)
            saved_paths.append(output_path)

    return saved_paths


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize MediaPipe facial landmarks on sample frames")
    parser.add_argument("--video", required=True, help="Path to a single video file")
    parser.add_argument("--num-frames", type=int, default=DEFAULT_NUM_FRAMES)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    video_path = Path(args.video)
    saved_paths = visualize_video(video_path, num_frames=args.num_frames)

    print(f"Video: {video_path.name}")
    print(f"Frames visualized: {len(saved_paths)}")
    print("Saved:")
    for path in saved_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()

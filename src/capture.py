"""Video/webcam capture pipeline: detect facial landmarks, extract
expression features, visualise them, and save results to CSV.

Usage:
    python -m src.capture --source webcam --label neutral
    python -m src.capture --source data/raw/happy_001.mp4 --label happy
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config
from .face_features import FEATURE_COLUMNS, FaceLandmarkerModel, FeatureExtractor

REGION_COLORS = {
    "eyebrows": (0, 215, 255),  # orange (BGR)
    "eyes": (255, 0, 0),  # blue
    "mouth": (0, 0, 255),  # red
    "nose": (0, 255, 0),  # green
}

_MOUTH_POINTS = (
    config.MOUTH_TOP_INNER,
    config.MOUTH_BOTTOM_INNER,
    config.MOUTH_LEFT_CORNER,
    config.MOUTH_RIGHT_CORNER,
)
_NOSE_POINTS = (config.NOSE_TIP, config.NOSE_BRIDGE)
_EYEBROW_POINTS = set(config.LEFT_EYEBROW + config.RIGHT_EYEBROW)
_EYE_POINTS = set(config.LEFT_EYE + config.RIGHT_EYE)
_HIGHLIGHTED = _EYEBROW_POINTS | _EYE_POINTS | set(_MOUTH_POINTS) | set(_NOSE_POINTS)


def draw_landmarks(frame_bgr: np.ndarray, landmarks) -> np.ndarray:
    """Draw all face landmarks in-place, highlighting eyebrows/eyes/mouth/nose
    in distinct colours so region assignment can be checked visually."""
    height, width = frame_bgr.shape[:2]

    for idx, lm in enumerate(landmarks):
        x, y = int(lm.x * width), int(lm.y * height)
        if idx in _EYEBROW_POINTS:
            color, radius = REGION_COLORS["eyebrows"], 3
        elif idx in _EYE_POINTS:
            color, radius = REGION_COLORS["eyes"], 3
        elif idx in _MOUTH_POINTS:
            color, radius = REGION_COLORS["mouth"], 3
        elif idx in _NOSE_POINTS:
            color, radius = REGION_COLORS["nose"], 3
        else:
            color, radius = (180, 180, 180), 1
        cv2.circle(frame_bgr, (x, y), radius, color, -1)

    return frame_bgr


def _save_csv(rows: list[dict], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["frame", "timestamp_ms", *FEATURE_COLUMNS])
    df.to_csv(output_csv, index=False)


def process_video_file(
    video_path: Path, output_csv: Path, visualize: bool = False
) -> list[dict]:
    """Run FaceLandmarker over every frame of a video file and save one
    feature row per frame in which a face was detected."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or config.FPS_DEFAULT
    extractor = FeatureExtractor(fps=fps)
    rows: list[dict] = []

    with FaceLandmarkerModel(running_mode="VIDEO") as model:
        frame_idx = 0
        while True:
            success, frame = capture.read()
            if not success:
                break

            timestamp_ms = int(capture.get(cv2.CAP_PROP_POS_MSEC))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = model.detect(rgb, timestamp_ms)
            features = extractor.extract(result)

            if features is not None:
                rows.append({"frame": frame_idx, "timestamp_ms": timestamp_ms, **features})
                if visualize:
                    draw_landmarks(frame, result.face_landmarks[0])

            if visualize:
                cv2.imshow("Face Landmarker (press q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1

    capture.release()
    if visualize:
        cv2.destroyAllWindows()

    _save_csv(rows, output_csv)
    return rows


def process_webcam(output_csv: Path | None = None, camera_index: int = 0) -> list[dict]:
    """Run FaceLandmarker live on the webcam, showing landmarks until 'q' is
    pressed, then optionally save the collected feature rows to CSV."""
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError("Webcam could not be opened.")

    extractor = FeatureExtractor(fps=config.FPS_DEFAULT)
    rows: list[dict] = []

    with FaceLandmarkerModel(running_mode="VIDEO") as model:
        frame_idx = 0
        start_tick = cv2.getTickCount()
        while True:
            success, frame = capture.read()
            if not success:
                break

            elapsed_s = (cv2.getTickCount() - start_tick) / cv2.getTickFrequency()
            timestamp_ms = int(elapsed_s * 1000)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = model.detect(rgb, timestamp_ms)
            features = extractor.extract(result)

            if features is not None:
                rows.append({"frame": frame_idx, "timestamp_ms": timestamp_ms, **features})
                draw_landmarks(frame, result.face_landmarks[0])

            cv2.imshow("Face Landmarker (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            frame_idx += 1

    capture.release()
    cv2.destroyAllWindows()

    if output_csv is not None and rows:
        _save_csv(rows, output_csv)

    return rows


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Facial expression feature extraction")
    parser.add_argument("--source", default="webcam", help="'webcam' or a path to a video file")
    parser.add_argument("--label", default="sample", help="Sign label; used to name the output CSV")
    parser.add_argument("--no-visualize", action="store_true", help="Disable the preview window")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_csv = config.DATA_PROCESSED_DIR / f"{args.label}.csv"

    if args.source == "webcam":
        process_webcam(output_csv=output_csv)
    else:
        process_video_file(Path(args.source), output_csv, visualize=not args.no_visualize)

    print(f"Saved features to {output_csv}")


if __name__ == "__main__":
    main()

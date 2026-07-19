"""Raw facial landmark extraction: MediaPipe FaceLandmarker -> per-frame
(478, 3) xyz arrays saved as .npy, plus a CSV manifest of detection stats.

Migrated from the How2Sign Milestone 3 project - only the video source and
output paths changed (data/processed/clips -> dataset/videos,
data/features/facial_landmarks -> dataset/processed/landmarks/face). The
detection loop, zero-fill-on-missing-detection convention, and manifest/error
logging are unchanged.

This stage intentionally does NOT engineer expression features (eyebrow,
eye, mouth, head-pose measures) - see face_features.py for that. It only
produces a clean raw-landmark dataset that later feature engineering builds
on top of.

Input:  dataset/videos/*.mp4
Output: dataset/processed/landmarks/face/<video_id>.npy
        dataset/metadata/facial_landmark_manifest.csv
        reports/preprocessing/facial_landmark_errors.csv (only if failures occur)

Usage:
    python -m src.preprocessing.extract_facial_landmarks --video dataset/videos/69241.mp4
    python -m src.preprocessing.extract_facial_landmarks --limit 5
    python -m src.preprocessing.extract_facial_landmarks --limit 5 --overwrite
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
from src.face_features import FaceLandmarkerModel, landmarks_to_array
from src.frame_preprocessing import prepare_detection_frame

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# MediaPipe FaceLandmarker's 468-point face mesh plus 10 iris refinement
# points = 478 landmarks per detected face.
NUM_LANDMARKS = 478
NUM_COORDS = 3

MANIFEST_COLUMNS = [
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
class ExtractionResult:
    clip_id: str
    video_path: str
    output_path: str
    total_frames: int
    detected_frames: int
    detection_rate: float
    landmark_shape: str
    status: str  # "success" | "skipped" | "error"
    error: str = field(default="")


def extract_landmarks_from_video(
    video_path: Path, crop_enabled: bool | None = None
) -> tuple[np.ndarray, int, int]:
    """Runs FaceLandmarker over every frame of a video.

    Returns (landmarks, total_frames, detected_frames) where landmarks has
    shape (total_frames, 478, 3). Frames with no detected face are filled
    with zeros(478, 3) so the array keeps exactly one row per video frame
    (required for later syncing against fixed-fps sequences).

    Each frame is cropped/resized via prepare_detection_frame() before being
    handed to MediaPipe (see src/frame_preprocessing.py) - this only changes
    what the detector sees, not the landmark array's format. `crop_enabled`
    defaults to config.FACE_CROP_ENABLED (False for WLASL; see
    frame_preprocessing.py docstring); pass it explicitly to override.
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frames: list[np.ndarray] = []
    detected_frames = 0

    with FaceLandmarkerModel(running_mode="VIDEO") as model:
        while True:
            success, frame = capture.read()
            if not success:
                break

            # VIDEO mode requires a monotonically increasing timestamp per
            # frame; the container's own presentation timestamp satisfies that.
            timestamp_ms = int(capture.get(cv2.CAP_PROP_POS_MSEC))
            detection_frame, _crop_box = prepare_detection_frame(frame, enabled=crop_enabled)
            rgb = cv2.cvtColor(detection_frame, cv2.COLOR_BGR2RGB)
            result = model.detect(rgb, timestamp_ms)

            if result.face_landmarks:
                coords = landmarks_to_array(result.face_landmarks[0])
                detected_frames += 1
            else:
                coords = np.zeros((NUM_LANDMARKS, NUM_COORDS), dtype=np.float32)

            frames.append(coords)

    capture.release()

    if not frames:
        return np.zeros((0, NUM_LANDMARKS, NUM_COORDS), dtype=np.float32), 0, 0

    landmarks_array = np.stack(frames, axis=0)
    return landmarks_array, len(frames), detected_frames


def save_landmarks(landmarks_array: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, landmarks_array)


def _skipped_result(clip_id: str, video_path: Path, output_path: Path) -> ExtractionResult:
    """Builds a manifest row for a clip whose .npy already exists, reading
    only the array header (mmap) so skipping stays cheap."""
    try:
        arr = np.load(output_path, mmap_mode="r")
        total_frames = int(arr.shape[0])
        shape = tuple(int(d) for d in arr.shape)
    except Exception:
        total_frames = -1
        shape = ()

    return ExtractionResult(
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
    output_dir: Path = config.FACIAL_LANDMARKS_DIR,
    overwrite: bool = False,
) -> ExtractionResult:
    """Extracts and saves raw landmarks for one clip. Never overwrites an
    existing .npy unless overwrite=True, and never raises - failures are
    reported back as an ExtractionResult with status="error"."""
    video_path = Path(video_path)
    clip_id = video_path.stem
    output_path = Path(output_dir) / f"{clip_id}.npy"

    if output_path.exists() and not overwrite:
        return _skipped_result(clip_id, video_path, output_path)

    try:
        landmarks_array, total_frames, detected_frames = extract_landmarks_from_video(video_path)
        if total_frames == 0:
            raise RuntimeError("No frames could be read from the video")

        save_landmarks(landmarks_array, output_path)
        detection_rate = round(detected_frames / total_frames, 4)

        return ExtractionResult(
            clip_id=clip_id,
            video_path=str(video_path),
            output_path=str(output_path),
            total_frames=total_frames,
            detected_frames=detected_frames,
            detection_rate=detection_rate,
            landmark_shape=str(landmarks_array.shape),
            status="success",
        )
    except Exception as exc:
        logger.warning("Failed to process %s: %s", clip_id, exc)
        return ExtractionResult(
            clip_id=clip_id,
            video_path=str(video_path),
            output_path=str(output_path),
            total_frames=0,
            detected_frames=0,
            detection_rate=0.0,
            landmark_shape="",
            status="error",
            error=str(exc),
        )


def write_manifest(results: list[ExtractionResult], manifest_path: Path) -> None:
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for result in results:
            row = {col: getattr(result, col) for col in MANIFEST_COLUMNS}
            writer.writerow(row)


def write_errors(results: list[ExtractionResult], errors_path: Path) -> None:
    """Writes only the failed rows to a separate CSV, so processing errors
    are easy to find without scanning the whole manifest."""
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
    output_dir: Path = config.FACIAL_LANDMARKS_DIR,
    manifest_path: Path = config.FACIAL_LANDMARK_MANIFEST_PATH,
    errors_path: Path = config.FACIAL_LANDMARK_ERRORS_PATH,
    overwrite: bool = False,
) -> list[ExtractionResult]:
    """Processes a list of clips with a progress bar, then writes the
    manifest and (if any failures happened) the errors CSV.

    Clips whose .npy already exists are skipped rather than reprocessed,
    which is what makes re-running this after an interruption a resume
    rather than a restart.
    """
    results = [
        process_single_video(video_path, output_dir=output_dir, overwrite=overwrite)
        for video_path in tqdm(video_paths, desc="Extracting facial landmarks", unit="clip")
    ]

    write_manifest(results, manifest_path)
    write_errors(results, errors_path)
    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract raw facial landmarks from WLASL clips")
    parser.add_argument("--video", help="Process a single video file (for testing one clip)")
    parser.add_argument(
        "--limit",
        type=int,
        help="Process only the first N clips from dataset/videos (for small-batch testing)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Reprocess and overwrite existing .npy files")
    parser.add_argument("--all", action="store_true", help="Process every clip in dataset/videos (full batch run)")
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
        # --video/--limit/--all must be explicit, so an accidental
        # no-argument run can't silently churn through the whole dataset.
        raise SystemExit(
            "Pass --video <path> to process one clip, --limit N for a small batch, "
            "or --all for the full dataset."
        )

    results = process_videos(video_paths, overwrite=args.overwrite)

    succeeded = sum(1 for r in results if r.status == "success")
    skipped = sum(1 for r in results if r.status == "skipped")
    failed = sum(1 for r in results if r.status == "error")
    print(f"Done: {succeeded} succeeded, {skipped} skipped, {failed} failed out of {len(results)}")


if __name__ == "__main__":
    main()

"""Milestone 2, Phase 1: verify the MediaPipe Face Landmarker pipeline can
read one How2Sign clip and detect facial landmarks in it.

Run directly for a printed summary:
    python tests/test_face_landmarker.py
    python tests/test_face_landmarker.py path/to/other_clip.mp4

Or run under pytest:
    pytest tests/test_face_landmarker.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.face_features import FaceLandmarkerModel


def _has_detectable_face(video_path: Path, frames_to_check: int = 15) -> bool:
    """Quick pre-check over the first few frames only, used to skip clips
    where the signer's face isn't in frame (common in raw How2Sign footage,
    e.g. tight hand/torso framing) when picking a representative sample."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return False

    found = False
    with FaceLandmarkerModel(running_mode="VIDEO") as model:
        for frame_idx in range(frames_to_check):
            success, frame = capture.read()
            if not success:
                break
            timestamp_ms = int(capture.get(cv2.CAP_PROP_POS_MSEC))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = model.detect(rgb, timestamp_ms)
            if result.face_landmarks:
                found = True
                break

    capture.release()
    return found


def _default_sample_video(max_candidates: int = 20) -> Path:
    """Picks the first clip (sorted by name) from data/processed/clips that
    has a detectable face in its opening frames. Not every How2Sign clip
    keeps the signer's face in frame, so a blind first-by-name pick can land
    on a clip with no usable face at all."""
    clips = sorted(config.DATA_CLIPS_DIR.glob("*.mp4"))
    if not clips:
        raise FileNotFoundError(f"No .mp4 clips found in {config.DATA_CLIPS_DIR}")

    for clip in clips[:max_candidates]:
        if _has_detectable_face(clip):
            return clip

    # Fall back to the first clip so the caller still gets a clear failure
    # message rather than a silent empty result.
    return clips[0]


def run_face_landmarker_on_video(video_path: Path) -> dict:
    """Runs FaceLandmarker over every frame of one video and summarises
    detection results: frames processed, frames with a face, and how many
    landmarks were returned per detected face."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frames_processed = 0
    frames_with_face = 0
    landmark_count = 0

    with FaceLandmarkerModel(running_mode="VIDEO") as model:
        while True:
            success, frame = capture.read()
            if not success:
                break

            # VIDEO mode requires a monotonically increasing timestamp per
            # frame; the container's own presentation timestamp satisfies that.
            timestamp_ms = int(capture.get(cv2.CAP_PROP_POS_MSEC))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = model.detect(rgb, timestamp_ms)

            if result.face_landmarks:
                frames_with_face += 1
                landmark_count = len(result.face_landmarks[0])

            frames_processed += 1

    capture.release()

    return {
        "video_path": str(video_path),
        "frames_processed": frames_processed,
        "frames_with_face": frames_with_face,
        "landmark_count": landmark_count,
    }


def test_face_landmarker_detects_face() -> None:
    """Pytest entry point: fails if no face is detected anywhere in the sample clip."""
    summary = run_face_landmarker_on_video(_default_sample_video())
    assert summary["frames_processed"] > 0, "No frames were read from the sample video"
    assert summary["frames_with_face"] > 0, "No face detected in any frame of the sample video"
    assert summary["landmark_count"] > 0, "Face detected but no landmarks returned"


def main() -> None:
    video_path = Path(sys.argv[1]) if len(sys.argv) > 1 else _default_sample_video()
    print(f"Sample video: {video_path}")

    summary = run_face_landmarker_on_video(video_path)

    print(f"Frames processed: {summary['frames_processed']}")
    print(f"Frames with a face detected: {summary['frames_with_face']}")
    print(f"Landmarks per detected face: {summary['landmark_count']}")

    if summary["frames_with_face"] == 0:
        print("FAILED: no face detected in any frame.")
        sys.exit(1)

    print("Phase 1 test passed: face detected and landmarks extracted.")


if __name__ == "__main__":
    main()

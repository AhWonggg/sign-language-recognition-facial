"""Debug visualization for the crop-before-detect preprocessing step.

For a handful of sample frames per clip, saves a 2x2 panel image showing:
  1. the original frame
  2. the original frame with the crop region boxed
  3. the resized (FACE_CROP_SIZE x FACE_CROP_SIZE) crop MediaPipe actually
     sees
  4. that resized crop with detected landmarks drawn on it

This is a visual sanity check only - it does not save any numerical data.
See src/preprocessing/extract_facial_landmarks.py for the production
pipeline and src/preprocessing/compare_crop_detection.py for the
quantitative before/after comparison.

Input:  data/processed/clips/*.mp4
Output: outputs/face_crop_debug/<clip_id>/frame_<NNN>.png

Usage:
    python -m src.preprocessing.visualize_face_crop_debug --video data/processed/clips/xxx.mp4
    python -m src.preprocessing.visualize_face_crop_debug --clips=clip_id_a,clip_id_b --num-frames 5

Note: How2Sign clip_ids often start with "-" (they're YouTube video IDs), so
--clips takes one comma-separated string rather than argparse nargs="+" -
otherwise a leading "-" gets parsed as an option flag.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src import config
from src.capture import draw_landmarks
from src.face_features import FaceLandmarkerModel
from src.frame_preprocessing import crop_and_resize

DEFAULT_NUM_FRAMES = 3
CELL_SIZE = (480, 480)  # (width, height) each panel is letterboxed into
BOX_COLOR = (0, 255, 0)
LABEL_BG = (0, 0, 0)
LABEL_FG = (255, 255, 255)
NO_FACE_COLOR = (0, 0, 255)


def _select_frame_indices(total_frames: int, num_frames: int) -> list[int]:
    """Evenly spaced frame indices across the clip, including the first and
    last frame (mirrors visualize_landmarks.py's sampling strategy)."""
    if total_frames <= 0:
        return []
    if total_frames <= num_frames:
        return list(range(total_frames))
    return sorted(set(np.linspace(0, total_frames - 1, num=num_frames, dtype=int).tolist()))


def _fit_into_cell(img: np.ndarray, cell_size: tuple[int, int] = CELL_SIZE) -> np.ndarray:
    """Resizes `img` to fit inside `cell_size` preserving aspect ratio,
    letterboxed onto a black canvas of exactly `cell_size`."""
    cell_w, cell_h = cell_size
    height, width = img.shape[:2]
    scale = min(cell_w / width, cell_h / height)
    new_w, new_h = max(1, int(width * scale)), max(1, int(height * scale))
    resized = cv2.resize(img, (new_w, new_h))

    canvas = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
    x_off, y_off = (cell_w - new_w) // 2, (cell_h - new_h) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


def _label(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), LABEL_BG, -1)
    cv2.putText(img, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, LABEL_FG, 1, cv2.LINE_AA)
    return img


def build_debug_panel(frame_bgr: np.ndarray, model: FaceLandmarkerModel, timestamp_ms: int) -> np.ndarray:
    """Runs detection on the cropped/resized frame and composes the 2x2
    debug panel described in the module docstring for one video frame."""
    resized, (x0, y0, x1, y1) = crop_and_resize(frame_bgr)

    boxed_original = frame_bgr.copy()
    cv2.rectangle(boxed_original, (x0, y0), (x1, y1), BOX_COLOR, 3)

    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    result = model.detect(rgb, timestamp_ms)

    landmarked = resized.copy()
    if result.face_landmarks:
        draw_landmarks(landmarked, result.face_landmarks[0])
        status = f"DETECTED ({len(result.face_landmarks[0])} pts)"
    else:
        cv2.putText(
            landmarked, "NO FACE DETECTED", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, NO_FACE_COLOR, 2, cv2.LINE_AA
        )
        status = "NO FACE DETECTED"

    panels = [
        _label(_fit_into_cell(frame_bgr), "1. Original frame"),
        _label(_fit_into_cell(boxed_original), "2. Crop region"),
        _label(_fit_into_cell(resized), "3. Resized detection frame"),
        _label(_fit_into_cell(landmarked), f"4. Landmarks: {status}"),
    ]

    top_row = cv2.hconcat(panels[:2])
    bottom_row = cv2.hconcat(panels[2:])
    return cv2.vconcat([top_row, bottom_row])


def visualize_video(
    video_path: Path,
    output_dir: Path = config.FACE_CROP_DEBUG_DIR,
    num_frames: int = DEFAULT_NUM_FRAMES,
) -> list[Path]:
    """Draws the 4-panel debug composite for `num_frames` evenly-spaced
    frames of one clip and saves them under
    output_dir/<clip_id>/frame_<NNN>.png. Returns the list of saved paths."""
    video_path = Path(video_path)
    clip_id = video_path.stem
    clip_output_dir = Path(output_dir) / clip_id
    clip_output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or config.FPS_DEFAULT

    frames: list[np.ndarray] = []
    while True:
        success, frame = capture.read()
        if not success:
            break
        frames.append(frame)
    capture.release()

    target_indices = set(_select_frame_indices(len(frames), num_frames))

    # MediaPipe's VIDEO mode tracks the face ROI from one call to the next,
    # so every frame must be run through detection in order - even the ones
    # we don't save a panel for (see visualize_landmarks.py for the same
    # constraint).
    saved_paths: list[Path] = []
    with FaceLandmarkerModel(running_mode="VIDEO") as model:
        for frame_idx, frame in enumerate(frames):
            timestamp_ms = int(1000 * frame_idx / fps)

            if frame_idx not in target_indices:
                resized, _ = crop_and_resize(frame)
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                model.detect(rgb, timestamp_ms)
                continue

            panel = build_debug_panel(frame, model, timestamp_ms)
            output_path = clip_output_dir / f"frame_{frame_idx + 1:03d}.png"
            cv2.imwrite(str(output_path), panel)
            saved_paths.append(output_path)

    return saved_paths


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize the crop-before-detect debug panel")
    parser.add_argument("--video", help="Path to a single video file")
    parser.add_argument(
        "--clips", help="Comma-separated clip_ids, looked up in data/processed/clips (use --clips=id1,id2)"
    )
    parser.add_argument("--num-frames", type=int, default=DEFAULT_NUM_FRAMES)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if args.video:
        video_paths = [Path(args.video)]
    elif args.clips:
        video_paths = [config.DATA_CLIPS_DIR / f"{clip_id}.mp4" for clip_id in args.clips.split(",")]
    else:
        raise SystemExit("Pass --video <path> for one clip or --clips=<clip_id,...> for several.")

    for video_path in video_paths:
        saved_paths = visualize_video(video_path, num_frames=args.num_frames)
        print(f"{video_path.name}: {len(saved_paths)} debug panels")
        for path in saved_paths:
            print(f"  {path}")


if __name__ == "__main__":
    main()

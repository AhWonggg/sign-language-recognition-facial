"""Deployment-validation dataset prep for the real-world demo recordings
(20 videos, 10 WLASL300 words x 2 conditions each, recorded separately from
WLASL300 for Milestone 7 live-pipeline validation - NOT used for training or
fine-tuning).

Filename convention: <WordMeaning>_<Lighting>_<CameraAngle>_<HandPosition>.mp4
e.g. Eat_normal_front_normal.mp4, Like_Dim_front_normal.mp4.

Does three things:
1. Inventories every video (probing duration/resolution/fps with OpenCV, the
   same library the project's inference pipeline already depends on) and
   writes data/metadata/demo_dataset_manifest.csv.
2. Copies (never moves - the source lives outside the repo and is the only
   copy) each video into data/raw/demo_dataset/<Word>/<original_filename>.mp4,
   preserving the original filename exactly.
3. Writes a per-word condition-coverage summary to
   data/metadata/demo_dataset_summary.csv.

A filename is flagged AMBIGUOUS (not guessed) when a token doesn't belong to
its slot's known vocabulary - e.g. "Bright" (a Lighting value) appearing in
the HandPosition slot.

Usage:
    python scripts/prepare_demo_dataset.py
    python scripts/prepare_demo_dataset.py --source "/path/to/recorded/demo/videos"
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import pandas as pd

from src import config

# Points to the local folder of self-recorded demo videos, outside this
# repository. Override with the WLASL_DEMO_SOURCE env var or --source.
DEFAULT_SOURCE = Path(os.environ.get("WLASL_DEMO_SOURCE", "../demo_dataset_source"))
DEST_ROOT = config.PROJECT_ROOT / "data" / "raw" / "demo_dataset"
MANIFEST_PATH = config.PROJECT_ROOT / "data" / "metadata" / "demo_dataset_manifest.csv"
SUMMARY_PATH = config.PROJECT_ROOT / "data" / "metadata" / "demo_dataset_summary.csv"

KNOWN_LIGHTING = {"normal", "dim", "bright"}
KNOWN_CAMERA_ANGLE = {"front", "left", "right"}
KNOWN_HAND_POSITION = {"normal", "close", "far", "occluded", "occlusion"}


def parse_filename(stem: str) -> tuple[str, str, str, str, str]:
    """Returns (word_label, lighting, camera_angle, hand_position, validation_status)."""
    tokens = stem.split("_")
    if len(tokens) != 4:
        return (stem, "", "", "", f"AMBIGUOUS - expected 4 underscore-separated tokens, found {len(tokens)}")

    word, lighting_raw, camera_raw, handpos_raw = tokens
    lighting = lighting_raw.capitalize()
    camera_angle = camera_raw.lower()
    hand_position = handpos_raw.capitalize()

    problems = []
    if lighting_raw.lower() not in KNOWN_LIGHTING:
        problems.append(f"lighting token '{lighting_raw}' not in {sorted(KNOWN_LIGHTING)}")
    if camera_raw.lower() not in KNOWN_CAMERA_ANGLE:
        problems.append(f"camera-angle token '{camera_raw}' not in {sorted(KNOWN_CAMERA_ANGLE)}")
    if handpos_raw.lower() not in KNOWN_HAND_POSITION:
        problems.append(
            f"hand-position token '{handpos_raw}' not in {sorted(KNOWN_HAND_POSITION)} "
            f"(looks like a {'lighting' if handpos_raw.lower() in KNOWN_LIGHTING else 'unknown'} value in the wrong slot)"
        )

    status = "OK" if not problems else "AMBIGUOUS - " + "; ".join(problems)
    return word, lighting, camera_angle, hand_position, status


def probe_video(path: Path) -> tuple[float, str, float]:
    """Returns (duration_seconds, "WxH" resolution, fps) via OpenCV."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps else 0.0
    finally:
        cap.release()
    return round(duration, 3), f"{width}x{height}", round(fps, 3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_videos = sorted(args.source.glob("*.mp4"))
    if not source_videos:
        raise SystemExit(f"No .mp4 files found under {args.source}")

    print(f"Found {len(source_videos)} videos under {args.source}")

    rows = []
    for src_path in source_videos:
        word, lighting, camera_angle, hand_position, status = parse_filename(src_path.stem)
        duration, resolution, fps = probe_video(src_path)

        dest_dir = DEST_ROOT / word
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / src_path.name
        shutil.copy2(src_path, dest_path)

        rows.append(
            {
                "video_path": str(dest_path.relative_to(config.PROJECT_ROOT)).replace("\\", "/"),
                "word_label": word,
                "lighting_condition": lighting,
                "camera_angle": camera_angle,
                "hand_position": hand_position,
                "duration_seconds": duration,
                "resolution": resolution,
                "fps": fps,
                "validation_status": status,
            }
        )
        flag = "  <-- FLAGGED" if status != "OK" else ""
        print(f"  {src_path.name}: {status}{flag}")

    manifest_df = pd.DataFrame(rows).sort_values(["word_label", "video_path"]).reset_index(drop=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(MANIFEST_PATH, index=False)
    print(f"\nManifest saved: {MANIFEST_PATH} ({len(manifest_df)} rows)")

    summary_rows = []
    for word, group in manifest_df.groupby("word_label"):
        is_normal = (
            (group["lighting_condition"] == "Normal")
            & (group["camera_angle"] == "front")
            & (group["hand_position"] == "Normal")
        )
        summary_rows.append(
            {
                "word": word,
                "videos": len(group),
                "normal_available": "Yes" if is_normal.any() else "No",
                "variant_available": "Yes" if (~is_normal).any() else "No",
            }
        )
    summary_df = pd.DataFrame(summary_rows).sort_values("word").reset_index(drop=True)
    summary_df.to_csv(SUMMARY_PATH, index=False)
    print(f"Summary saved: {SUMMARY_PATH} ({len(summary_df)} words)")

    n_ambiguous = (manifest_df["validation_status"] != "OK").sum()
    if n_ambiguous:
        print(f"\n{n_ambiguous} file(s) flagged AMBIGUOUS - see validation_status column, not auto-corrected.")


if __name__ == "__main__":
    main()

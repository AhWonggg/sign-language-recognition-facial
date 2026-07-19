"""Prepares (but does not execute) a manifest for extracting only the
selected How2Sign video clips out of the full raw video set.

Input:  data/metadata/selected_sentences.csv
Output: data/metadata/selected_video_clips.csv
        reports/preprocessing/dataset_analysis/ffmpeg_commands.txt (optional, with --write-commands)

This intentionally does NOT download or cut any video — How2Sign videos
must be obtained separately under its own license/terms. This script only
turns the sentence selection into a clip list, and optionally into
ready-to-run (but not auto-executed) ffmpeg commands.

Usage:
    python -m src.preprocessing.extract_video_clips
    python -m src.preprocessing.extract_video_clips --write-commands
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src import config

DEFAULT_INPUT = config.DATA_METADATA_DIR / "selected_sentences.csv"
DEFAULT_OUTPUT = config.DATA_METADATA_DIR / "selected_video_clips.csv"
DEFAULT_COMMANDS_OUTPUT = config.DATASET_REPORT_DIR / "ffmpeg_commands.txt"
DEFAULT_CLIP_DIR = config.DATA_PROCESSED_DIR / "clips"

RAW_VIDEO_EXTENSION = ".mp4"
REQUIRED_COLUMNS = {"VIDEO_ID", "START_REALIGNED", "END_REALIGNED", "SENTENCE", "CATEGORY"}
MANIFEST_COLUMNS = ["VIDEO_ID", "START_TIME", "END_TIME", "SENTENCE", "CATEGORY"]


def load_selected_sentences(csv_path: Path | str) -> pd.DataFrame:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Selected-sentence file not found: {csv_path}\n"
            "Run `python -m src.preprocessing.filter_how2sign` first."
        )
    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")
    return df


def build_clip_manifest(df: pd.DataFrame) -> pd.DataFrame:
    """Renames How2Sign's own START_REALIGNED/END_REALIGNED columns to the
    generic START_TIME/END_TIME schema requested for the clip manifest."""
    manifest = df.rename(columns={"START_REALIGNED": "START_TIME", "END_REALIGNED": "END_TIME"})
    return manifest[MANIFEST_COLUMNS]


def build_ffmpeg_command(video_id: str, start: float, end: float, raw_dir: Path, clip_dir: Path, index: int) -> str:
    """One ffmpeg trim command per selected sentence. Uses `-c copy` (no
    re-encode) for speed; drop that flag if you need frame-accurate cuts."""
    source = raw_dir / f"{video_id}{RAW_VIDEO_EXTENSION}"
    destination = clip_dir / f"{video_id}_{index:05d}.mp4"
    return f'ffmpeg -ss {start:.2f} -to {end:.2f} -i "{source}" -c copy -y "{destination}"'


def write_ffmpeg_commands(manifest: pd.DataFrame, raw_dir: Path, clip_dir: Path, output_path: Path) -> None:
    lines = [
        build_ffmpeg_command(row.VIDEO_ID, row.START_TIME, row.END_TIME, raw_dir, clip_dir, i)
        for i, row in enumerate(manifest.itertuples(index=False))
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def save_manifest(manifest: pd.DataFrame, output_path: Path) -> None:
    if manifest.empty:
        raise ValueError("Clip manifest is empty — check the selected-sentence CSV.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_path, index=False)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a How2Sign video-clip extraction manifest")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--raw-dir", default=str(config.DATA_RAW_DIR), help="Where full How2Sign videos live once downloaded")
    parser.add_argument("--clip-dir", default=str(DEFAULT_CLIP_DIR), help="Where extracted clips should be written")
    parser.add_argument("--commands-output", default=str(DEFAULT_COMMANDS_OUTPUT))
    parser.add_argument("--write-commands", action="store_true", help="Also write a ready-to-run ffmpeg command list")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    df = load_selected_sentences(args.input)
    manifest = build_clip_manifest(df)
    save_manifest(manifest, Path(args.output))
    print(f"Saved clip manifest ({len(manifest)} clips) to {args.output}")

    if args.write_commands:
        write_ffmpeg_commands(manifest, Path(args.raw_dir), Path(args.clip_dir), Path(args.commands_output))
        print(f"Saved ffmpeg commands to {args.commands_output}")


if __name__ == "__main__":
    main()

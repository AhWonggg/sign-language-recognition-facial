"""Applies the same video-level quality checks as
scripts/build_extraction_readiness_report.py (archived WLASL quality policy, docs/PROJECT_DOCUMENTATION.md §12.1)
to the WLASL300 subset, ahead of copying videos into this repo and running
extraction.

Probes videos directly in the SOURCE repo's dataset/videos/ (where
scripts/download_wlasl300_subset.py in the external WLASL source repo landed
them) - this runs before Phase 5's copy step, matching the migration plan's
Phase 4 -> Phase 5 order. Does not delete or move anything; failed videos are
marked via exclude_reason, not removed, so downstream phases can still see
them.

Usage:
    python scripts/build_wlasl300_quality_report.py
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

# Points to a local clone of the external WLASL source repo (dxli94/WLASL),
# not part of this repository. Override with the WLASL_SOURCE_ROOT env var.
SOURCE_VIDEOS_DIR = Path(os.environ.get("WLASL_SOURCE_ROOT", "../WLASL")) / "dataset" / "videos"

TOO_SHORT_FRAMES = 8
TOO_LONG_FRAMES = 300

METADATA_CSV = config.DATA_METADATA_DIR / "wlasl300_metadata.csv"
OUT_DIR = config.PREPROCESSING_REPORTS_DIR
QUALITY_REPORT_CSV = OUT_DIR / "wlasl300_quality_report.csv"


def probe(video_id: str) -> dict:
    path = SOURCE_VIDEOS_DIR / f"{video_id}.mp4"
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {
            "video_id": video_id,
            "readable": False,
            "frame_count": 0,
            "fps": None,
            "resolution": None,
        }
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {
        "video_id": video_id,
        "readable": True,
        "frame_count": frame_count,
        "fps": round(fps, 3) if fps else 0.0,
        "resolution": f"{width}x{height}",
    }


def main() -> None:
    meta = pd.read_csv(METADATA_CSV, dtype=str)
    meta["exists"] = meta["exists"].astype(str)

    # Refresh exists against current on-disk state (the download job may have
    # finished more videos than the CSV last snapshot had).
    meta["exists"] = meta["video_id"].apply(lambda vid: (SOURCE_VIDEOS_DIR / f"{vid}.mp4").is_file())
    downloaded = meta[meta["exists"]].copy()

    probes = [probe(vid) for vid in downloaded["video_id"]]
    probe_df = pd.DataFrame(probes)

    df = downloaded.merge(probe_df, on="video_id", how="left")

    modal_resolution = Counter(df["resolution"].dropna()).most_common(1)[0][0] if len(df) else None

    df["hard_fail"] = (~df["readable"]) | (df["frame_count"] <= 0) | (df["fps"].fillna(0) <= 0)
    df["too_short"] = (~df["hard_fail"]) & (df["frame_count"] < TOO_SHORT_FRAMES)
    df["too_long"] = (~df["hard_fail"]) & (df["frame_count"] > TOO_LONG_FRAMES)
    df["resolution_anomaly"] = df["resolution"] != modal_resolution
    df["review_flag"] = df["too_long"] & df["resolution_anomaly"]

    df["exclude_reason"] = ""
    df.loc[df["hard_fail"], "exclude_reason"] = "hard_fail: unreadable/zero frames/invalid fps"
    df.loc[df["too_short"] & (df["exclude_reason"] == ""), "exclude_reason"] = (
        f"too_short: frame_count < {TOO_SHORT_FRAMES}"
    )
    df.loc[df["too_long"] & (df["exclude_reason"] == ""), "exclude_reason"] = (
        f"too_long: frame_count > {TOO_LONG_FRAMES} (needs manual approval)"
    )

    QUALITY_REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(QUALITY_REPORT_CSV, index=False)

    usable = df[df["exclude_reason"] == ""]

    print("=" * 60)
    print("WLASL300 QUALITY FILTERING (downloaded videos only)")
    print("=" * 60)
    print(f"Total WLASL300 instances (metadata): {len(meta)}")
    print(f"Downloaded so far:                   {len(df)}")
    print(f"Modal resolution:                    {modal_resolution}")
    print(f"Hard fail (unreadable/etc):           {int(df['hard_fail'].sum())}")
    print(f"Too short (<{TOO_SHORT_FRAMES} frames):                {int(df['too_short'].sum())}")
    print(f"Too long (>{TOO_LONG_FRAMES} frames):                {int(df['too_long'].sum())}")
    print(f"Usable for extraction:                {len(usable)}")
    print("=" * 60)
    print(f"Quality report: {QUALITY_REPORT_CSV}")


if __name__ == "__main__":
    main()

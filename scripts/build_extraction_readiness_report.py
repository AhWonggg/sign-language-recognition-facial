"""Applies the archived WLASL quality policy's (docs/PROJECT_DOCUMENTATION.md §12.1) video-level and temporal checks to
every downloaded WLASL video and produces a full-corpus readiness report and
a proposed exclusion list, ahead of full extraction (Task 4 deliverable).

Does not run the face/hand/pose pipeline and does not touch dataset/videos
or dataset/processed - this only reads video container metadata (frame
count, fps, resolution) via OpenCV, which is cheap enough to run over the
full downloaded set.

Usage:
    python scripts/build_extraction_readiness_report.py
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

TOO_SHORT_FRAMES = 8
TOO_LONG_FRAMES = 300

OUT_DIR = config.PREPROCESSING_REPORTS_DIR
READINESS_CSV = OUT_DIR / "full_corpus_readiness.csv"
EXCLUSIONS_CSV = OUT_DIR / "proposed_exclusions.csv"


def probe(video_id: str) -> dict:
    path = config.DATA_VIDEOS_DIR / f"{video_id}.mp4"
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
    meta = pd.read_csv(config.DATA_METADATA_DIR / "wlasl_metadata_updated.csv", dtype=str)
    downloaded = meta[meta["exists"] == "True"].copy()

    probes = [probe(vid) for vid in downloaded["video_id"]]
    probe_df = pd.DataFrame(probes)

    df = downloaded.merge(probe_df, on="video_id", how="left")

    modal_resolution = Counter(df["resolution"].dropna()).most_common(1)[0][0]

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

    df.to_csv(READINESS_CSV, index=False)

    excluded = df[df["exclude_reason"] != ""].copy()
    excluded[["video_id", "gloss", "split", "frame_count", "fps", "resolution", "exclude_reason"]].to_csv(
        EXCLUSIONS_CSV, index=False
    )

    usable = df[df["exclude_reason"] == ""]

    print("=" * 60)
    print("FULL-CORPUS EXTRACTION READINESS (downloaded videos only)")
    print("=" * 60)
    print(f"Downloaded videos evaluated: {len(df)}")
    print(f"Modal resolution:            {modal_resolution}")
    print(f"Hard fail (unreadable/etc):  {int(df['hard_fail'].sum())}")
    print(f"Too short (<{TOO_SHORT_FRAMES} frames):       {int(df['too_short'].sum())}")
    print(f"Too long (>{TOO_LONG_FRAMES} frames):       {int(df['too_long'].sum())}")
    print(f"  of which resolution-anomalous (review-flagged): {int(df['review_flag'].sum())}")
    print(f"Proposed exclusions (total):  {len(excluded)}")
    print(f"Usable for full extraction:   {len(usable)}")
    print("=" * 60)
    print(f"Readiness report: {READINESS_CSV}")
    print(f"Exclusion list:   {EXCLUSIONS_CSV}")


if __name__ == "__main__":
    main()

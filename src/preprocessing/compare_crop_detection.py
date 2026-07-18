"""Before/after comparison of MediaPipe face-detection rate with vs without
the crop-before-detect preprocessing step (src/frame_preprocessing.py).

"Before" detection rates come straight from
data/metadata/facial_landmark_manifest.csv, which was produced by the
full-frame (uncropped) Phase 2 extraction run using the exact same
extract_landmarks_from_video() code path this script re-runs with cropping
enabled for "after" - so the two numbers are directly comparable.

This is a validation step, not the full Phase 6A re-extraction: it only
reads existing clips and a small sample of them, and writes a comparison
report. It never touches data/features/facial_landmarks or the production
manifest.

Input:  data/processed/clips/*.mp4 (only the sampled clips)
        data/metadata/facial_landmark_manifest.csv (for "before" rates)
Output: reports/preprocessing/face_crop_comparison.csv
        outputs/face_crop_debug/<clip_id>/ (if --visualize-samples > 0)

Usage:
    python -m src.preprocessing.compare_crop_detection
    python -m src.preprocessing.compare_crop_detection --num-per-group 10 --visualize-samples 2
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from src import config
from src.preprocessing.extract_facial_landmarks import extract_landmarks_from_video

COMPARISON_REPORT_PATH = config.PREPROCESSING_REPORTS_DIR / "face_crop_comparison.csv"

REPORT_COLUMNS = [
    "clip_id",
    "group",
    "total_frames",
    "detected_before",
    "rate_before",
    "detected_after",
    "rate_after",
    "improvement",
]


@dataclass
class ComparisonRow:
    clip_id: str
    group: str  # "previously_failed" | "previously_successful"
    total_frames: int
    detected_before: int
    rate_before: float
    detected_after: int
    rate_after: float
    improvement: float


def _load_manifest() -> pd.DataFrame:
    df = pd.read_csv(config.FACIAL_LANDMARK_MANIFEST_PATH)
    return df[df["status"] == "success"].copy()


def select_clips(num_per_group: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (failed_clips, successful_clips), each up to `num_per_group`
    rows from the manifest: clips with detection_rate == 0 ("previously
    failed") and the clips with the highest detection_rate ("previously
    successful")."""
    df = _load_manifest()
    failed = df[df["detection_rate"] == 0].sort_values("clip_id").head(num_per_group)
    successful = df.sort_values("detection_rate", ascending=False).head(num_per_group)
    return failed, successful


def _compare_one(clip_id: str, rate_before: float, total_frames_before: int, group: str) -> ComparisonRow:
    video_path = config.DATA_CLIPS_DIR / f"{clip_id}.mp4"
    _landmarks, total_frames, detected_after = extract_landmarks_from_video(video_path, crop_enabled=True)
    rate_after = round(detected_after / total_frames, 4) if total_frames else 0.0
    detected_before = round(rate_before * total_frames_before)

    return ComparisonRow(
        clip_id=clip_id,
        group=group,
        total_frames=total_frames,
        detected_before=detected_before,
        rate_before=round(float(rate_before), 4),
        detected_after=detected_after,
        rate_after=rate_after,
        improvement=round(rate_after - float(rate_before), 4),
    )


def run_comparison(num_per_group: int = 10) -> list[ComparisonRow]:
    failed, successful = select_clips(num_per_group)

    rows: list[ComparisonRow] = []
    for _, r in failed.iterrows():
        rows.append(_compare_one(r["clip_id"], r["detection_rate"], r["total_frames"], "previously_failed"))
    for _, r in successful.iterrows():
        rows.append(_compare_one(r["clip_id"], r["detection_rate"], r["total_frames"], "previously_successful"))

    return rows


def write_report(rows: list[ComparisonRow], report_path: Path = COMPARISON_REPORT_PATH) -> None:
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def summarize(rows: list[ComparisonRow]) -> dict:
    n = len(rows)
    avg_improvement = sum(r.improvement for r in rows) / n if n else 0.0
    zero_before = sum(1 for r in rows if r.rate_before == 0)
    zero_after = sum(1 for r in rows if r.rate_after == 0)
    still_failing = [r.clip_id for r in rows if r.rate_after == 0]

    return {
        "num_clips": n,
        "avg_improvement": round(avg_improvement, 4),
        "zero_detection_before": zero_before,
        "zero_detection_after": zero_after,
        "still_failing": still_failing,
    }


def _visualize_samples(failed: pd.DataFrame, successful: pd.DataFrame, num_samples: int) -> None:
    # Imported lazily: visualize_face_crop_debug pulls in FaceLandmarkerModel
    # and cv2 drawing helpers this script doesn't otherwise need.
    from src.preprocessing.visualize_face_crop_debug import visualize_video

    sample_clip_ids = (
        failed["clip_id"].head(num_samples).tolist() + successful["clip_id"].head(num_samples).tolist()
    )
    for clip_id in sample_clip_ids:
        video_path = config.DATA_CLIPS_DIR / f"{clip_id}.mp4"
        saved = visualize_video(video_path)
        print(f"  Debug panels for {clip_id}: {len(saved)} saved to {config.FACE_CROP_DEBUG_DIR / clip_id}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare face detection rate before/after crop-before-detect")
    parser.add_argument("--num-per-group", type=int, default=10)
    parser.add_argument(
        "--visualize-samples",
        type=int,
        default=0,
        help="Also save N debug panels per group to outputs/face_crop_debug/",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    rows = run_comparison(args.num_per_group)
    write_report(rows)
    summary = summarize(rows)

    print(
        f"Compared {summary['num_clips']} clips "
        f"({args.num_per_group} previously-failed + {args.num_per_group} previously-successful)"
    )
    print(f"Average detection-rate improvement: {summary['avg_improvement']:+.1%}")
    print(f"Zero-detection clips before: {summary['zero_detection_before']}")
    print(f"Zero-detection clips after:  {summary['zero_detection_after']}")
    if summary["still_failing"]:
        print("Clips still failing (0% detection after crop):")
        for clip_id in summary["still_failing"]:
            print(f"  {clip_id}")
    else:
        print("No clips still failing after crop.")
    print(f"Report written to {COMPARISON_REPORT_PATH}")

    if args.visualize_samples:
        print(f"\nSaving debug panels for {args.visualize_samples} clip(s) per group...")
        failed, successful = select_clips(args.num_per_group)
        _visualize_samples(failed, successful, args.visualize_samples)


if __name__ == "__main__":
    main()

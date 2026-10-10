"""MediaPipe landmark extraction and detection report for the custom 10-word
dataset (WLASL + ASL Citizen) - the counterpart of
scripts/run_wlasl300_extraction.py, writing to its own
dataset/processed/custom10/ tree.

Runs the same four unchanged stages as the earlier runners (facial landmarks
-> facial features, hand+pose landmarks -> hand+pose features) over every
clip in dataset/metadata/custom10_samples.csv, including the clips that are
excluded from training, so that every sample is accounted for. Each stage is
resume-safe: a clip whose output already exists is skipped.

The detection report is computed from the raw landmark arrays on disk, one
row per clip, with hands and face reported separately:

    hand_frames / face_frames   frames with a real (non-zero-filled) detection
    hand_span_frames / hand_rate_in_span   frames from the first to the last
        hand detection, and the share of those with a hand - separates "hands
        not in view yet / any more" at the ends of a clip from dropouts mid-sign
    hand_detected / face_detected          at least one such frame
    hand_reliable / face_reliable          >= config.CUSTOM10_RELIABLE_DETECTION_RATE of frames
    status   both | hand_only | face_only | neither | error

A frame with no detection stays zero-filled and is counted as not detected;
nothing is interpolated or invented. "Face detected" means MediaPipe located
a face mesh - it says nothing about which expression the face shows.

Outputs:
    dataset/processed/custom10/landmarks/{face,hand,pose}/<video_id>.npy
    dataset/processed/custom10/{face,hand,pose}/<video_id>.npy
    dataset/metadata/custom10_*_manifest.csv
    outputs/custom10/detection_report.csv      one row per clip
    outputs/custom10/detection_summary.json    totals, by source, by word

Usage:
    python scripts/run_custom10_extraction.py                # run (resume-safe) + report
    python scripts/run_custom10_extraction.py --limit 5      # small batch
    python scripts/run_custom10_extraction.py --report-only  # rebuild the report from disk
    python scripts/run_custom10_extraction.py --overwrite    # force reprocessing
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, custom10
from src.face_features import is_valid_frame
from src.hand_pose_features import is_valid_hand, is_valid_pose
from src.preprocessing import (
    extract_facial_features,
    extract_facial_landmarks,
    extract_hand_pose_features,
    extract_hand_pose_landmarks,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

META = config.DATA_METADATA_DIR
REPORTS = config.PREPROCESSING_REPORTS_DIR

REPORT_COLUMNS = [
    "video_id",
    "source",
    "gloss",
    "split",
    "included",
    "frames",
    "hand_frames",
    "left_hand_frames",
    "right_hand_frames",
    "face_frames",
    "pose_frames",
    "both_frames",
    "hand_rate",
    "face_rate",
    "pose_rate",
    "both_rate",
    "hand_span_frames",
    "hand_rate_in_span",
    "hand_detected",
    "face_detected",
    "hand_reliable",
    "face_reliable",
    "status",
    "error",
]


def run_pipeline(video_ids: list[str], overwrite: bool) -> dict[str, str]:
    """Runs the four extraction stages. Returns video_id -> error message for
    every clip a stage failed on (the stages never raise per clip)."""
    video_paths = [custom10.video_path_for(vid) for vid in video_ids]
    errors: dict[str, str] = {}

    logger.info("--- Stage 1/4: facial landmark extraction (%d clips) ---", len(video_paths))
    face_results = extract_facial_landmarks.process_videos(
        video_paths,
        output_dir=config.CUSTOM10_FACIAL_LANDMARKS_DIR,
        manifest_path=META / "custom10_facial_landmark_manifest.csv",
        errors_path=REPORTS / "custom10_facial_landmark_errors.csv",
        overwrite=overwrite,
    )
    for result in face_results:
        if result.status == "error":
            errors[result.clip_id] = f"face landmarks: {result.error}"

    logger.info("--- Stage 2/4: facial feature engineering ---")
    extract_facial_features.process_landmark_files(
        [config.CUSTOM10_FACIAL_LANDMARKS_DIR / f"{vid}.npy" for vid in video_ids if vid not in errors],
        output_dir=config.CUSTOM10_FACE_FEATURES_DIR,
        manifest_path=META / "custom10_facial_feature_manifest.csv",
        errors_path=REPORTS / "custom10_facial_feature_errors.csv",
        overwrite=overwrite,
    )

    logger.info("--- Stage 3/4: hand + pose landmark extraction ---")
    hand_results, _pose_results = extract_hand_pose_landmarks.process_videos(
        video_paths,
        hand_output_dir=config.CUSTOM10_HAND_LANDMARKS_DIR,
        pose_output_dir=config.CUSTOM10_POSE_LANDMARKS_DIR,
        hand_manifest_path=META / "custom10_hand_landmark_manifest.csv",
        pose_manifest_path=META / "custom10_pose_landmark_manifest.csv",
        hand_errors_path=REPORTS / "custom10_hand_landmark_errors.csv",
        pose_errors_path=REPORTS / "custom10_pose_landmark_errors.csv",
        overwrite=overwrite,
    )
    hand_failed = set()
    for result in hand_results:
        if result.status == "error":
            hand_failed.add(result.clip_id)
            errors[result.clip_id] = "; ".join(filter(None, [errors.get(result.clip_id), f"hand/pose landmarks: {result.error}"]))

    logger.info("--- Stage 4/4: hand + pose feature engineering ---")
    extract_hand_pose_features.process_clips(
        [vid for vid in video_ids if vid not in hand_failed],
        hand_landmark_dir=config.CUSTOM10_HAND_LANDMARKS_DIR,
        pose_landmark_dir=config.CUSTOM10_POSE_LANDMARKS_DIR,
        hand_output_dir=config.CUSTOM10_HAND_FEATURES_DIR,
        pose_output_dir=config.CUSTOM10_POSE_FEATURES_DIR,
        hand_manifest_path=META / "custom10_hand_feature_manifest.csv",
        pose_manifest_path=META / "custom10_pose_feature_manifest.csv",
        hand_errors_path=REPORTS / "custom10_hand_feature_errors.csv",
        pose_errors_path=REPORTS / "custom10_pose_feature_errors.csv",
        overwrite=overwrite,
    )
    return errors


def detection_row(sample: dict, stage_error: str = "") -> dict:
    """Per-clip detection counts, read straight from the raw landmark arrays."""
    video_id = sample["video_id"]
    row = {col: "" for col in REPORT_COLUMNS}
    row.update(
        video_id=video_id,
        source=sample["source"],
        gloss=sample["gloss"] or sample["source_gloss"],
        split=sample["split"],
        included=sample["included"],
    )
    face_path = config.CUSTOM10_FACIAL_LANDMARKS_DIR / f"{video_id}.npy"
    hand_path = config.CUSTOM10_HAND_LANDMARKS_DIR / f"{video_id}.npy"
    pose_path = config.CUSTOM10_POSE_LANDMARKS_DIR / f"{video_id}.npy"

    try:
        missing = [p.parent.name for p in (face_path, hand_path, pose_path) if not p.exists()]
        if missing:
            raise FileNotFoundError(stage_error or f"no landmark output for: {', '.join(missing)} (not processed yet?)")
        face = np.load(face_path)
        hands = np.load(hand_path)
        pose = np.load(pose_path)
        if not (face.shape[0] == hands.shape[0] == pose.shape[0]):
            raise ValueError(f"frame count mismatch: face={face.shape[0]} hand={hands.shape[0]} pose={pose.shape[0]}")
        frames = int(hands.shape[0])
        if frames == 0:
            raise ValueError("clip decoded to zero frames")

        left = np.array([is_valid_hand(hands[i, 0]) for i in range(frames)])
        right = np.array([is_valid_hand(hands[i, 1]) for i in range(frames)])
        hand = left | right
        face_ok = np.array([is_valid_frame(face[i]) for i in range(frames)])
        pose_ok = np.array([is_valid_pose(pose[i]) for i in range(frames)])
        both = hand & face_ok

        hand_idx = np.flatnonzero(hand)
        span = int(hand_idx[-1] - hand_idx[0] + 1) if len(hand_idx) else 0

        threshold = config.CUSTOM10_RELIABLE_DETECTION_RATE
        row.update(
            frames=frames,
            hand_frames=int(hand.sum()),
            left_hand_frames=int(left.sum()),
            right_hand_frames=int(right.sum()),
            face_frames=int(face_ok.sum()),
            pose_frames=int(pose_ok.sum()),
            both_frames=int(both.sum()),
            hand_rate=round(float(hand.mean()), 4),
            face_rate=round(float(face_ok.mean()), 4),
            pose_rate=round(float(pose_ok.mean()), 4),
            both_rate=round(float(both.mean()), 4),
            hand_span_frames=span,
            hand_rate_in_span=round(float(hand.sum() / span), 4) if span else 0.0,
            hand_detected=bool(hand.any()),
            face_detected=bool(face_ok.any()),
            hand_reliable=bool(hand.mean() >= threshold),
            face_reliable=bool(face_ok.mean() >= threshold),
        )
        if row["hand_detected"] and row["face_detected"]:
            row["status"] = "both"
        elif row["hand_detected"]:
            row["status"] = "hand_only"
        elif row["face_detected"]:
            row["status"] = "face_only"
        else:
            row["status"] = "neither"
    except Exception as exc:
        row.update(status="error", error=str(exc), hand_detected=False, face_detected=False, hand_reliable=False, face_reliable=False)
    return row


def _pct(count: int, total: int) -> float:
    return round(100.0 * count / total, 2) if total else 0.0


def summarize(report: pd.DataFrame) -> dict:
    """Totals for one group of clips. Percentages are of all clips in the
    group, errors included, so a failed clip lowers every rate."""
    total = len(report)
    ok = report[report["status"] != "error"]
    statuses = report["status"].value_counts().to_dict()
    frames = int(ok["frames"].sum()) if len(ok) else 0

    def count(col: str) -> int:
        return int((report[col] == True).sum())  # noqa: E712 - column holds bools and "" for errors

    both_reliable = int(((report["hand_reliable"] == True) & (report["face_reliable"] == True)).sum())  # noqa: E712
    return {
        "samples": total,
        "processed_without_error": int(len(ok)),
        "errors": int(statuses.get("error", 0)),
        "hand_detected": count("hand_detected"),
        "hand_detected_pct": _pct(count("hand_detected"), total),
        "face_detected": count("face_detected"),
        "face_detected_pct": _pct(count("face_detected"), total),
        "both_detected": int(statuses.get("both", 0)),
        "both_detected_pct": _pct(int(statuses.get("both", 0)), total),
        "hand_only": int(statuses.get("hand_only", 0)),
        "face_only": int(statuses.get("face_only", 0)),
        "neither": int(statuses.get("neither", 0)),
        "hand_reliable": count("hand_reliable"),
        "hand_reliable_pct": _pct(count("hand_reliable"), total),
        "face_reliable": count("face_reliable"),
        "face_reliable_pct": _pct(count("face_reliable"), total),
        "both_reliable": both_reliable,
        "both_reliable_pct": _pct(both_reliable, total),
        "frames": frames,
        "hand_frames": int(ok["hand_frames"].sum()) if frames else 0,
        "face_frames": int(ok["face_frames"].sum()) if frames else 0,
        "both_frames": int(ok["both_frames"].sum()) if frames else 0,
        "hand_frame_pct": _pct(int(ok["hand_frames"].sum()), frames) if frames else 0.0,
        "face_frame_pct": _pct(int(ok["face_frames"].sum()), frames) if frames else 0.0,
        "both_frame_pct": _pct(int(ok["both_frames"].sum()), frames) if frames else 0.0,
        "hand_span_frames": int(ok["hand_span_frames"].sum()) if frames else 0,
        "hand_frame_pct_within_span": _pct(int(ok["hand_frames"].sum()), int(ok["hand_span_frames"].sum())) if frames else 0.0,
        "frames_outside_hand_span_pct": _pct(frames - int(ok["hand_span_frames"].sum()), frames) if frames else 0.0,
        "min_hand_frames_in_a_clip": int(ok["hand_frames"].min()) if len(ok) else 0,
        "clips_with_fewer_than_10_hand_frames": int((ok["hand_frames"].astype(int) < 10).sum()) if len(ok) else 0,
        "mean_hand_rate": round(float(ok["hand_rate"].astype(float).mean()), 4) if len(ok) else 0.0,
        "mean_face_rate": round(float(ok["face_rate"].astype(float).mean()), 4) if len(ok) else 0.0,
    }


def build_report(samples: pd.DataFrame, stage_errors: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    rows = [detection_row(sample, stage_errors.get(sample["video_id"], "")) for sample in samples.to_dict("records")]
    report = pd.DataFrame(rows, columns=REPORT_COLUMNS)
    not_both = report[report["status"] != "both"]
    summary = {
        "reliable_detection_rate_threshold": config.CUSTOM10_RELIABLE_DETECTION_RATE,
        "definitions": {
            "detected": "at least one frame of the clip has the modality",
            "reliable": "at least the threshold fraction of the clip's frames has the modality",
            "both": "hand and face each detected in the clip; both_frames counts frames with the two together",
        },
        "all_clips": summarize(report),
        "included_clips": summarize(report[report["included"] == True]),  # noqa: E712
        "by_source": {source: summarize(group) for source, group in report.groupby("source")},
        "by_word": {word: summarize(group) for word, group in report[report["included"] == True].groupby("gloss")},  # noqa: E712
        "clips_without_both_modalities": not_both[["video_id", "source", "gloss", "status", "hand_rate", "face_rate", "error"]].to_dict("records"),
        "lowest_hand_rate": report[report["status"] != "error"]
        .assign(hand_rate=lambda d: d["hand_rate"].astype(float))
        .nsmallest(10, "hand_rate")[["video_id", "source", "gloss", "frames", "hand_rate", "face_rate"]]
        .to_dict("records"),
    }
    return report, summary


def print_summary(summary: dict) -> None:
    def line(name: str, s: dict) -> None:
        print(
            f"{name:<14} n={s['samples']:<4} hand={s['hand_detected']} ({s['hand_detected_pct']}%)  "
            f"face={s['face_detected']} ({s['face_detected_pct']}%)  both={s['both_detected']} ({s['both_detected_pct']}%)  "
            f"hand_only={s['hand_only']} face_only={s['face_only']} neither={s['neither']} errors={s['errors']}  "
            f"| reliable: hand={s['hand_reliable']} face={s['face_reliable']} both={s['both_reliable']}  "
            f"| frames: hand={s['hand_frame_pct']}% (in-span {s['hand_frame_pct_within_span']}%) "
            f"face={s['face_frame_pct']}% both={s['both_frame_pct']}%"
        )

    print("\n" + "=" * 100)
    print("CUSTOM10 DETECTION REPORT")
    print("=" * 100)
    line("all clips", summary["all_clips"])
    line("included", summary["included_clips"])
    for source, s in summary["by_source"].items():
        line(source, s)
    for word, s in summary["by_word"].items():
        line(word, s)
    print(f"Clips without both modalities: {len(summary['clips_without_both_modalities'])}")
    for clip in summary["clips_without_both_modalities"]:
        print(f"  {clip['video_id']}: {clip['status']} {clip['error']}")
    print(f"Report:  {config.CUSTOM10_DETECTION_REPORT_PATH}")
    print(f"Summary: {config.CUSTOM10_DETECTION_SUMMARY_PATH}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Custom10 MediaPipe extraction + detection report")
    parser.add_argument("--limit", type=int, help="Process only the first N clips")
    parser.add_argument("--report-only", action="store_true", help="Skip extraction, rebuild the report from disk")
    parser.add_argument("--overwrite", action="store_true", help="Force reprocessing of existing outputs")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    samples = custom10.load_samples()
    if args.limit:
        samples = samples.head(args.limit)
    video_ids = list(samples["video_id"])
    logger.info("Custom10 extraction scope: %d clips", len(video_ids))

    stage_errors: dict[str, str] = {}
    if not args.report_only:
        try:
            stage_errors = run_pipeline(video_ids, overwrite=args.overwrite)
        except KeyboardInterrupt:
            logger.warning("Interrupted - completed clips are saved; re-run to resume.")
            sys.exit(130)

    report, summary = build_report(samples, stage_errors)
    if args.limit:
        # A partial run must not replace the full report on disk.
        print_summary(summary)
        print("(--limit given: report printed only, files not written)")
        return
    config.CUSTOM10_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(config.CUSTOM10_DETECTION_REPORT_PATH, index=False)
    config.CUSTOM10_DETECTION_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_summary(summary)


if __name__ == "__main__":
    main()

"""Production full-corpus extraction runner for the 611 quality-approved WLASL videos.

Approved scope: reports/preprocessing/full_corpus_readiness.csv rows with an
empty exclude_reason (611 videos) - the 112 videos in
reports/preprocessing/proposed_exclusions.csv are skipped entirely. video_id
56556 stays in scope (valid for hand/pose) but is tagged face_quality_failed
in the log: its face_detection_rate is a MediaPipe false negative on a
clearly visible, unoccluded face, not evidence of a bad sample - see
reports/preprocessing/anomalous_video_review.md - so it is excluded only
from face-fusion experiments, never from the dataset itself.

Runs the same four pipeline stages as scripts/validate_subset_extraction.py
(facial landmarks -> facial features, hand+pose landmarks -> hand+pose
features), unchanged - no feature engineering, MediaPipe settings, or
normalization formulas are touched here. Resume support comes for free from
each stage's existing behavior (src/preprocessing/extract_*.py): a clip
whose output .npy already exists is skipped rather than reprocessed, so
re-running this script after an interruption (Ctrl+C, crash, reboot) picks
up exactly where it left off - no separate checkpoint file is needed.

Outputs:
    dataset/processed/face/<video_id>.npy   shape (frames, 20)   (unchanged)
    dataset/processed/hand/<video_id>.npy   shape (frames, 132)  (unchanged)
    dataset/processed/pose/<video_id>.npy   shape (frames, 32)   (unchanged)
    dataset/metadata/full_extraction_log.csv    per-video status for all 611
    dataset/metadata/extraction_failures.csv    only videos that failed extraction

Usage:
    python scripts/run_full_extraction.py              # run (resume-safe), then (re)build the log
    python scripts/run_full_extraction.py --dry-run     # show done/remaining counts only, no processing
    python scripts/run_full_extraction.py --log-only    # skip extraction, just rebuild the log from disk state
    python scripts/run_full_extraction.py --overwrite   # force full reprocessing, ignoring existing outputs
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, labels
from src.face_features import CLEAN_FEATURE_COLUMNS as FACE_COLUMNS
from src.hand_pose_features import HAND_FEATURE_COLUMNS, POSE_FEATURE_COLUMNS
from src.preprocessing import (
    extract_facial_features,
    extract_facial_landmarks,
    extract_hand_pose_features,
    extract_hand_pose_landmarks,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

EXPECTED_FACE_DIM = 20
EXPECTED_HAND_DIM = 132
EXPECTED_POSE_DIM = 32

READINESS_CSV = config.PREPROCESSING_REPORTS_DIR / "full_corpus_readiness.csv"

FACE_LANDMARK_MANIFEST = config.DATA_METADATA_DIR / "facial_landmark_manifest.csv"
FACE_FEATURE_MANIFEST = config.DATA_METADATA_DIR / "facial_feature_manifest.csv"
HAND_LANDMARK_MANIFEST = config.DATA_METADATA_DIR / "hand_landmark_manifest.csv"
POSE_LANDMARK_MANIFEST = config.DATA_METADATA_DIR / "pose_landmark_manifest.csv"
HAND_FEATURE_MANIFEST = config.DATA_METADATA_DIR / "hand_feature_manifest.csv"
POSE_FEATURE_MANIFEST = config.DATA_METADATA_DIR / "pose_feature_manifest.csv"

FACE_LANDMARK_ERRORS = config.PREPROCESSING_REPORTS_DIR / "facial_landmark_errors.csv"
FACE_FEATURE_ERRORS = config.PREPROCESSING_REPORTS_DIR / "facial_feature_errors.csv"
HAND_LANDMARK_ERRORS = config.PREPROCESSING_REPORTS_DIR / "hand_landmark_errors.csv"
POSE_LANDMARK_ERRORS = config.PREPROCESSING_REPORTS_DIR / "pose_landmark_errors.csv"
HAND_FEATURE_ERRORS = config.PREPROCESSING_REPORTS_DIR / "hand_feature_errors.csv"

FULL_EXTRACTION_LOG = config.DATA_METADATA_DIR / "full_extraction_log.csv"
EXTRACTION_FAILURES = config.DATA_METADATA_DIR / "extraction_failures.csv"

LOG_COLUMNS = [
    "video_id",
    "gloss",
    "frames",
    "face_detection_rate",
    "hand_detection_rate",
    "pose_detection_rate",
    "face_status",
    "hand_status",
    "pose_status",
    "overall_status",
]

FAILURE_COLUMNS = ["video_id", "gloss", "stage", "error"]


def load_approved_video_ids() -> list[dict]:
    """Loads the 611-video approved scope: readiness rows with no
    exclude_reason. Trusts reports/preprocessing/full_corpus_readiness.csv
    (built by scripts/build_extraction_readiness_report.py from actual
    on-disk video probes) as the single source of truth for scope, rather
    than recomputing it here."""
    if not READINESS_CSV.exists():
        raise SystemExit(
            f"{READINESS_CSV} not found - run scripts/build_extraction_readiness_report.py first."
        )
    df = pd.read_csv(READINESS_CSV, dtype=str)
    approved = df[df["exclude_reason"].isna() | (df["exclude_reason"] == "")]
    rows = approved.sort_values("video_id").to_dict("records")
    return rows


def run_pipeline(video_ids: list[str], overwrite: bool) -> None:
    video_paths = [config.DATA_VIDEOS_DIR / f"{vid}.mp4" for vid in video_ids]

    logger.info("--- Stage 1/4: facial landmark extraction (%d clips) ---", len(video_paths))
    extract_facial_landmarks.process_videos(
        video_paths,
        manifest_path=FACE_LANDMARK_MANIFEST,
        errors_path=FACE_LANDMARK_ERRORS,
        overwrite=overwrite,
    )

    logger.info("--- Stage 2/4: facial feature engineering ---")
    face_landmark_paths = [config.FACIAL_LANDMARKS_DIR / f"{vid}.npy" for vid in video_ids]
    extract_facial_features.process_landmark_files(
        face_landmark_paths,
        manifest_path=FACE_FEATURE_MANIFEST,
        errors_path=FACE_FEATURE_ERRORS,
        overwrite=overwrite,
    )

    logger.info("--- Stage 3/4: hand + pose landmark extraction ---")
    extract_hand_pose_landmarks.process_videos(
        video_paths,
        hand_manifest_path=HAND_LANDMARK_MANIFEST,
        pose_manifest_path=POSE_LANDMARK_MANIFEST,
        hand_errors_path=HAND_LANDMARK_ERRORS,
        pose_errors_path=POSE_LANDMARK_ERRORS,
        overwrite=overwrite,
    )

    logger.info("--- Stage 4/4: hand + pose feature engineering ---")
    extract_hand_pose_features.process_clips(
        video_ids,
        hand_manifest_path=HAND_FEATURE_MANIFEST,
        pose_manifest_path=POSE_FEATURE_MANIFEST,
        hand_errors_path=HAND_FEATURE_ERRORS,
        overwrite=overwrite,
    )


def _rate(arr: np.ndarray, columns: list[str], flag_cols: list[str]) -> float | None:
    """Mean of the OR of one or more binary flag columns (e.g. left/right hand
    detected), read directly from an already-engineered feature array."""
    if arr.shape[0] == 0:
        return 0.0
    mask = np.zeros(arr.shape[0], dtype=bool)
    for col in flag_cols:
        idx = columns.index(col)
        mask |= arr[:, idx] > 0.5
    return round(float(mask.mean()), 4)


def evaluate_video(video_id: str, gloss: str, label_map: dict) -> tuple[dict, list[dict]]:
    """Evaluates one video's current on-disk feature outputs (whatever state
    they're in - complete, partial, or missing) and returns (log_row,
    failure_rows). Never raises; a missing/corrupt array is recorded as a
    per-modality "error" status rather than crashing the run."""
    row = {col: "" for col in LOG_COLUMNS}
    row["video_id"] = video_id
    row["gloss"] = gloss or (label_map.get(video_id).gloss if label_map.get(video_id) else "")
    failures: list[dict] = []

    face_path = config.FACIAL_FEATURES_DIR / f"{video_id}.npy"
    hand_path = config.HAND_FEATURES_DIR / f"{video_id}.npy"
    pose_path = config.POSE_FEATURES_DIR / f"{video_id}.npy"

    face = hand = pose = None

    try:
        face = np.load(face_path)
        if face.ndim != 2 or face.shape[1] != EXPECTED_FACE_DIM:
            raise ValueError(f"unexpected face shape {face.shape}")
        rate = _rate(face, FACE_COLUMNS, ["face_detected"])
        row["face_detection_rate"] = rate
        row["face_status"] = "face_quality_failed" if rate == 0.0 else "ok"
    except Exception as exc:
        row["face_status"] = "error"
        failures.append({"video_id": video_id, "gloss": row["gloss"], "stage": "face", "error": str(exc)})

    try:
        hand = np.load(hand_path)
        if hand.ndim != 2 or hand.shape[1] != EXPECTED_HAND_DIM:
            raise ValueError(f"unexpected hand shape {hand.shape}")
        row["hand_detection_rate"] = _rate(hand, HAND_FEATURE_COLUMNS, ["left_hand_detected", "right_hand_detected"])
        row["hand_status"] = "ok"
    except Exception as exc:
        row["hand_status"] = "error"
        failures.append({"video_id": video_id, "gloss": row["gloss"], "stage": "hand", "error": str(exc)})

    try:
        pose = np.load(pose_path)
        if pose.ndim != 2 or pose.shape[1] != EXPECTED_POSE_DIM:
            raise ValueError(f"unexpected pose shape {pose.shape}")
        row["pose_detection_rate"] = _rate(pose, POSE_FEATURE_COLUMNS, ["pose_detected"])
        row["pose_status"] = "ok"
    except Exception as exc:
        row["pose_status"] = "error"
        failures.append({"video_id": video_id, "gloss": row["gloss"], "stage": "pose", "error": str(exc)})

    for arr in (hand, pose, face):
        if arr is not None:
            row["frames"] = int(arr.shape[0])
            break

    if row["hand_status"] == "error" or row["pose_status"] == "error":
        row["overall_status"] = "failed"
    elif row["face_status"] in ("face_quality_failed", "error"):
        row["overall_status"] = "ok_face_flagged"
    else:
        row["overall_status"] = "ok"

    return row, failures


def build_log(approved: list[dict]) -> tuple[list[dict], list[dict]]:
    label_map = labels.load_label_map()
    rows: list[dict] = []
    failures: list[dict] = []
    for entry in approved:
        row, video_failures = evaluate_video(entry["video_id"], entry.get("gloss", ""), label_map)
        rows.append(row)
        failures.extend(video_failures)
    return rows, failures


def write_log(rows: list[dict]) -> None:
    FULL_EXTRACTION_LOG.parent.mkdir(parents=True, exist_ok=True)
    with FULL_EXTRACTION_LOG.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_failures(failures: list[dict]) -> None:
    EXTRACTION_FAILURES.parent.mkdir(parents=True, exist_ok=True)
    with EXTRACTION_FAILURES.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FAILURE_COLUMNS)
        writer.writeheader()
        writer.writerows(failures)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full extraction over the 611 approved WLASL videos")
    parser.add_argument("--dry-run", action="store_true", help="Show done/remaining counts only, no processing")
    parser.add_argument("--log-only", action="store_true", help="Skip extraction, just rebuild the log from current disk state")
    parser.add_argument("--overwrite", action="store_true", help="Force full reprocessing, ignoring existing outputs")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    approved = load_approved_video_ids()
    video_ids = [r["video_id"] for r in approved]
    logger.info("Approved extraction scope: %d videos (from %s)", len(video_ids), READINESS_CSV)

    if args.dry_run:
        done = sum(
            1
            for vid in video_ids
            if (config.FACIAL_FEATURES_DIR / f"{vid}.npy").exists()
            and (config.HAND_FEATURES_DIR / f"{vid}.npy").exists()
            and (config.POSE_FEATURES_DIR / f"{vid}.npy").exists()
        )
        print(f"Done: {done} / {len(video_ids)}  Remaining: {len(video_ids) - done}")
        return

    if not args.log_only:
        try:
            run_pipeline(video_ids, overwrite=args.overwrite)
        except KeyboardInterrupt:
            logger.warning(
                "Interrupted. Already-completed clips were saved to disk and will be skipped on the "
                "next run - re-run `python scripts/run_full_extraction.py` to resume."
            )
            sys.exit(130)

    rows, failures = build_log(approved)
    write_log(rows)
    write_failures(failures)

    status_counts = pd.Series([r["overall_status"] for r in rows]).value_counts().to_dict()

    print("\n" + "=" * 60)
    print("FULL EXTRACTION RUN")
    print("=" * 60)
    print(f"Approved scope:    {len(rows)} videos")
    for status, count in status_counts.items():
        print(f"  {status:<20} {count}")
    print(f"Extraction failures: {len(failures)}")
    print("=" * 60)
    print(f"Log:      {FULL_EXTRACTION_LOG}")
    print(f"Failures: {EXTRACTION_FAILURES}")


if __name__ == "__main__":
    main()

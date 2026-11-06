"""WLASL300 feature extraction runner - mirrors scripts/run_full_extraction.py
(the WLASL100 runner) but writes to a separate dataset/processed/wlasl300/
tree so it never touches the existing WLASL100 outputs (dataset/processed/
{landmarks,face,hand,pose}), and runs over the WLASL300 quality-approved
video set (reports/preprocessing/wlasl300_quality_report.csv rows with an
empty exclude_reason) instead of the WLASL100 readiness report.

Also builds the raw facial landmark ablation array (frames, 1434) per video,
required alongside the 20-dim engineered face features per the migration
plan (Phase 6) - this project's target_length is computed fresh from this
run's own frame-count distribution rather than reusing WLASL100's, since the
two corpora are different videos.

Runs the same four MediaPipe pipeline stages as the WLASL100 runner
(facial landmarks -> facial features, hand+pose landmarks -> hand+pose
features), unchanged - no feature engineering, MediaPipe settings, or
normalization formulas are touched. Every stage is resume-safe (an existing
output .npy is skipped, not reprocessed), so interrupting and re-running this
script picks up where it left off.

Outputs:
    dataset/processed/wlasl300/landmarks/{face,hand,pose}/<video_id>.npy
    dataset/processed/wlasl300/{face,hand,pose}/<video_id>.npy
    dataset/processed/wlasl300/raw_face/<video_id>.npy   shape (target_length, 1434)
    dataset/metadata/wlasl300_*_manifest.csv (one per stage)
    dataset/metadata/wlasl300_full_extraction_log.csv
    dataset/metadata/wlasl300_extraction_failures.csv

Usage:
    python scripts/run_wlasl300_extraction.py              # run (resume-safe)
    python scripts/run_wlasl300_extraction.py --dry-run     # show done/remaining counts only
    python scripts/run_wlasl300_extraction.py --log-only    # skip extraction, rebuild log from disk state
    python scripts/run_wlasl300_extraction.py --raw-face-only  # only the raw-face flatten stage (after the 4 stages above are done)
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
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
RAW_FACE_DIM = 478 * 3

# --- WLASL300-only output tree, kept fully separate from WLASL100's --------
WLASL300_PROCESSED_DIR = config.DATA_PROCESSED_DIR / "wlasl300"
WLASL300_LANDMARKS_DIR = WLASL300_PROCESSED_DIR / "landmarks"
FACE_LANDMARKS_DIR = WLASL300_LANDMARKS_DIR / "face"
HAND_LANDMARKS_DIR = WLASL300_LANDMARKS_DIR / "hand"
POSE_LANDMARKS_DIR = WLASL300_LANDMARKS_DIR / "pose"
FACE_FEATURES_DIR = WLASL300_PROCESSED_DIR / "face"
HAND_FEATURES_DIR = WLASL300_PROCESSED_DIR / "hand"
POSE_FEATURES_DIR = WLASL300_PROCESSED_DIR / "pose"
RAW_FACE_FEATURES_DIR = WLASL300_PROCESSED_DIR / "raw_face"

QUALITY_REPORT_CSV = config.PREPROCESSING_REPORTS_DIR / "wlasl300_quality_report.csv"

FACE_LANDMARK_MANIFEST = config.DATA_METADATA_DIR / "wlasl300_facial_landmark_manifest.csv"
FACE_FEATURE_MANIFEST = config.DATA_METADATA_DIR / "wlasl300_facial_feature_manifest.csv"
HAND_LANDMARK_MANIFEST = config.DATA_METADATA_DIR / "wlasl300_hand_landmark_manifest.csv"
POSE_LANDMARK_MANIFEST = config.DATA_METADATA_DIR / "wlasl300_pose_landmark_manifest.csv"
HAND_FEATURE_MANIFEST = config.DATA_METADATA_DIR / "wlasl300_hand_feature_manifest.csv"
POSE_FEATURE_MANIFEST = config.DATA_METADATA_DIR / "wlasl300_pose_feature_manifest.csv"

FACE_LANDMARK_ERRORS = config.PREPROCESSING_REPORTS_DIR / "wlasl300_facial_landmark_errors.csv"
FACE_FEATURE_ERRORS = config.PREPROCESSING_REPORTS_DIR / "wlasl300_facial_feature_errors.csv"
HAND_LANDMARK_ERRORS = config.PREPROCESSING_REPORTS_DIR / "wlasl300_hand_landmark_errors.csv"
POSE_LANDMARK_ERRORS = config.PREPROCESSING_REPORTS_DIR / "wlasl300_pose_landmark_errors.csv"
HAND_FEATURE_ERRORS = config.PREPROCESSING_REPORTS_DIR / "wlasl300_hand_feature_errors.csv"
POSE_FEATURE_ERRORS = config.PREPROCESSING_REPORTS_DIR / "wlasl300_pose_feature_errors.csv"

FULL_EXTRACTION_LOG = config.DATA_METADATA_DIR / "wlasl300_full_extraction_log.csv"
EXTRACTION_FAILURES = config.DATA_METADATA_DIR / "wlasl300_extraction_failures.csv"
SEQUENCE_STATS_PATH = config.DATA_METADATA_DIR / "wlasl300_sequence_length_stats.json"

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

SEQUENCE_LENGTH_PERCENTILE = 95


def load_approved_video_ids() -> list[dict]:
    """WLASL300's approved scope: quality report rows with no exclude_reason,
    i.e. every downloaded video that passed the archived WLASL quality policy's
    checks (see scripts/build_wlasl300_quality_report.py)."""
    if not QUALITY_REPORT_CSV.exists():
        raise SystemExit(f"{QUALITY_REPORT_CSV} not found - run scripts/build_wlasl300_quality_report.py first.")
    df = pd.read_csv(QUALITY_REPORT_CSV, dtype=str)
    approved = df[df["exclude_reason"].isna() | (df["exclude_reason"] == "")]
    return approved.sort_values("video_id").to_dict("records")


def run_pipeline(video_ids: list[str], overwrite: bool) -> None:
    video_paths = [config.DATA_VIDEOS_DIR / f"{vid}.mp4" for vid in video_ids]

    logger.info("--- Stage 1/4: facial landmark extraction (%d clips) ---", len(video_paths))
    extract_facial_landmarks.process_videos(
        video_paths,
        output_dir=FACE_LANDMARKS_DIR,
        manifest_path=FACE_LANDMARK_MANIFEST,
        errors_path=FACE_LANDMARK_ERRORS,
        overwrite=overwrite,
    )

    logger.info("--- Stage 2/4: facial feature engineering ---")
    face_landmark_paths = [FACE_LANDMARKS_DIR / f"{vid}.npy" for vid in video_ids]
    extract_facial_features.process_landmark_files(
        face_landmark_paths,
        output_dir=FACE_FEATURES_DIR,
        manifest_path=FACE_FEATURE_MANIFEST,
        errors_path=FACE_FEATURE_ERRORS,
        overwrite=overwrite,
    )

    logger.info("--- Stage 3/4: hand + pose landmark extraction ---")
    extract_hand_pose_landmarks.process_videos(
        video_paths,
        hand_output_dir=HAND_LANDMARKS_DIR,
        pose_output_dir=POSE_LANDMARKS_DIR,
        hand_manifest_path=HAND_LANDMARK_MANIFEST,
        pose_manifest_path=POSE_LANDMARK_MANIFEST,
        hand_errors_path=HAND_LANDMARK_ERRORS,
        pose_errors_path=POSE_LANDMARK_ERRORS,
        overwrite=overwrite,
    )

    logger.info("--- Stage 4/4: hand + pose feature engineering ---")
    extract_hand_pose_features.process_clips(
        video_ids,
        hand_landmark_dir=HAND_LANDMARKS_DIR,
        pose_landmark_dir=POSE_LANDMARKS_DIR,
        hand_output_dir=HAND_FEATURES_DIR,
        pose_output_dir=POSE_FEATURES_DIR,
        hand_manifest_path=HAND_FEATURE_MANIFEST,
        pose_manifest_path=POSE_FEATURE_MANIFEST,
        hand_errors_path=HAND_FEATURE_ERRORS,
        pose_errors_path=POSE_FEATURE_ERRORS,
        overwrite=overwrite,
    )


def _rate(arr: np.ndarray, columns: list[str], flag_cols: list[str]) -> float | None:
    if arr.shape[0] == 0:
        return 0.0
    mask = np.zeros(arr.shape[0], dtype=bool)
    for col in flag_cols:
        idx = columns.index(col)
        mask |= arr[:, idx] > 0.5
    return round(float(mask.mean()), 4)


def evaluate_video(video_id: str, gloss: str) -> tuple[dict, list[dict]]:
    row = {col: "" for col in LOG_COLUMNS}
    row["video_id"] = video_id
    row["gloss"] = gloss
    failures: list[dict] = []

    face_path = FACE_FEATURES_DIR / f"{video_id}.npy"
    hand_path = HAND_FEATURES_DIR / f"{video_id}.npy"
    pose_path = POSE_FEATURES_DIR / f"{video_id}.npy"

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
        failures.append({"video_id": video_id, "gloss": gloss, "stage": "face", "error": str(exc)})

    try:
        hand = np.load(hand_path)
        if hand.ndim != 2 or hand.shape[1] != EXPECTED_HAND_DIM:
            raise ValueError(f"unexpected hand shape {hand.shape}")
        row["hand_detection_rate"] = _rate(hand, HAND_FEATURE_COLUMNS, ["left_hand_detected", "right_hand_detected"])
        row["hand_status"] = "ok"
    except Exception as exc:
        row["hand_status"] = "error"
        failures.append({"video_id": video_id, "gloss": gloss, "stage": "hand", "error": str(exc)})

    try:
        pose = np.load(pose_path)
        if pose.ndim != 2 or pose.shape[1] != EXPECTED_POSE_DIM:
            raise ValueError(f"unexpected pose shape {pose.shape}")
        row["pose_detection_rate"] = _rate(pose, POSE_FEATURE_COLUMNS, ["pose_detected"])
        row["pose_status"] = "ok"
    except Exception as exc:
        row["pose_status"] = "error"
        failures.append({"video_id": video_id, "gloss": gloss, "stage": "pose", "error": str(exc)})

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
    rows: list[dict] = []
    failures: list[dict] = []
    for entry in approved:
        row, video_failures = evaluate_video(entry["video_id"], entry.get("gloss", ""))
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


def build_raw_face_dataset(rows: list[dict], overwrite: bool) -> dict:
    """Flattens (frames, 478, 3) raw face landmarks into (target_length, 1434)
    per video, for every video with overall_status in {ok, ok_face_flagged}.
    target_length is this run's own 95th-percentile TRAIN-eligible frame
    count (there is no WLASL300 split yet at this point in the pipeline, so
    this uses all successfully-extracted videos' frame counts rather than a
    train-only subset - Phase 7 builds the real split afterward)."""
    from src.preprocessing.build_multimodal_features import pad_or_truncate

    ok_rows = [r for r in rows if r["overall_status"] in ("ok", "ok_face_flagged") and r["frames"]]
    frame_counts = sorted(int(r["frames"]) for r in ok_rows)
    if not frame_counts:
        return {"succeeded": 0, "skipped": 0, "failed": 0, "total": 0, "target_length": 0}

    target_length = int(np.percentile(frame_counts, SEQUENCE_LENGTH_PERCENTILE))
    target_length = max(target_length, 1)

    RAW_FACE_FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    SEQUENCE_STATS_PATH.write_text(
        json.dumps(
            {
                "target_length": target_length,
                "percentile": SEQUENCE_LENGTH_PERCENTILE,
                "n_videos": len(frame_counts),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    succeeded = skipped = failed = 0
    for r in tqdm(ok_rows, desc="Flattening raw face landmarks", unit="video"):
        video_id = r["video_id"]
        out_path = RAW_FACE_FEATURES_DIR / f"{video_id}.npy"
        if out_path.exists() and not overwrite:
            skipped += 1
            continue
        try:
            landmarks = np.load(FACE_LANDMARKS_DIR / f"{video_id}.npy")
            if landmarks.ndim != 3 or landmarks.shape[1:] != (478, 3):
                raise ValueError(f"Unexpected landmark shape {landmarks.shape}")
            flat = landmarks.reshape(landmarks.shape[0], -1).astype(np.float32)
            if flat.shape[1] != RAW_FACE_DIM:
                raise ValueError(f"Flattened dim {flat.shape[1]} != {RAW_FACE_DIM}")
            padded, _mask, _truncated = pad_or_truncate(flat, target_length)
            np.save(out_path, padded)
            succeeded += 1
        except Exception as exc:
            logger.warning("Raw-face flatten failed for %s: %s", video_id, exc)
            failed += 1

    return {"succeeded": succeeded, "skipped": skipped, "failed": failed, "total": len(ok_rows), "target_length": target_length}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run WLASL300 feature extraction over quality-approved videos")
    parser.add_argument("--dry-run", action="store_true", help="Show done/remaining counts only, no processing")
    parser.add_argument("--log-only", action="store_true", help="Skip extraction, just rebuild the log from current disk state")
    parser.add_argument("--overwrite", action="store_true", help="Force full reprocessing, ignoring existing outputs")
    parser.add_argument("--raw-face-only", action="store_true", help="Only run the raw-face flatten stage (requires the 4 stages above to already be done)")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    approved = load_approved_video_ids()
    video_ids = [r["video_id"] for r in approved]
    logger.info("Approved WLASL300 extraction scope: %d videos (from %s)", len(video_ids), QUALITY_REPORT_CSV)

    if args.dry_run:
        done = sum(
            1
            for vid in video_ids
            if (FACE_FEATURES_DIR / f"{vid}.npy").exists()
            and (HAND_FEATURES_DIR / f"{vid}.npy").exists()
            and (POSE_FEATURES_DIR / f"{vid}.npy").exists()
        )
        print(f"Done: {done} / {len(video_ids)}  Remaining: {len(video_ids) - done}")
        return

    if args.raw_face_only:
        rows, failures = build_log(approved)
        raw_face_stats = build_raw_face_dataset(rows, overwrite=args.overwrite)
        print(f"Raw face: {raw_face_stats}")
        return

    if not args.log_only:
        try:
            run_pipeline(video_ids, overwrite=args.overwrite)
        except KeyboardInterrupt:
            logger.warning(
                "Interrupted. Already-completed clips were saved to disk and will be skipped on the "
                "next run - re-run `python scripts/run_wlasl300_extraction.py` to resume."
            )
            sys.exit(130)

    rows, failures = build_log(approved)
    write_log(rows)
    write_failures(failures)

    raw_face_stats = build_raw_face_dataset(rows, overwrite=args.overwrite)

    status_counts = pd.Series([r["overall_status"] for r in rows]).value_counts().to_dict()

    print("\n" + "=" * 60)
    print("WLASL300 FULL EXTRACTION RUN")
    print("=" * 60)
    print(f"Approved scope:    {len(rows)} videos")
    for status, count in status_counts.items():
        print(f"  {status:<20} {count}")
    print(f"Extraction failures: {len(failures)}")
    print(f"Raw face flatten:    {raw_face_stats}")
    print("=" * 60)
    print(f"Log:      {FULL_EXTRACTION_LOG}")
    print(f"Failures: {EXTRACTION_FAILURES}")


if __name__ == "__main__":
    main()

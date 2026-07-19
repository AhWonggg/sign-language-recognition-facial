"""Subset extraction validation for the migrated WLASL face/hand/pose pipeline.

Randomly samples N videos (default 30) from dataset/metadata/wlasl_metadata.csv
that are actually present in dataset/videos, runs the full four-stage
pipeline (facial landmarks -> facial features, hand+pose landmarks ->
hand+pose features) over just that subset, and reports quality statistics
(detection rates, frame-count consistency, dimension checks, NaN/Inf checks,
binary-flag sanity) per clip and in aggregate.

This is a validation run only. It writes its own manifests/reports under a
"subset_validation" namespace so it never overwrites the full-corpus
manifests at their default config.* paths. It does NOT process the full
video corpus - do not pass --all-style behavior here; for a full-corpus
batch run go through src/preprocessing/*.py directly with --all once this
validation passes.

Usage:
    python scripts/validate_subset_extraction.py
    python scripts/validate_subset_extraction.py --n 30 --seed 42
    python scripts/validate_subset_extraction.py --n 30 --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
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

BINARY_FACE_COLUMNS = ["blink_left", "blink_right", "face_detected"]
BINARY_HAND_COLUMNS = ["left_hand_detected", "right_hand_detected"]
BINARY_POSE_COLUMNS = ["pose_detected"]

SUBSET_METADATA_DIR = config.DATA_METADATA_DIR / "subset_validation"
SUBSET_REPORTS_DIR = config.PREPROCESSING_REPORTS_DIR / "subset_validation"

FACE_LANDMARK_MANIFEST = SUBSET_METADATA_DIR / "facial_landmark_manifest.csv"
FACE_FEATURE_MANIFEST = SUBSET_METADATA_DIR / "facial_feature_manifest.csv"
HAND_LANDMARK_MANIFEST = SUBSET_METADATA_DIR / "hand_landmark_manifest.csv"
POSE_LANDMARK_MANIFEST = SUBSET_METADATA_DIR / "pose_landmark_manifest.csv"
HAND_FEATURE_MANIFEST = SUBSET_METADATA_DIR / "hand_feature_manifest.csv"
POSE_FEATURE_MANIFEST = SUBSET_METADATA_DIR / "pose_feature_manifest.csv"

FACE_LANDMARK_ERRORS = SUBSET_REPORTS_DIR / "facial_landmark_errors.csv"
FACE_FEATURE_ERRORS = SUBSET_REPORTS_DIR / "facial_feature_errors.csv"
HAND_LANDMARK_ERRORS = SUBSET_REPORTS_DIR / "hand_landmark_errors.csv"
POSE_LANDMARK_ERRORS = SUBSET_REPORTS_DIR / "pose_landmark_errors.csv"
HAND_FEATURE_ERRORS = SUBSET_REPORTS_DIR / "hand_feature_errors.csv"

QUALITY_REPORT_CSV = SUBSET_REPORTS_DIR / "subset_quality_report.csv"
QUALITY_SUMMARY_JSON = SUBSET_REPORTS_DIR / "subset_quality_summary.json"

QUALITY_COLUMNS = [
    "video_id",
    "gloss",
    "split",
    "frames",
    "face_detection_rate",
    "hand_detection_rate",
    "pose_detection_rate",
    "face_dim_ok",
    "hand_dim_ok",
    "pose_dim_ok",
    "frame_counts_match",
    "has_nan_or_inf",
    "binary_flags_ok",
    "clip_pass",
    "notes",
]


def sample_video_ids(n: int, seed: int) -> list[dict]:
    """Randomly samples n video_ids that have both a metadata row in
    wlasl_metadata.csv AND an actual downloaded file in dataset/videos.

    wlasl_metadata.csv's own `exists` column was computed before downloads
    finished (only 1 row reads True out of 21k), so existence is re-checked
    directly against dataset/videos instead of trusting that column.
    """
    df = pd.read_csv(config.WLASL_METADATA_CSV, dtype=str)
    on_disk = {p.stem for p in config.DATA_VIDEOS_DIR.glob("*.mp4")}
    df = df[df["video_id"].isin(on_disk)].drop_duplicates(subset="video_id")

    if len(df) < n:
        raise SystemExit(
            f"Only {len(df)} downloaded videos have a metadata row in {config.WLASL_METADATA_CSV}; "
            f"cannot sample {n}."
        )

    rng = random.Random(seed)
    rows = df.to_dict("records")
    sampled = rng.sample(rows, n)
    sampled.sort(key=lambda r: r["video_id"])
    return sampled


def run_pipeline(video_ids: list[str], overwrite: bool) -> None:
    SUBSET_METADATA_DIR.mkdir(parents=True, exist_ok=True)
    SUBSET_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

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


def _binary_flags_ok(arr: np.ndarray, columns: list[str], flag_names: list[str]) -> bool:
    for col in flag_names:
        idx = columns.index(col)
        values = set(np.unique(arr[:, idx]))
        if not values.issubset({0.0, 1.0}):
            return False
    return True


def evaluate_clip(video_id: str, label_map: dict) -> dict:
    row: dict = {col: "" for col in QUALITY_COLUMNS}
    row["video_id"] = video_id
    notes: list[str] = []

    label = label_map.get(video_id)
    row["gloss"] = label.gloss if label else ""
    row["split"] = label.split if label else ""

    face_path = config.FACIAL_FEATURES_DIR / f"{video_id}.npy"
    hand_path = config.HAND_FEATURES_DIR / f"{video_id}.npy"
    pose_path = config.POSE_FEATURES_DIR / f"{video_id}.npy"

    missing = [str(p) for p in (face_path, hand_path, pose_path) if not p.exists()]
    if missing:
        row["clip_pass"] = False
        row["notes"] = f"missing output(s): {', '.join(missing)}"
        return row

    face = np.load(face_path)
    hand = np.load(hand_path)
    pose = np.load(pose_path)

    row["frames"] = int(face.shape[0])

    face_landmark_path = config.FACIAL_LANDMARKS_DIR / f"{video_id}.npy"
    hand_landmark_path = config.HAND_LANDMARKS_DIR / f"{video_id}.npy"
    pose_landmark_path = config.POSE_LANDMARKS_DIR / f"{video_id}.npy"

    try:
        face_idx = FACE_COLUMNS.index("face_detected")
        row["face_detection_rate"] = round(float(face[:, face_idx].mean()), 4) if face.shape[0] else 0.0
    except Exception as exc:
        notes.append(f"face detection rate error: {exc}")

    try:
        hands_raw = np.load(hand_landmark_path)
        from src.hand_pose_features import is_valid_hand

        total = hands_raw.shape[0]
        detected = sum(1 for f in hands_raw if is_valid_hand(f[0]) or is_valid_hand(f[1]))
        row["hand_detection_rate"] = round(detected / total, 4) if total else 0.0
    except Exception as exc:
        notes.append(f"hand detection rate error: {exc}")

    try:
        pose_idx = POSE_FEATURE_COLUMNS.index("pose_detected")
        row["pose_detection_rate"] = round(float(pose[:, pose_idx].mean()), 4) if pose.shape[0] else 0.0
    except Exception as exc:
        notes.append(f"pose detection rate error: {exc}")

    row["face_dim_ok"] = face.ndim == 2 and face.shape[1] == EXPECTED_FACE_DIM
    row["hand_dim_ok"] = hand.ndim == 2 and hand.shape[1] == EXPECTED_HAND_DIM
    row["pose_dim_ok"] = pose.ndim == 2 and pose.shape[1] == EXPECTED_POSE_DIM
    if not row["face_dim_ok"]:
        notes.append(f"face shape={face.shape}, expected (*, {EXPECTED_FACE_DIM})")
    if not row["hand_dim_ok"]:
        notes.append(f"hand shape={hand.shape}, expected (*, {EXPECTED_HAND_DIM})")
    if not row["pose_dim_ok"]:
        notes.append(f"pose shape={pose.shape}, expected (*, {EXPECTED_POSE_DIM})")

    row["frame_counts_match"] = face.shape[0] == hand.shape[0] == pose.shape[0]
    if not row["frame_counts_match"]:
        notes.append(f"frame count mismatch: face={face.shape[0]}, hand={hand.shape[0]}, pose={pose.shape[0]}")

    has_bad = any(np.isnan(a).any() or np.isinf(a).any() for a in (face, hand, pose))
    row["has_nan_or_inf"] = has_bad
    if has_bad:
        notes.append("NaN/Inf detected in one or more feature arrays")

    try:
        binary_ok = (
            _binary_flags_ok(face, FACE_COLUMNS, BINARY_FACE_COLUMNS)
            and _binary_flags_ok(hand, HAND_FEATURE_COLUMNS, BINARY_HAND_COLUMNS)
            and _binary_flags_ok(pose, POSE_FEATURE_COLUMNS, BINARY_POSE_COLUMNS)
        )
    except Exception as exc:
        binary_ok = False
        notes.append(f"binary flag check error: {exc}")
    row["binary_flags_ok"] = binary_ok

    row["clip_pass"] = bool(
        row["face_dim_ok"]
        and row["hand_dim_ok"]
        and row["pose_dim_ok"]
        and row["frame_counts_match"]
        and not has_bad
        and binary_ok
    )
    row["notes"] = "; ".join(notes)
    return row


def write_quality_report(rows: list[dict]) -> None:
    QUALITY_REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with QUALITY_REPORT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=QUALITY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def summarize(rows: list[dict], n_requested: int, seed: int) -> dict:
    n = len(rows)
    passed = sum(1 for r in rows if r["clip_pass"])
    rates = {
        modality: [r[f"{modality}_detection_rate"] for r in rows if isinstance(r[f"{modality}_detection_rate"], float)]
        for modality in ("face", "hand", "pose")
    }
    frame_counts = [r["frames"] for r in rows if isinstance(r["frames"], int)]

    summary = {
        "n_requested": n_requested,
        "seed": seed,
        "n_evaluated": n,
        "n_passed": passed,
        "n_failed": n - passed,
        "pass_rate": round(passed / n, 4) if n else 0.0,
        "frame_count": {
            "min": min(frame_counts) if frame_counts else None,
            "max": max(frame_counts) if frame_counts else None,
            "mean": round(sum(frame_counts) / len(frame_counts), 2) if frame_counts else None,
        },
    }
    for modality, values in rates.items():
        summary[f"{modality}_detection_rate"] = {
            "min": round(min(values), 4) if values else None,
            "max": round(max(values), 4) if values else None,
            "mean": round(sum(values) / len(values), 4) if values else None,
        }
    summary["failures"] = [
        {"video_id": r["video_id"], "notes": r["notes"]} for r in rows if not r["clip_pass"]
    ]
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the WLASL extraction pipeline on a random video subset")
    parser.add_argument("--n", type=int, default=30, help="Number of videos to sample (default: 30)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling (default: 42)")
    parser.add_argument("--overwrite", action="store_true", help="Reprocess and overwrite existing .npy outputs")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    sampled = sample_video_ids(args.n, args.seed)
    video_ids = [row["video_id"] for row in sampled]
    logger.info("Sampled %d video_ids (seed=%d): %s", len(video_ids), args.seed, ", ".join(video_ids))

    run_pipeline(video_ids, overwrite=args.overwrite)

    label_map = labels.load_label_map()
    rows = [evaluate_clip(vid, label_map) for vid in video_ids]
    write_quality_report(rows)

    summary = summarize(rows, args.n, args.seed)
    QUALITY_SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    QUALITY_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print("SUBSET EXTRACTION VALIDATION")
    print("=" * 60)
    print(f"Sampled:      {summary['n_requested']} videos (seed={summary['seed']})")
    print(f"Evaluated:    {summary['n_evaluated']}")
    print(f"Passed:       {summary['n_passed']} ({summary['pass_rate'] * 100:.1f}%)")
    print(f"Failed:       {summary['n_failed']}")
    print(f"Frames:       min={summary['frame_count']['min']} max={summary['frame_count']['max']} mean={summary['frame_count']['mean']}")
    for modality in ("face", "hand", "pose"):
        r = summary[f"{modality}_detection_rate"]
        print(f"{modality.capitalize():<13} detection rate: min={r['min']} max={r['max']} mean={r['mean']}")
    if summary["failures"]:
        print("\nFailed clips:")
        for f in summary["failures"]:
            print(f"  {f['video_id']}: {f['notes']}")
    print("=" * 60)
    print(f"Per-clip report: {QUALITY_REPORT_CSV}")
    print(f"Summary JSON:    {QUALITY_SUMMARY_JSON}")
    print("\nThis was a 30-video validation run only - full dataset extraction was NOT performed.")


if __name__ == "__main__":
    main()

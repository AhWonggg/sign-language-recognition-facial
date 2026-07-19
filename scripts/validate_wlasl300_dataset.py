"""WLASL300 dataset validation (migration Phase 8) - mirrors the checks in
scripts/validate_training_dataset.py (WLASL100) but reads from the WLASL300
split/processed tree built by build_wlasl300_split.py and
run_wlasl300_extraction.py.

Verifies, for every non-excluded row in dataset/metadata/wlasl300_split.csv:
  1. face/hand/pose/raw_face .npy files all exist
  2. shapes are (frames, 20) / (frames, 132) / (frames, 32) / (target_length, 1434)
  3. no NaN / Inf in any array
  4. no signer leakage across train/val/test (independent re-check, not just
     trusting the split builder's own leakage flag)
  5. label mapping (gloss <-> class_id) is single-valued and consistent
     between wlasl300_metadata.csv and wlasl300_split.csv

Writes a per-video pass/fail report and prints a summary. Does not modify
any dataset files.

Usage:
    python scripts/validate_wlasl300_dataset.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

SPLIT_CSV = config.DATA_METADATA_DIR / "wlasl300_split.csv"
METADATA_CSV = config.DATA_METADATA_DIR / "wlasl300_metadata.csv"
SEQUENCE_STATS_PATH = config.DATA_METADATA_DIR / "wlasl300_sequence_length_stats.json"

WLASL300_PROCESSED_DIR = config.DATA_PROCESSED_DIR / "wlasl300"
FACE_FEATURES_DIR = WLASL300_PROCESSED_DIR / "face"
HAND_FEATURES_DIR = WLASL300_PROCESSED_DIR / "hand"
POSE_FEATURES_DIR = WLASL300_PROCESSED_DIR / "pose"
RAW_FACE_FEATURES_DIR = WLASL300_PROCESSED_DIR / "raw_face"

VALIDATION_REPORT_CSV = config.PREPROCESSING_REPORTS_DIR / "wlasl300_dataset_validation_report.csv"
VALIDATION_SUMMARY_TXT = config.PREPROCESSING_REPORTS_DIR / "wlasl300_dataset_validation_summary.txt"

FACE_DIM = 20
HAND_DIM = 132
POSE_DIM = 32
RAW_FACE_DIM = 478 * 3


def check_array(path: Path, expected_dim: int, expected_frames: int | None = None) -> dict:
    result = {"exists": False, "shape_ok": False, "has_nan": None, "has_inf": None, "error": ""}
    if not path.exists():
        result["error"] = "missing"
        return result
    result["exists"] = True
    try:
        arr = np.load(path)
        frames_ok = expected_frames is None or arr.shape[0] == expected_frames
        result["shape_ok"] = arr.ndim == 2 and arr.shape[1] == expected_dim and frames_ok
        if not result["shape_ok"]:
            result["error"] = f"shape={arr.shape}"
        result["has_nan"] = bool(np.isnan(arr).any())
        result["has_inf"] = bool(np.isinf(arr).any())
    except Exception as exc:
        result["error"] = str(exc)
    return result


def verify_no_signer_leakage(split_df: pd.DataFrame) -> list[str]:
    active = split_df[split_df["split"] != "excluded"]
    offenders = active.groupby(["gloss", "signer_id"])["split"].nunique()
    return [f"{gloss}/{signer}" for (gloss, signer), n in offenders.items() if n > 1]


def verify_label_mapping(meta_df: pd.DataFrame, split_df: pd.DataFrame) -> list[str]:
    problems = []
    meta_map = meta_df[["gloss", "class_id"]].drop_duplicates()
    if meta_map.groupby("gloss")["class_id"].nunique().gt(1).any():
        problems.append("wlasl300_metadata.csv: a gloss maps to more than one class_id")
    if meta_map.groupby("class_id")["gloss"].nunique().gt(1).any():
        problems.append("wlasl300_metadata.csv: a class_id maps to more than one gloss")

    split_map = split_df[["gloss", "class_id"]].drop_duplicates()
    merged = meta_map.merge(split_map, on="gloss", suffixes=("_meta", "_split"))
    mismatches = merged[merged["class_id_meta"] != merged["class_id_split"]]
    if len(mismatches):
        problems.append(f"class_id mismatch between metadata and split for glosses: {mismatches['gloss'].tolist()}")
    return problems


def main() -> None:
    if not SPLIT_CSV.exists():
        raise SystemExit(f"{SPLIT_CSV} not found - run scripts/build_wlasl300_split.py first.")

    split_df = pd.read_csv(SPLIT_CSV, dtype={"video_id": str, "signer_id": str})
    meta_df = pd.read_csv(METADATA_CSV, dtype={"video_id": str})

    target_length = None
    if SEQUENCE_STATS_PATH.exists():
        target_length = json.loads(SEQUENCE_STATS_PATH.read_text(encoding="utf-8"))["target_length"]

    active = split_df[split_df["split"] != "excluded"].reset_index(drop=True)

    rows = []
    for _, r in active.iterrows():
        vid = r["video_id"]
        face = check_array(FACE_FEATURES_DIR / f"{vid}.npy", FACE_DIM)
        hand = check_array(HAND_FEATURES_DIR / f"{vid}.npy", HAND_DIM)
        pose = check_array(POSE_FEATURES_DIR / f"{vid}.npy", POSE_DIM)
        raw_face = check_array(RAW_FACE_FEATURES_DIR / f"{vid}.npy", RAW_FACE_DIM, expected_frames=target_length)

        all_present = face["exists"] and hand["exists"] and pose["exists"] and raw_face["exists"]
        all_shapes_ok = face["shape_ok"] and hand["shape_ok"] and pose["shape_ok"] and raw_face["shape_ok"]
        any_nan = any(m["has_nan"] for m in (face, hand, pose, raw_face) if m["has_nan"] is not None)
        any_inf = any(m["has_inf"] for m in (face, hand, pose, raw_face) if m["has_inf"] is not None)

        rows.append({
            "video_id": vid, "gloss": r["gloss"], "split": r["split"],
            "face_ok": face["exists"] and face["shape_ok"], "face_error": face["error"],
            "hand_ok": hand["exists"] and hand["shape_ok"], "hand_error": hand["error"],
            "pose_ok": pose["exists"] and pose["shape_ok"], "pose_error": pose["error"],
            "raw_face_ok": raw_face["exists"] and raw_face["shape_ok"], "raw_face_error": raw_face["error"],
            "has_nan": any_nan, "has_inf": any_inf,
            "overall_pass": all_present and all_shapes_ok and not any_nan and not any_inf,
        })

    report = pd.DataFrame(rows)
    VALIDATION_REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(VALIDATION_REPORT_CSV, index=False)

    leakage_offenders = verify_no_signer_leakage(split_df)
    label_problems = verify_label_mapping(meta_df, split_df)

    n_total = len(report)
    n_pass = int(report["overall_pass"].sum())
    n_fail = n_total - n_pass

    lines = []
    lines.append("=" * 60)
    lines.append("WLASL300 DATASET VALIDATION")
    lines.append("=" * 60)
    lines.append(f"Videos checked (non-excluded split rows): {n_total}")
    lines.append(f"  Pass: {n_pass}")
    lines.append(f"  Fail: {n_fail}")
    lines.append(f"NaN found in any modality: {int(report['has_nan'].sum())} videos")
    lines.append(f"Inf found in any modality: {int(report['has_inf'].sum())} videos")
    lines.append(f"Signer leakage offenders: {len(leakage_offenders)}")
    for o in leakage_offenders[:20]:
        lines.append(f"  - {o}")
    lines.append(f"Label mapping problems: {len(label_problems)}")
    for p in label_problems:
        lines.append(f"  - {p}")
    lines.append("=" * 60)
    lines.append(f"Report:  {VALIDATION_REPORT_CSV}")

    summary_text = "\n".join(lines)
    print(summary_text)
    VALIDATION_SUMMARY_TXT.write_text(summary_text, encoding="utf-8")


if __name__ == "__main__":
    main()

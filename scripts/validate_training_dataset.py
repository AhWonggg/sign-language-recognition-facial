"""Milestone 5 validation: checks the training-ready multimodal dataset
built by src/preprocessing/build_multimodal_features.py.

For every row in dataset/metadata/multimodal_split.csv:
  - file existence (features/mask/label all present for non-excluded rows)
  - feature shape == (target_length, 184), dtype float32
  - mask shape == (target_length,), dtype bool, mask.sum() == min(original
    frames, target_length) per the fusion manifest
  - no NaN/Inf in feature arrays
  - label.json's class_id/gloss matches the split CSV row and the
    multimodal_label_to_id.json / multimodal_id_to_label.json lookups

Plus dataset-wide checks:
  - no duplicate video_id in the split, every split value in
    {train, val, test, excluded}, counts sum to the split file's row count
  - split integrity: no signer appears in more than one split within the
    same gloss class (re-derives the guarantee scripts/build_multimodal_split.py
    already makes, as an independent regression check)
  - gloss<->class_id mapping is bijective and matches the persisted
    label_to_id/id_to_label JSON files

Writes reports/preprocessing/multimodal_dataset_validation_report.csv (one
row per video_id, pass/fail per check) and a .txt summary. Exits non-zero if
any check fails.

Usage:
    python scripts/validate_training_dataset.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

REPORT_COLUMNS = [
    "video_id",
    "gloss",
    "class_id",
    "split",
    "files_present",
    "feature_shape_ok",
    "mask_shape_ok",
    "no_nan_inf",
    "mask_sum_ok",
    "label_consistent",
    "status",
]


def load_split() -> pd.DataFrame:
    return pd.read_csv(
        config.MULTIMODAL_SPLIT_PATH,
        dtype={"video_id": str, "gloss": str, "class_id": int, "signer_id": str, "split": str},
    )


def load_fusion_manifest() -> pd.DataFrame:
    return pd.read_csv(config.MULTIMODAL_FUSION_MANIFEST_PATH, dtype={"video_id": str})


def check_video(row: pd.Series, target_length: int, manifest_by_id: dict) -> dict:
    video_id = row["video_id"]
    result = {
        "video_id": video_id,
        "gloss": row["gloss"],
        "class_id": int(row["class_id"]),
        "split": row["split"],
        "files_present": False,
        "feature_shape_ok": False,
        "mask_shape_ok": False,
        "no_nan_inf": False,
        "mask_sum_ok": False,
        "label_consistent": False,
        "status": "fail",
    }

    feature_path = config.MULTIMODAL_FEATURES_DIR / f"{video_id}.npy"
    mask_path = config.MULTIMODAL_MASKS_DIR / f"{video_id}.npy"
    label_path = config.MULTIMODAL_LABELS_DIR / f"{video_id}.json"

    if not (feature_path.exists() and mask_path.exists() and label_path.exists()):
        return result
    result["files_present"] = True

    features = np.load(feature_path)
    mask = np.load(mask_path)
    label = json.loads(label_path.read_text(encoding="utf-8"))

    result["feature_shape_ok"] = features.shape == (target_length, config.MULTIMODAL_FEATURE_DIM) and features.dtype == np.float32
    result["mask_shape_ok"] = mask.shape == (target_length,) and mask.dtype == bool
    result["no_nan_inf"] = bool(np.isfinite(features).all())

    manifest_row = manifest_by_id.get(video_id)
    if manifest_row is not None:
        expected_true = min(int(manifest_row["original_frames"]), target_length)
        result["mask_sum_ok"] = int(mask.sum()) == expected_true
    else:
        result["mask_sum_ok"] = False

    result["label_consistent"] = (
        label.get("class_id") == int(row["class_id"]) and label.get("gloss") == row["gloss"]
    )

    result["status"] = "pass" if all(
        result[k] for k in ("files_present", "feature_shape_ok", "mask_shape_ok", "no_nan_inf", "mask_sum_ok", "label_consistent")
    ) else "fail"
    return result


def check_dataset_integrity(split_df: pd.DataFrame) -> list[str]:
    """Dataset-wide checks that aren't per-video. Returns a list of failure
    messages - empty means everything passed."""
    failures = []

    duplicate_ids = split_df["video_id"][split_df["video_id"].duplicated()].tolist()
    if duplicate_ids:
        failures.append(f"Duplicate video_id in split CSV: {duplicate_ids}")

    valid_splits = {"train", "val", "test", "excluded"}
    bad_splits = set(split_df["split"].unique()) - valid_splits
    if bad_splits:
        failures.append(f"Unexpected split values: {bad_splits}")

    # Signer leakage: no signer should appear in more than one split within
    # the same gloss class.
    leakage = 0
    for _class_id, group in split_df[split_df["split"] != "excluded"].groupby("class_id"):
        for _signer_id, signer_group in group.groupby("signer_id"):
            if signer_group["split"].nunique() > 1:
                leakage += 1
    if leakage:
        failures.append(f"{leakage} signer/class combination(s) span more than one split (signer leakage)")

    # gloss<->class_id bijectivity, and consistency with the persisted JSON lookups.
    if split_df.groupby("gloss")["class_id"].nunique().max() != 1:
        failures.append("A gloss maps to more than one class_id in the split CSV")
    if split_df.groupby("class_id")["gloss"].nunique().max() != 1:
        failures.append("A class_id maps to more than one gloss in the split CSV")

    label_to_id = json.loads(config.MULTIMODAL_LABEL_TO_ID_PATH.read_text(encoding="utf-8"))
    id_to_label = json.loads(config.MULTIMODAL_ID_TO_LABEL_PATH.read_text(encoding="utf-8"))
    csv_label_to_id = dict(zip(split_df["gloss"], split_df["class_id"].astype(int)))
    for gloss, class_id in csv_label_to_id.items():
        if label_to_id.get(gloss) != class_id:
            failures.append(f"multimodal_label_to_id.json mismatch for gloss={gloss!r}: file says {label_to_id.get(gloss)}, split CSV says {class_id}")
            break
    for gloss, class_id in csv_label_to_id.items():
        if id_to_label.get(str(class_id)) != gloss:
            failures.append(f"multimodal_id_to_label.json mismatch for class_id={class_id}: file says {id_to_label.get(str(class_id))}, split CSV says {gloss}")
            break

    return failures


def main() -> None:
    split_df = load_split()
    manifest_df = load_fusion_manifest()
    manifest_by_id = {row["video_id"]: row for _, row in manifest_df.iterrows()}
    stats = json.loads(config.MULTIMODAL_SEQUENCE_STATS_PATH.read_text(encoding="utf-8"))
    target_length = stats["target_length"]

    non_excluded = split_df[split_df["split"] != "excluded"].reset_index(drop=True)
    per_video_results = [check_video(row, target_length, manifest_by_id) for _, row in non_excluded.iterrows()]

    config.MULTIMODAL_VALIDATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with config.MULTIMODAL_VALIDATION_REPORT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        for r in per_video_results:
            writer.writerow(r)

    n_total = len(per_video_results)
    n_pass = sum(1 for r in per_video_results if r["status"] == "pass")
    n_fail = n_total - n_pass
    failing_ids = [r["video_id"] for r in per_video_results if r["status"] == "fail"]

    integrity_failures = check_dataset_integrity(split_df)

    lines = [
        "Milestone 5 training dataset validation",
        "",
        f"Per-video checks: {n_pass}/{n_total} passed",
    ]
    if failing_ids:
        lines.append(f"Failing video_ids: {failing_ids}")
    lines.append("")
    lines.append(f"Dataset integrity checks: {'PASS' if not integrity_failures else 'FAIL'}")
    for msg in integrity_failures:
        lines.append(f"  - {msg}")

    overall_pass = n_fail == 0 and not integrity_failures
    lines.append("")
    lines.append(f"Feature dimension: {config.MULTIMODAL_FEATURE_DIM} (expected 184)")
    lines.append(f"Padding target length: {target_length}")
    lines.append("")
    lines.append(f"OVERALL: {'PASS' if overall_pass else 'FAIL'}")

    summary = "\n".join(lines)
    config.MULTIMODAL_VALIDATION_SUMMARY_PATH.write_text(summary + "\n", encoding="utf-8")
    print(summary)

    if not overall_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()

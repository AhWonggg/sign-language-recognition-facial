"""Milestone 5: fuses the three per-modality engineered feature streams
(dataset/processed/{face,hand,pose}/<video_id>.npy) into a single
training-ready (target_length, 184) tensor per video, with a matching
padding mask and label file.

Column order: face (20, face_features.CLEAN_FEATURE_COLUMNS) + hand (132,
hand_pose_features.HAND_FEATURE_COLUMNS) + pose (32,
hand_pose_features.POSE_FEATURE_COLUMNS) = 184.

Runs in two passes over dataset/metadata/multimodal_split.csv, skipping any
row with split == "excluded" (quality-excluded clips such as 70323/70348 -
see reports/preprocessing/anomalous_video_review.md - that still have
processed features on disk but were never meant to enter the training set):

  1. TRAIN-ONLY sequence-length analysis. Reads every train video's fused
     frame count and computes the config.MULTIMODAL_SEQUENCE_LENGTH_PERCENTILE
     (95th) percentile as the padding target. Val/test never contribute to
     this number - that is the leakage-prevention boundary for this stage.
  2. Pads/truncates every non-excluded video (train, val, and test alike) to
     that same target length and writes features/masks/labels.

Input:  dataset/processed/{face,hand,pose}/<video_id>.npy
        dataset/metadata/multimodal_split.csv
Output: dataset/processed/multimodal/features/<video_id>.npy  (target_length, 184) float32
        dataset/processed/multimodal/masks/<video_id>.npy     (target_length,) bool
        dataset/processed/multimodal/labels/<video_id>.json   {video_id, gloss, class_id, signer_id, split}
        dataset/metadata/multimodal_sequence_length_stats.json
        dataset/metadata/multimodal_label_to_id.json / multimodal_id_to_label.json
        dataset/metadata/multimodal_fusion_manifest.csv
        reports/preprocessing/multimodal_sequence_length_report.txt

Usage:
    python -m src.preprocessing.build_multimodal_features
    python -m src.preprocessing.build_multimodal_features --limit 5
    python -m src.preprocessing.build_multimodal_features --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src import config
from src.face_features import CLEAN_FEATURE_COLUMNS
from src.hand_pose_features import HAND_FEATURE_COLUMNS, POSE_FEATURE_COLUMNS

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

FEATURE_DIM = len(CLEAN_FEATURE_COLUMNS) + len(HAND_FEATURE_COLUMNS) + len(POSE_FEATURE_COLUMNS)
assert FEATURE_DIM == config.MULTIMODAL_FEATURE_DIM, (
    f"face+hand+pose column count {FEATURE_DIM} != config.MULTIMODAL_FEATURE_DIM {config.MULTIMODAL_FEATURE_DIM}"
)

MANIFEST_COLUMNS = [
    "video_id",
    "gloss",
    "class_id",
    "split",
    "original_frames",
    "target_length",
    "truncated",
    "feature_path",
    "mask_path",
    "label_path",
    "status",
]


@dataclass
class FusionResult:
    video_id: str
    gloss: str
    class_id: int
    split: str
    original_frames: int
    target_length: int
    truncated: bool
    feature_path: str
    mask_path: str
    label_path: str
    status: str  # "success" | "skipped" | "error"
    error: str = field(default="")


def load_split(split_csv: Path = config.MULTIMODAL_SPLIT_PATH) -> pd.DataFrame:
    """Loads the signer-safe split manifest with video_id/gloss/class_id/signer_id
    forced to string dtype - they look numeric but leading zeros
    (e.g. "00623") are significant and pandas would otherwise silently strip
    them."""
    return pd.read_csv(
        split_csv,
        dtype={"video_id": str, "gloss": str, "class_id": int, "signer_id": str, "split": str},
    )


def load_fused_features(video_id: str) -> np.ndarray:
    """Loads face/hand/pose arrays for one video and concatenates them into
    a single (frames, 184) array. Raises ValueError if the three modalities'
    frame counts don't match - they're extracted from the same video in the
    same run, so a mismatch means something upstream is broken, not
    something to silently paper over."""
    face = np.load(config.FACIAL_FEATURES_DIR / f"{video_id}.npy")
    hand = np.load(config.HAND_FEATURES_DIR / f"{video_id}.npy")
    pose = np.load(config.POSE_FEATURES_DIR / f"{video_id}.npy")

    frame_counts = {face.shape[0], hand.shape[0], pose.shape[0]}
    if len(frame_counts) != 1:
        raise ValueError(
            f"Frame count mismatch for {video_id}: face={face.shape[0]}, "
            f"hand={hand.shape[0]}, pose={pose.shape[0]}"
        )

    fused = np.concatenate([face, hand, pose], axis=1).astype(np.float32)
    if fused.shape[1] != config.MULTIMODAL_FEATURE_DIM:
        raise ValueError(f"Fused feature dim {fused.shape[1]} != {config.MULTIMODAL_FEATURE_DIM} for {video_id}")
    return fused


def compute_train_sequence_stats(
    split_df: pd.DataFrame, percentile: float = config.MULTIMODAL_SEQUENCE_LENGTH_PERCENTILE
) -> dict:
    """Computes sequence-length statistics from TRAIN split video_ids only,
    and derives the padding target length from them. Val/test frame counts
    are never read here - this is the one place leakage into preprocessing
    statistics could happen, so it stays scoped to split == "train"."""
    train_ids = split_df.loc[split_df["split"] == "train", "video_id"].tolist()
    lengths = []
    for video_id in train_ids:
        face_path = config.FACIAL_FEATURES_DIR / f"{video_id}.npy"
        lengths.append(int(np.load(face_path, mmap_mode="r").shape[0]))

    lengths_arr = np.array(lengths)
    target_length = int(math.ceil(np.percentile(lengths_arr, percentile)))

    return {
        "n_train_videos": len(lengths),
        "percentile_used": percentile,
        "min": int(lengths_arr.min()),
        "median": float(np.median(lengths_arr)),
        "mean": float(lengths_arr.mean()),
        "p90": float(np.percentile(lengths_arr, 90)),
        "p95": float(np.percentile(lengths_arr, 95)),
        "p99": float(np.percentile(lengths_arr, 99)),
        "max": int(lengths_arr.max()),
        "target_length": target_length,
    }


def write_sequence_stats(stats: dict) -> None:
    config.MULTIMODAL_SEQUENCE_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.MULTIMODAL_SEQUENCE_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    config.MULTIMODAL_SEQUENCE_LENGTH_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Multimodal (face+hand+pose) sequence length analysis",
        "Computed from TRAIN split video_ids only (leakage-safe).",
        "",
        f"n_train_videos: {stats['n_train_videos']}",
        f"min:    {stats['min']}",
        f"median: {stats['median']}",
        f"mean:   {stats['mean']:.2f}",
        f"p90:    {stats['p90']:.2f}",
        f"p95:    {stats['p95']:.2f}",
        f"p99:    {stats['p99']:.2f}",
        f"max:    {stats['max']}",
        "",
        f"Padding target length (ceil of p{stats['percentile_used']}): {stats['target_length']} frames",
    ]
    config.MULTIMODAL_SEQUENCE_LENGTH_REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def pad_or_truncate(fused: np.ndarray, target_length: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Returns (padded_features, mask, truncated). Longer-than-target
    sequences are truncated to the first target_length frames (mask all
    True); shorter sequences are zero-padded at the end (mask True for real
    frames, False for padding)."""
    frames = fused.shape[0]
    if frames >= target_length:
        return fused[:target_length], np.ones(target_length, dtype=bool), frames > target_length

    padded = np.zeros((target_length, fused.shape[1]), dtype=np.float32)
    padded[:frames] = fused
    mask = np.zeros(target_length, dtype=bool)
    mask[:frames] = True
    return padded, mask, False


def write_label_mappings(split_df: pd.DataFrame) -> None:
    """Persists the gloss<->class_id lookup already established by
    scripts/build_multimodal_split.py (verified bijective there) - no new
    encoder fit, just a stable artifact for the Dataset/validation script to
    check against."""
    pairs = split_df[["gloss", "class_id"]].drop_duplicates().sort_values("class_id")
    label_to_id = dict(zip(pairs["gloss"], pairs["class_id"].astype(int)))
    id_to_label = {str(v): k for k, v in label_to_id.items()}

    config.MULTIMODAL_LABEL_TO_ID_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.MULTIMODAL_LABEL_TO_ID_PATH.write_text(json.dumps(label_to_id, indent=2), encoding="utf-8")
    config.MULTIMODAL_ID_TO_LABEL_PATH.write_text(json.dumps(id_to_label, indent=2), encoding="utf-8")


def process_row(row: pd.Series, target_length: int, overwrite: bool) -> FusionResult:
    video_id = row["video_id"]
    feature_path = config.MULTIMODAL_FEATURES_DIR / f"{video_id}.npy"
    mask_path = config.MULTIMODAL_MASKS_DIR / f"{video_id}.npy"
    label_path = config.MULTIMODAL_LABELS_DIR / f"{video_id}.json"

    if feature_path.exists() and mask_path.exists() and label_path.exists() and not overwrite:
        original_frames = int(np.load(feature_path, mmap_mode="r").shape[0])
        return FusionResult(
            video_id=video_id,
            gloss=row["gloss"],
            class_id=int(row["class_id"]),
            split=row["split"],
            original_frames=original_frames,
            target_length=target_length,
            truncated=False,
            feature_path=str(feature_path),
            mask_path=str(mask_path),
            label_path=str(label_path),
            status="skipped",
        )

    try:
        fused = load_fused_features(video_id)
        original_frames = fused.shape[0]
        padded, mask, truncated = pad_or_truncate(fused, target_length)

        feature_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(feature_path, padded)
        np.save(mask_path, mask)
        label_path.write_text(
            json.dumps(
                {
                    "video_id": video_id,
                    "gloss": row["gloss"],
                    "class_id": int(row["class_id"]),
                    "signer_id": row["signer_id"],
                    "split": row["split"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        return FusionResult(
            video_id=video_id,
            gloss=row["gloss"],
            class_id=int(row["class_id"]),
            split=row["split"],
            original_frames=original_frames,
            target_length=target_length,
            truncated=truncated,
            feature_path=str(feature_path),
            mask_path=str(mask_path),
            label_path=str(label_path),
            status="success",
        )
    except Exception as exc:
        logger.warning("Failed to fuse %s: %s", video_id, exc)
        return FusionResult(
            video_id=video_id,
            gloss=row.get("gloss", ""),
            class_id=int(row["class_id"]) if "class_id" in row else -1,
            split=row.get("split", ""),
            original_frames=0,
            target_length=target_length,
            truncated=False,
            feature_path=str(feature_path),
            mask_path=str(mask_path),
            label_path=str(label_path),
            status="error",
            error=str(exc),
        )


def write_manifest(results: list[FusionResult], manifest_path: Path = config.MULTIMODAL_FUSION_MANIFEST_PATH) -> None:
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for result in results:
            writer.writerow({col: getattr(result, col) for col in MANIFEST_COLUMNS})


def build_multimodal_dataset(
    split_csv: Path = config.MULTIMODAL_SPLIT_PATH,
    limit: int | None = None,
    overwrite: bool = False,
) -> list[FusionResult]:
    split_df = load_split(split_csv)
    non_excluded = split_df[split_df["split"] != "excluded"].reset_index(drop=True)
    if limit:
        non_excluded = non_excluded.iloc[:limit]

    stats = compute_train_sequence_stats(split_df)
    write_sequence_stats(stats)
    write_label_mappings(split_df)
    target_length = stats["target_length"]
    logger.info("Padding target length (train p%s): %d frames", stats["percentile_used"], target_length)

    results = [
        process_row(row, target_length=target_length, overwrite=overwrite)
        for _, row in tqdm(
            non_excluded.iterrows(), total=len(non_excluded), desc="Fusing multimodal features", unit="video"
        )
    ]
    write_manifest(results)
    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fuse face+hand+pose features into training-ready tensors")
    parser.add_argument("--limit", type=int, help="Process only the first N split rows (for small-batch testing)")
    parser.add_argument("--overwrite", action="store_true", help="Reprocess and overwrite existing outputs")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    results = build_multimodal_dataset(limit=args.limit, overwrite=args.overwrite)

    succeeded = sum(1 for r in results if r.status == "success")
    skipped = sum(1 for r in results if r.status == "skipped")
    failed = sum(1 for r in results if r.status == "error")
    print(f"Done: {succeeded} succeeded, {skipped} skipped, {failed} failed out of {len(results)}")


if __name__ == "__main__":
    main()

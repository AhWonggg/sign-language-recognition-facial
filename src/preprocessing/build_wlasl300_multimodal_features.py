"""WLASL300 counterpart to src/preprocessing/build_multimodal_features.py:
fuses the three per-modality engineered feature streams
(dataset/processed/wlasl300/{face,hand,pose}/<video_id>.npy) into a single
training-ready (target_length, 184) tensor per video, with a matching
padding mask and label file. Reads dataset/metadata/wlasl300_split.csv
(scripts/build_wlasl300_split.py) instead of WLASL100's multimodal_split.csv.
Does not touch any WLASL100 file.

Column order is identical to WLASL100's: face (20) + hand (132) + pose (32)
= 184 (config.WLASL300_FACE_SLICE / WLASL300_HAND_POSE_SLICE).

Padding target length: reuses dataset/metadata/wlasl300_sequence_length_stats.json
(target_length=117) rather than recomputing a train-only percentile as
WLASL100's build script does. That file was already used to pad
dataset/processed/wlasl300/raw_face/ during the WLASL300 migration (Phase 6,
before the split existed) - reusing it here keeps this fusion's frame count,
masks, and labels byte-for-byte alignable with the raw_face ablation
(src/preprocessing/build_wlasl300_raw_face_hand_pose.py), which is required
since that script concatenates this fusion's hand+pose columns with the
already-padded raw_face array frame-by-frame. A train-only p95 recomputation
gives 116 vs. the existing 117 (see the archived WLASL300 migration report-era
data), a one-frame difference that is not worth breaking that alignment for.

Input:  dataset/processed/wlasl300/{face,hand,pose}/<video_id>.npy
        dataset/metadata/wlasl300_split.csv
        dataset/metadata/wlasl300_sequence_length_stats.json
Output: dataset/processed/wlasl300/multimodal/features/<video_id>.npy  (117, 184) float32
        dataset/processed/wlasl300/multimodal/masks/<video_id>.npy     (117,) bool
        dataset/processed/wlasl300/multimodal/labels/<video_id>.json   {video_id, gloss, class_id, signer_id, split}
        dataset/metadata/wlasl300_label_to_id.json / wlasl300_id_to_label.json
        dataset/metadata/wlasl300_multimodal_fusion_manifest.csv

Usage:
    python -m src.preprocessing.build_wlasl300_multimodal_features
    python -m src.preprocessing.build_wlasl300_multimodal_features --limit 5
    python -m src.preprocessing.build_wlasl300_multimodal_features --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src import config
from src.face_features import CLEAN_FEATURE_COLUMNS
from src.hand_pose_features import HAND_FEATURE_COLUMNS, POSE_FEATURE_COLUMNS
from src.preprocessing.build_multimodal_features import pad_or_truncate

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

FEATURE_DIM = len(CLEAN_FEATURE_COLUMNS) + len(HAND_FEATURE_COLUMNS) + len(POSE_FEATURE_COLUMNS)
assert FEATURE_DIM == config.WLASL300_FEATURE_DIM, (
    f"face+hand+pose column count {FEATURE_DIM} != config.WLASL300_FEATURE_DIM {config.WLASL300_FEATURE_DIM}"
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


def load_split(split_csv: Path = config.WLASL300_SPLIT_PATH) -> pd.DataFrame:
    return pd.read_csv(
        split_csv,
        dtype={"video_id": str, "gloss": str, "class_id": int, "signer_id": str, "split": str},
    )


def load_fused_features(video_id: str) -> np.ndarray:
    face = np.load(config.WLASL300_FACE_FEATURES_DIR / f"{video_id}.npy")
    hand = np.load(config.WLASL300_HAND_FEATURES_DIR / f"{video_id}.npy")
    pose = np.load(config.WLASL300_POSE_FEATURES_DIR / f"{video_id}.npy")

    frame_counts = {face.shape[0], hand.shape[0], pose.shape[0]}
    if len(frame_counts) != 1:
        raise ValueError(
            f"Frame count mismatch for {video_id}: face={face.shape[0]}, "
            f"hand={hand.shape[0]}, pose={pose.shape[0]}"
        )

    fused = np.concatenate([face, hand, pose], axis=1).astype(np.float32)
    if fused.shape[1] != config.WLASL300_FEATURE_DIM:
        raise ValueError(f"Fused feature dim {fused.shape[1]} != {config.WLASL300_FEATURE_DIM} for {video_id}")
    return fused


def load_target_length() -> int:
    stats = json.loads(config.WLASL300_SEQUENCE_STATS_PATH.read_text(encoding="utf-8"))
    return int(stats["target_length"])


def build_dense_class_id_map(non_excluded_df: pd.DataFrame) -> dict[int, int]:
    """WLASL300's original class_id (0-299) is not contiguous over the active
    (non-excluded) classes: class 163 ("student") has zero extracted
    instances at all, and a handful of low-data classes are excluded by the
    split builder (archived WLASL300 migration report - 296 active classes,
    not 299/300). Training a 296-way classifier directly on raw class_id
    values would let ids as high as 299 reach nn.CrossEntropyLoss, which
    requires targets in [0, num_classes). This builds a dense 0..295 mapping,
    keyed by sorted original class_id so the ordering stays human-traceable."""
    original_ids = sorted(non_excluded_df["class_id"].unique())
    return {orig: dense for dense, orig in enumerate(original_ids)}


def write_label_mappings(non_excluded_df: pd.DataFrame, dense_id_by_class: dict[int, int]) -> None:
    pairs = non_excluded_df[["gloss", "class_id"]].drop_duplicates().sort_values("class_id")
    label_to_id = {row["gloss"]: dense_id_by_class[int(row["class_id"])] for _, row in pairs.iterrows()}
    id_to_label = {str(v): k for k, v in label_to_id.items()}

    config.WLASL300_LABEL_TO_ID_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.WLASL300_LABEL_TO_ID_PATH.write_text(json.dumps(label_to_id, indent=2), encoding="utf-8")
    config.WLASL300_ID_TO_LABEL_PATH.write_text(json.dumps(id_to_label, indent=2), encoding="utf-8")


def process_row(row: pd.Series, dense_id_by_class: dict[int, int], target_length: int, overwrite: bool) -> FusionResult:
    video_id = row["video_id"]
    dense_class_id = dense_id_by_class[int(row["class_id"])]
    feature_path = config.WLASL300_MULTIMODAL_FEATURES_DIR / f"{video_id}.npy"
    mask_path = config.WLASL300_MULTIMODAL_MASKS_DIR / f"{video_id}.npy"
    label_path = config.WLASL300_MULTIMODAL_LABELS_DIR / f"{video_id}.json"

    if feature_path.exists() and mask_path.exists() and label_path.exists() and not overwrite:
        original_frames = int(np.load(feature_path, mmap_mode="r").shape[0])
        return FusionResult(
            video_id=video_id,
            gloss=row["gloss"],
            class_id=dense_class_id,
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
                    "class_id": dense_class_id,
                    "wlasl_class_id": int(row["class_id"]),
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
            class_id=dense_class_id,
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
            class_id=dense_class_id,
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


def write_manifest(
    results: list[FusionResult], manifest_path: Path = config.WLASL300_MULTIMODAL_FUSION_MANIFEST_PATH
) -> None:
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for result in results:
            writer.writerow({col: getattr(result, col) for col in MANIFEST_COLUMNS})


def build_multimodal_dataset(
    split_csv: Path = config.WLASL300_SPLIT_PATH,
    limit: int | None = None,
    overwrite: bool = False,
) -> list[FusionResult]:
    split_df = load_split(split_csv)
    non_excluded = split_df[split_df["split"] != "excluded"].reset_index(drop=True)
    if limit:
        non_excluded = non_excluded.iloc[:limit]

    dense_id_by_class = build_dense_class_id_map(non_excluded)
    write_label_mappings(non_excluded, dense_id_by_class)
    target_length = load_target_length()
    logger.info("Padding target length (reused from wlasl300_sequence_length_stats.json): %d frames", target_length)
    logger.info("Active classes (dense-remapped, excludes low-data/zero-instance classes): %d", len(dense_id_by_class))

    results = [
        process_row(row, dense_id_by_class=dense_id_by_class, target_length=target_length, overwrite=overwrite)
        for _, row in tqdm(
            non_excluded.iterrows(), total=len(non_excluded), desc="Fusing WLASL300 multimodal features", unit="video"
        )
    ]
    write_manifest(results)
    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fuse WLASL300 face+hand+pose features into training-ready tensors")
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

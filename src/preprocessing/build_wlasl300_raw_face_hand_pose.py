"""Raw-facial ablation input for WLASL300: concatenates the raw, un-engineered
478x3 MediaPipe face mesh with the engineered hand (132) and pose (32)
features, producing a (target_length, 1598) tensor per video. Unlike
WLASL100's src/preprocessing/build_raw_face_dataset.py (raw face alone, no
hand/pose), this ablation swaps only the face representation - engineered
20-dim -> raw 1434-dim - while keeping hand+pose identical to the engineered
multimodal fusion, isolating that one variable per the task's ablation design.

Reuses rather than recomputes two things already established by
src/preprocessing/build_wlasl300_multimodal_features.py:
  - target_length (117, from wlasl300_sequence_length_stats.json)
  - masks/labels (dataset/processed/wlasl300/multimodal/{masks,labels}) -
    valid here because raw landmarks and engineered hand/pose come from the
    same per-frame extraction pass, so frame counts and split assignment are
    identical (checked explicitly below, not assumed).

dataset/processed/wlasl300/raw_face/<video_id>.npy is already flattened AND
padded/truncated to target_length=117 (built during the WLASL300 migration),
so it is used as-is; only hand/pose need padding here.

Input:  dataset/processed/wlasl300/raw_face/<video_id>.npy  (117, 1434), already padded
        dataset/processed/wlasl300/{hand,pose}/<video_id>.npy  (frames, 132)/(frames, 32)
        dataset/metadata/wlasl300_split.csv
        dataset/processed/wlasl300/multimodal/masks/<video_id>.npy  (reused, not rewritten)
Output: dataset/processed/wlasl300/raw_face_hand_pose/<video_id>.npy  (117, 1598) float32

Usage:
    python -m src.preprocessing.build_wlasl300_raw_face_hand_pose
    python -m src.preprocessing.build_wlasl300_raw_face_hand_pose --limit 5
    python -m src.preprocessing.build_wlasl300_raw_face_hand_pose --overwrite
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
from tqdm import tqdm

from src import config
from src.preprocessing.build_multimodal_features import pad_or_truncate
from src.preprocessing.build_wlasl300_multimodal_features import load_split, load_target_length

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def build_fused_row(video_id: str, target_length: int) -> np.ndarray:
    raw_face = np.load(config.WLASL300_RAW_FACE_FEATURES_DIR / f"{video_id}.npy")
    if raw_face.shape != (target_length, 478 * 3):
        raise ValueError(f"Unexpected raw_face shape {raw_face.shape} for {video_id}, expected ({target_length}, 1434)")

    hand = np.load(config.WLASL300_HAND_FEATURES_DIR / f"{video_id}.npy")
    pose = np.load(config.WLASL300_POSE_FEATURES_DIR / f"{video_id}.npy")
    if hand.shape[0] != pose.shape[0]:
        raise ValueError(f"hand/pose frame count mismatch for {video_id}: hand={hand.shape[0]}, pose={pose.shape[0]}")

    hand_padded, hand_mask, _ = pad_or_truncate(hand.astype(np.float32), target_length)
    pose_padded, pose_mask, _ = pad_or_truncate(pose.astype(np.float32), target_length)
    if not np.array_equal(hand_mask, pose_mask):
        raise ValueError(f"hand/pose padding masks disagree for {video_id}")

    reused_mask = np.load(config.WLASL300_MULTIMODAL_MASKS_DIR / f"{video_id}.npy")
    if not np.array_equal(hand_mask, reused_mask):
        raise ValueError(
            f"hand/pose padding mask does not match the reused multimodal mask for {video_id} - "
            "raw_face_hand_pose frame alignment assumption is broken for this video."
        )

    fused = np.concatenate([raw_face.astype(np.float32), hand_padded, pose_padded], axis=1)
    if fused.shape[1] != config.WLASL300_RAW_FACE_HAND_POSE_DIM:
        raise ValueError(f"Fused dim {fused.shape[1]} != {config.WLASL300_RAW_FACE_HAND_POSE_DIM} for {video_id}")
    return fused


def build_raw_face_hand_pose_dataset(limit: int | None = None, overwrite: bool = False) -> dict:
    split_df = load_split()
    non_excluded = split_df[split_df["split"] != "excluded"].reset_index(drop=True)
    if limit:
        non_excluded = non_excluded.iloc[:limit]

    target_length = load_target_length()
    logger.info("Reusing WLASL300 padding target length: %d frames", target_length)

    config.WLASL300_RAW_FACE_HAND_POSE_DIR.mkdir(parents=True, exist_ok=True)

    succeeded = skipped = failed = 0
    for _, row in tqdm(
        non_excluded.iterrows(), total=len(non_excluded), desc="Fusing raw_face+hand+pose", unit="video"
    ):
        video_id = row["video_id"]
        out_path = config.WLASL300_RAW_FACE_HAND_POSE_DIR / f"{video_id}.npy"
        if out_path.exists() and not overwrite:
            skipped += 1
            continue
        try:
            fused = build_fused_row(video_id, target_length)
            np.save(out_path, fused)
            succeeded += 1
        except Exception as exc:
            logger.warning("Failed to process %s: %s", video_id, exc)
            failed += 1

    return {"succeeded": succeeded, "skipped": skipped, "failed": failed, "total": len(non_excluded)}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fuse WLASL300 raw face landmarks + hand + pose into one tensor")
    parser.add_argument("--limit", type=int, help="Process only the first N split rows (for small-batch testing)")
    parser.add_argument("--overwrite", action="store_true", help="Reprocess and overwrite existing outputs")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = build_raw_face_hand_pose_dataset(limit=args.limit, overwrite=args.overwrite)
    print(
        f"Done: {result['succeeded']} succeeded, {result['skipped']} skipped, "
        f"{result['failed']} failed out of {result['total']}"
    )


if __name__ == "__main__":
    main()

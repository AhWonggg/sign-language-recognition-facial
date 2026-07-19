"""Raw facial landmark ablation: flattens the raw (frames, 478, 3) MediaPipe
face mesh (dataset/processed/landmarks/face/<video_id>.npy) into a
training-ready (target_length, 1434) tensor per video, testing the
hypothesis that facial gloss information exists in the raw landmarks but was
lost during the 20-dim engineered feature step (src/face_features.py).

Reuses the existing padding target length from
config.MULTIMODAL_SEQUENCE_STATS_PATH (already computed from TRAIN split
face-feature frame counts) rather than recomputing it, and reuses the
existing masks/labels from dataset/processed/multimodal/{masks,labels} rather
than regenerating them - both are valid here because the engineered face
features are computed 1:1 per raw-landmark frame (extract_facial_features.py
never drops or resamples frames), so the frame counts and split assignment
are already identical.

Input:  dataset/processed/landmarks/face/<video_id>.npy   (frames, 478, 3)
        dataset/metadata/multimodal_split.csv
        dataset/metadata/multimodal_sequence_length_stats.json
Output: dataset/processed/raw_face/<video_id>.npy   (target_length, 1434) float32

Usage:
    python -m src.preprocessing.build_raw_face_dataset
    python -m src.preprocessing.build_raw_face_dataset --limit 5
    python -m src.preprocessing.build_raw_face_dataset --overwrite
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
from tqdm import tqdm

from src import config
from src.preprocessing.build_multimodal_features import load_split, pad_or_truncate

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def flatten_landmarks(video_id: str) -> np.ndarray:
    """Loads one video's raw (frames, 478, 3) landmarks and flattens the
    last two axes into (frames, 1434), preserving frame order."""
    landmarks = np.load(config.FACIAL_LANDMARKS_DIR / f"{video_id}.npy")
    if landmarks.ndim != 3 or landmarks.shape[1:] != (478, 3):
        raise ValueError(f"Unexpected landmark shape {landmarks.shape} for {video_id}, expected (frames, 478, 3)")
    flat = landmarks.reshape(landmarks.shape[0], -1).astype(np.float32)
    if flat.shape[1] != config.RAW_FACE_FEATURE_DIM:
        raise ValueError(f"Flattened dim {flat.shape[1]} != {config.RAW_FACE_FEATURE_DIM} for {video_id}")
    return flat


def build_raw_face_dataset(limit: int | None = None, overwrite: bool = False) -> dict:
    split_df = load_split()
    non_excluded = split_df[split_df["split"] != "excluded"].reset_index(drop=True)
    if limit:
        non_excluded = non_excluded.iloc[:limit]

    stats = json.loads(config.MULTIMODAL_SEQUENCE_STATS_PATH.read_text(encoding="utf-8"))
    target_length = stats["target_length"]
    logger.info("Reusing multimodal padding target length: %d frames", target_length)

    config.RAW_FACE_FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    succeeded = skipped = failed = 0
    for _, row in tqdm(non_excluded.iterrows(), total=len(non_excluded), desc="Flattening raw face landmarks", unit="video"):
        video_id = row["video_id"]
        out_path = config.RAW_FACE_FEATURES_DIR / f"{video_id}.npy"
        if out_path.exists() and not overwrite:
            skipped += 1
            continue
        try:
            flat = flatten_landmarks(video_id)

            # Sanity check against the already-built engineered face features
            # and mask - both must agree on frame count since raw landmarks
            # and engineered features come from the same per-frame loop.
            engineered_frames = int(np.load(config.FACIAL_FEATURES_DIR / f"{video_id}.npy", mmap_mode="r").shape[0])
            if flat.shape[0] != engineered_frames:
                raise ValueError(
                    f"Raw landmark frame count {flat.shape[0]} != engineered face frame count "
                    f"{engineered_frames} for {video_id}; cannot reuse multimodal masks/labels."
                )

            padded, _mask, _truncated = pad_or_truncate(flat, target_length)
            np.save(out_path, padded)
            succeeded += 1
        except Exception as exc:
            logger.warning("Failed to process %s: %s", video_id, exc)
            failed += 1

    return {"succeeded": succeeded, "skipped": skipped, "failed": failed, "total": len(non_excluded)}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Flatten raw facial landmarks into a (target_length, 1434) dataset")
    parser.add_argument("--limit", type=int, help="Process only the first N split rows (for small-batch testing)")
    parser.add_argument("--overwrite", action="store_true", help="Reprocess and overwrite existing outputs")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = build_raw_face_dataset(limit=args.limit, overwrite=args.overwrite)
    print(f"Done: {result['succeeded']} succeeded, {result['skipped']} skipped, {result['failed']} failed out of {result['total']}")


if __name__ == "__main__":
    main()

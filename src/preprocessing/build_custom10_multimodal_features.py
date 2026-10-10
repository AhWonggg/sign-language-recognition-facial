"""Custom10 counterpart of build_wlasl300_multimodal_features.py /
build_wlasl300_raw_face_hand_pose.py: fuses each included clip's per-modality
arrays into one padded training tensor.

Column order matches WLASL300's raw_face_hand_pose layout exactly
(raw_face[0:1434] + hand[1434:1566] + pose[1566:1598]), so every model in
src/models/fusion_variants.py - hand-only, face-only and the face+hand fusion
models - reads this one tensor through its own slice.

Missing modalities are carried through, never filled in: a frame with no
detected face or hand keeps the zero rows the extraction stage wrote, and each
clip's label file records how many frames really had each modality. A clip is
only skipped (status "error") when a modality's array is absent or the frame
counts disagree, i.e. when extraction itself failed for it.

Padding length is the config.CUSTOM10_SEQUENCE_LENGTH_PERCENTILE-th
percentile of TRAIN clip lengths only; val/test never influence it.

Input:  dataset/processed/custom10/landmarks/face/<video_id>.npy   (frames, 478, 3)
        dataset/processed/custom10/{hand,pose}/<video_id>.npy       (frames, 132) / (frames, 32)
        dataset/metadata/custom10_samples.csv
Output: dataset/processed/custom10/raw_face_hand_pose/<video_id>.npy  (target_length, 1598) float32
        dataset/processed/custom10/masks/<video_id>.npy               (target_length,) bool
        dataset/processed/custom10/labels/<video_id>.json
        dataset/metadata/custom10_sequence_length_stats.json
        dataset/metadata/custom10_multimodal_fusion_manifest.csv

Usage:
    python -m src.preprocessing.build_custom10_multimodal_features
    python -m src.preprocessing.build_custom10_multimodal_features --overwrite
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
from tqdm import tqdm

from src import config, custom10
from src.face_features import is_valid_frame
from src.hand_pose_features import HAND_FEATURE_COLUMNS, POSE_FEATURE_COLUMNS
from src.preprocessing.build_multimodal_features import pad_or_truncate

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RAW_FACE_DIM = 478 * 3
_HAND_FLAGS = [HAND_FEATURE_COLUMNS.index(c) for c in ("left_hand_detected", "right_hand_detected")]
_POSE_FLAG = POSE_FEATURE_COLUMNS.index("pose_detected")

MANIFEST_COLUMNS = [
    "video_id",
    "gloss",
    "class_id",
    "split",
    "source",
    "original_frames",
    "target_length",
    "truncated",
    "hand_frames",
    "face_frames",
    "status",
    "error",
]


def fuse_arrays(face_landmarks: np.ndarray, hand: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """(frames, 478, 3) + (frames, 132) + (frames, 32) -> (frames, 1598)."""
    if face_landmarks.ndim != 3 or face_landmarks.shape[1:] != (478, 3):
        raise ValueError(f"unexpected face landmark shape {face_landmarks.shape}")
    if hand.ndim != 2 or hand.shape[1] != len(HAND_FEATURE_COLUMNS):
        raise ValueError(f"unexpected hand feature shape {hand.shape}")
    if pose.ndim != 2 or pose.shape[1] != len(POSE_FEATURE_COLUMNS):
        raise ValueError(f"unexpected pose feature shape {pose.shape}")
    if not (face_landmarks.shape[0] == hand.shape[0] == pose.shape[0]):
        raise ValueError(
            f"frame count mismatch: face={face_landmarks.shape[0]} hand={hand.shape[0]} pose={pose.shape[0]}"
        )
    flat_face = face_landmarks.reshape(face_landmarks.shape[0], RAW_FACE_DIM)
    fused = np.concatenate([flat_face, hand, pose], axis=1).astype(np.float32)
    assert fused.shape[1] == config.CUSTOM10_FEATURE_DIM
    return fused


def load_clip_arrays(video_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.load(config.CUSTOM10_FACIAL_LANDMARKS_DIR / f"{video_id}.npy"),
        np.load(config.CUSTOM10_HAND_FEATURES_DIR / f"{video_id}.npy"),
        np.load(config.CUSTOM10_POSE_FEATURES_DIR / f"{video_id}.npy"),
    )


def compute_target_length(train_lengths: list[int]) -> dict:
    if not train_lengths:
        raise ValueError("no train clip could be loaded - run scripts/run_custom10_extraction.py first")
    lengths = np.array(train_lengths)
    target = max(int(np.percentile(lengths, config.CUSTOM10_SEQUENCE_LENGTH_PERCENTILE)), 1)
    return {
        "target_length": target,
        "percentile": config.CUSTOM10_SEQUENCE_LENGTH_PERCENTILE,
        "computed_from": "train split only",
        "n_train_videos": int(len(lengths)),
        "min": int(lengths.min()),
        "median": float(np.median(lengths)),
        "max": int(lengths.max()),
    }


def build(overwrite: bool = False) -> list[dict]:
    samples = custom10.load_included()

    loaded: dict[str, np.ndarray] = {}
    results: list[dict] = []
    for row in tqdm(samples.to_dict("records"), desc="Fusing custom10 features", unit="clip"):
        base = {col: "" for col in MANIFEST_COLUMNS}
        base.update(
            video_id=row["video_id"], gloss=row["gloss"], class_id=row["class_id"], split=row["split"], source=row["source"]
        )
        try:
            face, hand, pose = load_clip_arrays(row["video_id"])
            fused = fuse_arrays(face, hand, pose)
            if fused.shape[0] == 0:
                raise ValueError("clip has zero frames")
            loaded[row["video_id"]] = fused
            base.update(
                original_frames=int(fused.shape[0]),
                hand_frames=int((hand[:, _HAND_FLAGS] > 0.5).any(axis=1).sum()),
                face_frames=int(sum(is_valid_frame(f) for f in face)),
                pose_frames=int((pose[:, _POSE_FLAG] > 0.5).sum()),
                status="success",
            )
        except Exception as exc:
            logger.warning("Cannot fuse %s: %s", row["video_id"], exc)
            base.update(status="error", error=str(exc))
        results.append(base)

    train_lengths = [r["original_frames"] for r in results if r["status"] == "success" and r["split"] == "train"]
    stats = compute_target_length(train_lengths)
    target_length = stats["target_length"]
    config.CUSTOM10_SEQUENCE_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info("Padding target length (train p%d): %d frames", stats["percentile"], target_length)

    for directory in (config.CUSTOM10_RAW_FACE_HAND_POSE_DIR, config.CUSTOM10_MASKS_DIR, config.CUSTOM10_LABELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    for result in results:
        if result["status"] != "success":
            continue
        video_id = result["video_id"]
        feature_path = config.CUSTOM10_RAW_FACE_HAND_POSE_DIR / f"{video_id}.npy"
        padded, mask, truncated = pad_or_truncate(loaded[video_id], target_length)
        result.update(target_length=target_length, truncated=truncated)
        if feature_path.exists() and not overwrite and np.load(feature_path, mmap_mode="r").shape == padded.shape:
            result["status"] = "skipped"
        else:
            np.save(feature_path, padded)
            np.save(config.CUSTOM10_MASKS_DIR / f"{video_id}.npy", mask)
        frames = result["original_frames"]
        label = {
            "video_id": video_id,
            "gloss": result["gloss"],
            "class_id": int(result["class_id"]),
            "split": result["split"],
            "source": result["source"],
            "frames": frames,
            "hand_frames": result["hand_frames"],
            "face_frames": result["face_frames"],
            "has_hand": result["hand_frames"] > 0,
            "has_face": result["face_frames"] > 0,
        }
        (config.CUSTOM10_LABELS_DIR / f"{video_id}.json").write_text(json.dumps(label, indent=2), encoding="utf-8")

    pd.DataFrame(results)[MANIFEST_COLUMNS].to_csv(config.CUSTOM10_FUSION_MANIFEST_PATH, index=False)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Fuse custom10 face+hand+pose arrays into training tensors")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    results = build(overwrite=args.overwrite)
    counts = pd.Series([r["status"] for r in results]).value_counts().to_dict()
    ok = [r for r in results if r["status"] != "error"]
    print(f"Fused {len(results)} included clips: {counts}")
    print(f"  with hand frames: {sum(r['hand_frames'] > 0 for r in ok)}   with face frames: {sum(r['face_frames'] > 0 for r in ok)}"
          f"   with both: {sum(r['hand_frames'] > 0 and r['face_frames'] > 0 for r in ok)}")
    for r in results:
        if r["status"] == "error":
            print(f"  ERROR {r['video_id']}: {r['error']}")


if __name__ == "__main__":
    main()

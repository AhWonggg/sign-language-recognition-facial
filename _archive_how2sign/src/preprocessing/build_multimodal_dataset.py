"""Milestone 4, Stage 3: feature fusion - face + hand + pose -> one array.

Concatenates each clip's cleaned facial features (frames, 20 - see
src/preprocessing/clean_facial_features.py) with its engineered body
(hand+pose) features (frames, 164 - see extract_hand_pose_features.py) along
the feature axis, producing a single (frames, 184) multimodal sequence per
clip:

    [ face (20) | left_hand (69) | right_hand (69) | pose (32) ] = 184

This stage does NOT re-run any detector - it only reads what earlier stages
already saved, and does not resolve *why* a clip's frame counts might
disagree between the face and body pipelines (different crop regions can in
rare cases produce different total_frames if a video's frame count itself is
ambiguous to OpenCV) - it truncates to the shorter length and logs it.

Input:  data/features/facial_clean/<clip_id>.npy   (frames_a, 20)
        data/features/body/<clip_id>.npy           (frames_b, 164)
Output: data/features/multimodal/<clip_id>.npy     (min(frames_a, frames_b), 184)
        data/metadata/multimodal_feature_manifest.csv
        data/metadata/multimodal_feature_order.json
        reports/preprocessing/multimodal_fusion_summary.txt

Usage:
    python -m src.preprocessing.build_multimodal_dataset --clip-id xxx
    python -m src.preprocessing.build_multimodal_dataset --limit 5
    python -m src.preprocessing.build_multimodal_dataset --limit 5 --overwrite
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src import config
from src.face_features import CLEAN_FEATURE_COLUMNS as FACE_FEATURE_COLUMNS
from src.hand_pose_features import BODY_FEATURE_COLUMNS

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Fixed column order for every multimodal array: face block, then body block
# (hand block, then pose block - see BODY_FEATURE_COLUMNS in
# src/hand_pose_features.py). Any consumer of data/features/multimodal/*.npy
# should index columns via this list (also saved to
# data/metadata/multimodal_feature_order.json), not by position alone.
MULTIMODAL_FEATURE_COLUMNS = FACE_FEATURE_COLUMNS + BODY_FEATURE_COLUMNS

MANIFEST_COLUMNS = [
    "clip_id",
    "face_feature_path",
    "body_feature_path",
    "multimodal_feature_path",
    "face_frames",
    "body_frames",
    "fused_frames",
    "frame_mismatch",
    "number_of_features",
    "status",
]


@dataclass
class FusionResult:
    clip_id: str
    face_feature_path: str
    body_feature_path: str
    multimodal_feature_path: str
    face_frames: int
    body_frames: int
    fused_frames: int
    frame_mismatch: bool
    number_of_features: int
    status: str  # "success" | "skipped" | "error"
    error: str = field(default="")


def fuse_clip(face_features: np.ndarray, body_features: np.ndarray) -> tuple[np.ndarray, bool]:
    """Concatenates one clip's (frames_a, 20) face array and (frames_b, 164)
    body array into (min(frames_a, frames_b), 184), truncating the longer of
    the two if they disagree. Returns (fused_array, frame_mismatch)."""
    face_frames = face_features.shape[0]
    body_frames = body_features.shape[0]
    mismatch = face_frames != body_frames

    min_frames = min(face_frames, body_frames)
    fused = np.concatenate([face_features[:min_frames], body_features[:min_frames]], axis=1)
    return fused.astype(np.float32), mismatch


def _skipped_result(
    clip_id: str, face_path: Path, body_path: Path, output_path: Path
) -> FusionResult:
    try:
        arr = np.load(output_path, mmap_mode="r")
        fused_frames, number_of_features = int(arr.shape[0]), int(arr.shape[1])
    except Exception:
        fused_frames = number_of_features = -1

    return FusionResult(
        clip_id=clip_id,
        face_feature_path=str(face_path),
        body_feature_path=str(body_path),
        multimodal_feature_path=str(output_path),
        face_frames=-1,
        body_frames=-1,
        fused_frames=fused_frames,
        frame_mismatch=False,
        number_of_features=number_of_features,
        status="skipped",
    )


def process_single_clip(
    clip_id: str,
    face_dir: Path = config.FACIAL_CLEAN_FEATURES_DIR,
    body_dir: Path = config.BODY_FEATURES_DIR,
    output_dir: Path = config.MULTIMODAL_FEATURES_DIR,
    overwrite: bool = False,
) -> FusionResult:
    face_path = Path(face_dir) / f"{clip_id}.npy"
    body_path = Path(body_dir) / f"{clip_id}.npy"
    output_path = Path(output_dir) / f"{clip_id}.npy"

    if output_path.exists() and not overwrite:
        return _skipped_result(clip_id, face_path, body_path, output_path)

    try:
        if not face_path.exists():
            raise FileNotFoundError(f"Missing cleaned facial feature file: {face_path}")
        if not body_path.exists():
            raise FileNotFoundError(f"Missing body feature file: {body_path}")

        face_features = np.load(face_path)
        body_features = np.load(body_path)

        if face_features.ndim != 2 or face_features.shape[1] != len(FACE_FEATURE_COLUMNS):
            raise ValueError(
                f"Unexpected face feature shape {face_features.shape}, "
                f"expected (frames, {len(FACE_FEATURE_COLUMNS)})"
            )
        if body_features.ndim != 2 or body_features.shape[1] != len(BODY_FEATURE_COLUMNS):
            raise ValueError(
                f"Unexpected body feature shape {body_features.shape}, "
                f"expected (frames, {len(BODY_FEATURE_COLUMNS)})"
            )

        fused, mismatch = fuse_clip(face_features, body_features)
        if mismatch:
            logger.warning(
                "%s: face frames (%d) != body frames (%d); truncated to %d",
                clip_id,
                face_features.shape[0],
                body_features.shape[0],
                fused.shape[0],
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, fused)

        return FusionResult(
            clip_id=clip_id,
            face_feature_path=str(face_path),
            body_feature_path=str(body_path),
            multimodal_feature_path=str(output_path),
            face_frames=int(face_features.shape[0]),
            body_frames=int(body_features.shape[0]),
            fused_frames=int(fused.shape[0]),
            frame_mismatch=mismatch,
            number_of_features=int(fused.shape[1]),
            status="success",
        )
    except Exception as exc:
        logger.warning("Failed to fuse %s: %s", clip_id, exc)
        return FusionResult(
            clip_id=clip_id,
            face_feature_path=str(face_path),
            body_feature_path=str(body_path),
            multimodal_feature_path=str(output_path),
            face_frames=0,
            body_frames=0,
            fused_frames=0,
            frame_mismatch=False,
            number_of_features=0,
            status="error",
            error=str(exc),
        )


def write_manifest(results: list[FusionResult], manifest_path: Path) -> None:
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for result in results:
            writer.writerow({col: getattr(result, col) for col in MANIFEST_COLUMNS})


def write_feature_order(path: Path = config.DATA_METADATA_DIR / "multimodal_feature_order.json") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "total_features": len(MULTIMODAL_FEATURE_COLUMNS),
        "face_features": FACE_FEATURE_COLUMNS,
        "hand_features": BODY_FEATURE_COLUMNS[: len(BODY_FEATURE_COLUMNS) - 32],
        "pose_features": BODY_FEATURE_COLUMNS[len(BODY_FEATURE_COLUMNS) - 32 :],
        "column_order": MULTIMODAL_FEATURE_COLUMNS,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_summary(results: list[FusionResult], summary_path: Path) -> None:
    succeeded = [r for r in results if r.status == "success"]
    mismatched = [r for r in succeeded if r.frame_mismatch]
    lines = [
        "=== Milestone 4 Multimodal Fusion Summary ===",
        f"Generated: {datetime.datetime.now().isoformat(timespec='seconds')}",
        "",
        f"Clips processed: {len(results)}",
        f"Succeeded: {len(succeeded)}",
        f"Skipped (already existed): {sum(1 for r in results if r.status == 'skipped')}",
        f"Errors: {sum(1 for r in results if r.status == 'error')}",
        f"Face/body frame-count mismatches (truncated): {len(mismatched)}",
        f"Feature dimension per frame: {len(MULTIMODAL_FEATURE_COLUMNS)} "
        f"({len(FACE_FEATURE_COLUMNS)} face + {len(BODY_FEATURE_COLUMNS)} body)",
    ]
    if mismatched:
        lines.append("")
        lines.append("Mismatched clips:")
        for r in mismatched:
            lines.append(f"  {r.clip_id}: face={r.face_frames}, body={r.body_frames}, fused={r.fused_frames}")

    summary_path = Path(summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def process_clips(
    clip_ids: list[str],
    output_dir: Path = config.MULTIMODAL_FEATURES_DIR,
    manifest_path: Path = config.MULTIMODAL_FEATURE_MANIFEST_PATH,
    summary_path: Path = config.MULTIMODAL_FUSION_SUMMARY_PATH,
    overwrite: bool = False,
) -> list[FusionResult]:
    results = [
        process_single_clip(clip_id, output_dir=output_dir, overwrite=overwrite)
        for clip_id in tqdm(clip_ids, desc="Fusing face+body features", unit="clip")
    ]
    write_manifest(results, manifest_path)
    write_feature_order()
    write_summary(results, summary_path)
    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fuse cleaned facial features with hand+pose features")
    parser.add_argument("--clip-id", help="Process a single clip by id (for testing one clip)")
    parser.add_argument(
        "--limit",
        type=int,
        help="Process only the first N clips present in both facial_clean and body feature dirs",
    )
    parser.add_argument("--overwrite", action="store_true", help="Reprocess and overwrite existing .npy files")
    parser.add_argument("--all", action="store_true", help="Process every clip present in both feature dirs")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    available = sorted(
        {p.stem for p in config.FACIAL_CLEAN_FEATURES_DIR.glob("*.npy")}
        & {p.stem for p in config.BODY_FEATURES_DIR.glob("*.npy")}
    )

    if args.clip_id:
        clip_ids = [args.clip_id]
    elif args.limit:
        clip_ids = available[: args.limit]
    elif args.all:
        clip_ids = available
    else:
        raise SystemExit(
            "Pass --clip-id <id> to process one clip, --limit N for a small batch, "
            "or --all for the full dataset."
        )

    results = process_clips(clip_ids, overwrite=args.overwrite)

    succeeded = sum(1 for r in results if r.status == "success")
    skipped = sum(1 for r in results if r.status == "skipped")
    failed = sum(1 for r in results if r.status == "error")
    print(f"Done: {succeeded} succeeded, {skipped} skipped, {failed} failed out of {len(results)}")


if __name__ == "__main__":
    main()

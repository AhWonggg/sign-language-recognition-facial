"""Rebuilds data/metadata/facial_landmark_manifest.csv directly from the
saved .npy landmark files in data/features/facial_landmarks/, without
re-running MediaPipe.

The .npy files are the source of truth for what was actually detected; this
just re-derives the summary CSV from them. Useful for recovering a manifest
whose write raced with a concurrent process (writes from two processes to
the same manifest path can interleave and produce stale/corrupted rows even
when every underlying .npy file is intact).

Usage:
    python -m src.preprocessing.rebuild_landmark_manifest
"""

from __future__ import annotations

import numpy as np

from src import config
from src.face_features import is_valid_frame
from src.preprocessing.extract_facial_landmarks import ExtractionResult, write_manifest


def rebuild() -> list[ExtractionResult]:
    npy_files = sorted(config.FACIAL_LANDMARKS_DIR.glob("*.npy"))
    results: list[ExtractionResult] = []

    for npy_path in npy_files:
        clip_id = npy_path.stem
        video_path = config.DATA_CLIPS_DIR / f"{clip_id}.mp4"
        arr = np.load(npy_path)
        total_frames = int(arr.shape[0])
        detected_frames = sum(1 for frame in arr if is_valid_frame(frame))
        detection_rate = round(detected_frames / total_frames, 4) if total_frames else 0.0

        results.append(
            ExtractionResult(
                clip_id=clip_id,
                video_path=str(video_path),
                output_path=str(npy_path),
                total_frames=total_frames,
                detected_frames=detected_frames,
                detection_rate=detection_rate,
                landmark_shape=str(arr.shape),
                status="success",
            )
        )

    write_manifest(results, config.FACIAL_LANDMARK_MANIFEST_PATH)
    return results


def main() -> None:
    results = rebuild()
    print(f"Rebuilt manifest for {len(results)} clips -> {config.FACIAL_LANDMARK_MANIFEST_PATH}")


if __name__ == "__main__":
    main()

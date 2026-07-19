"""One-off inspection of the three anomalous videos flagged by subset validation
(56556 face_detection_rate=0.0, 70323 and 70348 with abnormally high frame counts).

Reads each video directly with OpenCV to report duration/frame count/fps/resolution
and saves first/middle/last frame previews to outputs/debug/anomalous_review/ so they
can be reviewed visually. Does not touch dataset/videos or dataset/processed.

Usage:
    python scripts/inspect_anomalous_videos.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

VIDEO_IDS = ["56556", "70323", "70348"]
OUT_DIR = config.OUTPUTS_DIR / "debug" / "anomalous_review"


def inspect(video_id: str) -> dict:
    path = config.DATA_VIDEOS_DIR / f"{video_id}.mp4"
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"video_id": video_id, "error": f"could not open {path}"}

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = frame_count / fps if fps else None

    indices = {
        "first": 0,
        "middle": max(frame_count // 2, 0),
        "last": max(frame_count - 1, 0),
    }
    saved = {}
    for label, idx in indices.items():
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            out_path = OUT_DIR / f"{video_id}_{label}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved[label] = str(out_path.relative_to(config.PROJECT_ROOT)).replace("\\", "/")
        else:
            saved[label] = None

    cap.release()

    return {
        "video_id": video_id,
        "frame_count": frame_count,
        "fps": round(fps, 3) if fps else None,
        "duration_sec": round(duration_sec, 2) if duration_sec else None,
        "resolution": f"{width}x{height}",
        "previews": saved,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = [inspect(vid) for vid in VIDEO_IDS]
    for r in results:
        print(json.dumps(r, indent=2))
    out_json = OUT_DIR / "inspection_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_json}")


if __name__ == "__main__":
    main()

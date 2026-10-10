"""Milestone 7 deployment validation: runs the real-world demo recordings
(data/raw/demo_dataset/, 20 videos hand-recorded outside WLASL for this
purpose - see data/metadata/demo_dataset_manifest.csv) through the exact
production inference pipeline (src/inference.py::SignPredictor, the same
code path the Flask app and webcam demo use) and records per-video
predictions plus condition metadata for robustness analysis.

Read-only with respect to the model: loads the existing Hand-only
Transformer checkpoint, no training or fine-tuning occurs.

Usage:
    python scripts/evaluate_demo_dataset.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import config
from src.inference import SignPredictor

MANIFEST_PATH = config.PROJECT_ROOT / "data" / "metadata" / "demo_dataset_manifest.csv"
OUTPUT_PATH = config.PROJECT_ROOT / "results" / "demo_dataset_predictions.csv"


def main() -> None:
    manifest = pd.read_csv(MANIFEST_PATH)
    # Evaluates the archived WLASL300 model, not the current custom10 one.
    predictor = SignPredictor(profile="wlasl300")

    rows = []
    top1_correct = 0
    top5_correct = 0

    for i, row in manifest.iterrows():
        video_path = config.PROJECT_ROOT / row["video_path"]
        true_label = row["word_label"].lower()

        t0 = time.perf_counter()
        try:
            result = predictor.predict_video(video_path)
        except Exception as exc:
            print(f"[{i + 1}/{len(manifest)}] {video_path.name}: ERROR - {exc}")
            rows.append(
                {
                    "video_path": row["video_path"],
                    "word_label": row["word_label"],
                    "lighting_condition": row["lighting_condition"],
                    "camera_angle": row["camera_angle"],
                    "hand_position": row["hand_position"],
                    "validation_status": row["validation_status"],
                    "true_label": true_label,
                    "predicted_label": None,
                    "top5_predictions": None,
                    "confidence": None,
                    "correct": False,
                    "hand_detection_rate": None,
                    "processing_time_seconds": time.perf_counter() - t0,
                    "error": str(exc),
                }
            )
            continue

        elapsed = time.perf_counter() - t0
        pred_glosses = [p.gloss for p in result.predictions]
        is_top1 = pred_glosses[0] == true_label
        is_top5 = true_label in pred_glosses
        top1_correct += int(is_top1)
        top5_correct += int(is_top5)

        rows.append(
            {
                "video_path": row["video_path"],
                "word_label": row["word_label"],
                "lighting_condition": row["lighting_condition"],
                "camera_angle": row["camera_angle"],
                "hand_position": row["hand_position"],
                "validation_status": row["validation_status"],
                "true_label": true_label,
                "predicted_label": pred_glosses[0],
                "top5_predictions": "; ".join(
                    f"{p.gloss}:{p.confidence:.4f}" for p in result.predictions
                ),
                "confidence": round(result.predictions[0].confidence, 4),
                "correct": is_top1,
                "top5_correct": is_top5,
                "hand_detection_rate": round(result.hand_detection_rate, 4),
                "processing_time_seconds": round(elapsed, 3),
                "warning": result.warning,
                "error": None,
            }
        )
        print(
            f"[{i + 1}/{len(manifest)}] {video_path.name}: "
            f"true={true_label} pred={pred_glosses[0]} ({result.predictions[0].confidence:.3f}) "
            f"{'OK' if is_top1 else 'WRONG'}"
        )

    results_df = pd.DataFrame(rows)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)

    n = len(manifest)
    print("\n=== Demo dataset evaluation ===")
    print(f"n_videos={n} top1_accuracy={top1_correct / n:.4f} top5_accuracy={top5_correct / n:.4f}")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

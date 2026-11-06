"""Milestone 7 "final evaluation" (Task 5, automated portion): runs the
production inference pipeline (src/inference.py - raw .mp4 in, prediction
out, the same code path the Flask app and webcam demo use) end-to-end over
every WLASL300 test-split video, and checks that its top-1/top-5 accuracy
reproduces the offline-features evaluation reported in
the archived WLASL300 experiment report (docs/PROJECT_DOCUMENTATION.md §12.1; Experiment A: 27.33% test acc, 55.00%
top-5) - a live-pipeline correctness check, not a re-run of training.

This also doubles as an automated "unseen signer" evaluation: WLASL300's
split is signer-disjoint (archived WLASL300 migration report), so every test
video here is from a signer the model never saw in training - exactly the
generalization axis Milestone 7 Task 5 asks about. It does NOT cover
lighting, camera-angle, or hand-position variation beyond what's naturally
present across WLASL's source videos - those require a live human
tester and are listed as a manual checklist in
the archived WLASL300 system-integration report instead of being simulated here.

Usage:
    python scripts/validate_inference_pipeline.py
    python scripts/validate_inference_pipeline.py --limit 30
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import config
from src.inference import SignPredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="Only test the first N test-split videos")
    parser.add_argument(
        "--output",
        type=Path,
        default=config.MODELS_OUTPUT_DIR / "wlasl300_analysis" / "inference_pipeline_validation.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Evaluates the archived WLASL300 model, not the current custom10 one.
    predictor = SignPredictor(profile="wlasl300")

    split_df = pd.read_csv(config.WLASL300_SPLIT_PATH, dtype={"video_id": str, "gloss": str})
    test_rows = split_df[split_df["split"] == "test"].reset_index(drop=True)
    if args.limit:
        test_rows = test_rows.head(args.limit)

    results = []
    top1_correct = 0
    top5_correct = 0
    errors = 0
    low_detection = 0
    t_start = time.time()

    for i, row in test_rows.iterrows():
        video_id, true_gloss = row["video_id"], row["gloss"]
        video_path = config.DATA_VIDEOS_DIR / f"{video_id}.mp4"
        try:
            result = predictor.predict_video(video_path)
        except Exception as exc:
            print(f"[{i+1}/{len(test_rows)}] {video_id}: ERROR - {exc}")
            errors += 1
            results.append({"video_id": video_id, "true_gloss": true_gloss, "error": str(exc)})
            continue

        pred_glosses = [p.gloss for p in result.predictions]
        is_top1 = pred_glosses[0] == true_gloss
        is_top5 = true_gloss in pred_glosses
        top1_correct += int(is_top1)
        top5_correct += int(is_top5)
        if result.warning:
            low_detection += 1

        results.append(
            {
                "video_id": video_id,
                "true_gloss": true_gloss,
                "top1_gloss": pred_glosses[0],
                "top1_confidence": result.predictions[0].confidence,
                "top5_glosses": pred_glosses,
                "top1_correct": is_top1,
                "top5_correct": is_top5,
                "hand_detection_rate": result.hand_detection_rate,
                "processing_fps": result.processing_fps,
                "warning": result.warning,
            }
        )
        if (i + 1) % 25 == 0:
            elapsed = time.time() - t_start
            print(
                f"[{i+1}/{len(test_rows)}] running top1={top1_correct/(i+1):.4f} "
                f"top5={top5_correct/(i+1):.4f} elapsed={elapsed:.0f}s"
            )

    n = len(test_rows) - errors
    summary = {
        "n_videos": len(test_rows),
        "n_errors": errors,
        "n_low_hand_detection": low_detection,
        "top1_accuracy": top1_correct / n if n else 0.0,
        "top5_accuracy": top5_correct / n if n else 0.0,
        "wall_clock_seconds": time.time() - t_start,
        "reference_offline_top1_accuracy": 0.2733,
        "reference_offline_top5_accuracy": 0.5500,
    }
    print("\n=== Inference pipeline validation ===")
    print(json.dumps(summary, indent=2))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()

"""End-to-end check of the custom10 production pipeline: runs raw test-split
videos through src/inference.py::SignPredictor (the code path app.py and the
webcam demo use) and compares against the labels in custom10_samples.csv.

This is what ties preprocessing and inference together: the offline test
accuracy in metrics.json comes from pre-extracted tensors, this number comes
from decoding the video and extracting landmarks again inside the predictor.
If the two disagree, the label map or feature layout has drifted.

Also records per-clip latency and hand/face detection rates.

Self-recorded clips are evaluated only with --self-recorded, and only if
config.SELF_RECORDED_ENABLED is on and the clips exist; otherwise the script
says so and exits without inventing a result.

Usage:
    python scripts/evaluate_custom10.py                      # default run, test split
    python scripts/evaluate_custom10.py --run-name face_hand_joint_transformer
    python scripts/evaluate_custom10.py --limit 10
    python scripts/evaluate_custom10.py --self-recorded
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from src import config, custom10, vocabulary
from src.inference import SignPredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", default=config.CUSTOM10_DEFAULT_RUN_NAME)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-face-report", action="store_true", help="Skip face detection when the model does not use it")
    parser.add_argument("--self-recorded", action="store_true", help="Evaluate the self-recorded clips instead")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.self_recorded:
        status = custom10.self_recorded_status()
        if not status["available"]:
            raise SystemExit(f"Self-recorded evaluation not run: {status['message']}.")
        rows = pd.DataFrame(custom10.load_self_recorded_rows())
        tag = "self_recorded"
    else:
        samples = custom10.load_included()
        rows = samples[samples["split"] == args.split].reset_index(drop=True)
        rows["video_path"] = [str(custom10.video_path_for(v)) for v in rows["video_id"]]
        tag = args.split
    if args.limit:
        rows = rows.head(args.limit)

    run_dir = config.CUSTOM10_MODELS_OUTPUT_DIR / args.run_name
    predictor = SignPredictor(
        checkpoint_path=run_dir / "checkpoint.pt",
        profile="custom10",
        report_face_detection=False if args.no_face_report else None,
    )
    print(f"Model: {predictor.model_name} | modalities: {sorted(predictor.modalities)} | clips: {len(rows)}")

    records = []
    t_start = time.time()
    for i, row in enumerate(rows.to_dict("records")):
        record = {"video_id": row["video_id"], "source": row["source"], "true": row["gloss"]}
        try:
            result = predictor.predict_video(Path(row["video_path"]), top_k=3)
            record.update(
                predicted=result.top1.gloss,
                confidence=round(result.top1.confidence, 4),
                top3="|".join(p.gloss for p in result.predictions),
                frames=result.num_frames,
                hand_rate=round(result.hand_detection_rate, 4),
                face_rate=None if result.face_detection_rate is None else round(result.face_detection_rate, 4),
                extraction_seconds=round(result.extraction_seconds, 3),
                inference_seconds=round(result.inference_seconds, 4),
                total_seconds=round(result.total_seconds, 3),
                processing_fps=round(result.processing_fps, 2),
                warning=result.warning or "",
                error="",
            )
        except Exception as exc:
            record.update(predicted="", error=str(exc))
        records.append(record)
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(rows)}")

    df = pd.DataFrame(records)
    ok = df[df["error"] == ""]
    labels = list(vocabulary.TARGET_WORDS)
    summary = {
        "run_name": args.run_name,
        "model": predictor.model_name,
        "modalities_used": sorted(predictor.modalities),
        "face_detector_run": predictor.run_face,
        "evaluated_on": tag,
        "clips": int(len(df)),
        "errors": int((df["error"] != "").sum()),
        # Errors count as wrong: accuracy is over every clip attempted.
        "top1_accuracy": round(float((ok["predicted"] == ok["true"]).sum() / len(df)), 4) if len(df) else None,
        "top3_accuracy": round(float(sum(t in p.split("|") for t, p in zip(ok["true"], ok["top3"])) / len(df)), 4) if len(df) else None,
        "wall_seconds": round(time.time() - t_start, 1),
    }
    if len(ok):
        report = classification_report(ok["true"], ok["predicted"], labels=labels, output_dict=True, zero_division=0)
        summary.update(
            macro_precision=round(report["macro avg"]["precision"], 4),
            macro_recall=round(report["macro avg"]["recall"], 4),
            macro_f1=round(report["macro avg"]["f1-score"], 4),
            per_class={label: report[label] for label in labels},
            confusion_matrix={"labels": labels, "rows_true_cols_predicted": confusion_matrix(ok["true"], ok["predicted"], labels=labels).tolist()},
            by_source={
                source: {"clips": int(len(g)), "top1_accuracy": round(float((g["predicted"] == g["true"]).mean()), 4)}
                for source, g in ok.groupby("source")
            },
            latency={
                "mean_frames_per_clip": round(float(ok["frames"].mean()), 1),
                "mean_total_seconds_per_clip": round(float(ok["total_seconds"].mean()), 3),
                "median_total_seconds_per_clip": round(float(ok["total_seconds"].median()), 3),
                "p95_total_seconds_per_clip": round(float(np.percentile(ok["total_seconds"], 95)), 3),
                "mean_processing_fps": round(float(ok["processing_fps"].mean()), 2),
                "mean_model_forward_seconds": round(float(ok["inference_seconds"].mean()), 4),
                "extraction_share_of_time": round(float(ok["extraction_seconds"].sum() / ok["total_seconds"].sum()), 4),
            },
            mean_hand_detection_rate=round(float(ok["hand_rate"].mean()), 4),
            mean_face_detection_rate=None if ok["face_rate"].isna().all() else round(float(ok["face_rate"].mean()), 4),
            clips_with_warning=int((ok["warning"] != "").sum()),
        )

    suffix = "" if not args.no_face_report else "_noface"
    out_csv = run_dir / f"pipeline_eval_{tag}{suffix}.csv"
    out_json = run_dir / f"pipeline_eval_{tag}{suffix}.json"
    if not args.limit:
        df.to_csv(out_csv, index=False)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    printable = {k: v for k, v in summary.items() if k not in ("per_class", "confusion_matrix")}
    print(json.dumps(printable, indent=2))
    if not args.limit:
        print(f"Saved: {out_csv}\n       {out_json}")


if __name__ == "__main__":
    main()

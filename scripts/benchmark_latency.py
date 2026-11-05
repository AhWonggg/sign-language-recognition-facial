"""End-to-end latency, throughput and memory of the candidate pipelines on
the same raw test videos, CPU only.

Pipelines (each measured in its own subprocess so memory figures are not
shared between them):

    hand            production hand-only Transformer, only the detectors it needs
    hand_app        same model, as app.py runs it (also runs FaceLandmarker to
                    report face detection - config.INFERENCE_REPORT_FACE_DETECTION)
    face            face-only Transformer (face detector only)
    hand_pose       hand + pose Transformer (hand and pose detectors only)
    face_hand       hand + face joint Transformer
    face_hand_pose  hand + face + pose joint Transformer
    cnn             frozen MobileNetV3-Small + Transformer head (seed 42 run)
    cnn_finetuned   fine-tuned MobileNetV3-Small + head (seed 42 run; same
                    architecture as cnn, so only the weights differ). Part of
                    the default set once its checkpoint exists.

Per clip: video decode, feature extraction (MediaPipe landmarks, or frame
preprocessing + CNN backbone), model forward, total. The first --warmup
clips are run but not counted. Note: SignPredictor creates its MediaPipe
landmarkers per call, so their start-up cost is inside "extraction" -
that is what a request to app.py pays today.

Writes outputs/custom10/latency/<pipeline>.json (+ _clips.csv) and
summary.md. Run on an otherwise idle machine; numbers depend on the CPU.

Usage:
    python scripts/benchmark_latency.py                # all pipelines, 30 test clips
    python scripts/benchmark_latency.py --pipelines hand cnn --clips 10
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src import config

ROOT = Path(__file__).resolve().parent.parent

OUT_DIR = config.CUSTOM10_REPORTS_DIR / "latency"
LANDMARK_RUNS = {
    "hand": ("hand_only_transformer", False),
    "hand_app": ("hand_only_transformer", True),
    "face": ("face_only_transformer", True),
    "hand_pose": ("hand_pose_transformer", False),
    "face_hand": ("face_hand_joint_transformer", True),
    "face_hand_pose": ("face_hand_pose_joint_transformer", True),
}
PIPELINES = (*LANDMARK_RUNS, "cnn", "cnn_finetuned")
FINETUNED_CNN_RUN = config.CUSTOM10_MODELS_OUTPUT_DIR / "cnn" / "mobilenet_v3_small_finetuned" / "seed42"


def _memory_mb() -> dict:
    import psutil

    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)  # Windows only
    return {"rss_mb": info.rss / 2**20, "peak_mb": (peak or info.rss) / 2**20}


def _decode(path: Path) -> tuple[list, list[int]]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames, ts = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        ts.append(int(cap.get(cv2.CAP_PROP_POS_MSEC)))
    cap.release()
    return frames, ts


def _state_dict_mb(module) -> float:
    import io

    import torch

    buf = io.BytesIO()
    torch.save(module.state_dict(), buf)
    return buf.tell() / 2**20


def measure(pipeline: str, video_ids: list[str], warmup: int) -> dict:
    import torch

    from src import custom10

    mem_start = _memory_mb()
    t_load = time.perf_counter()
    if pipeline in LANDMARK_RUNS:
        from src.inference import SignPredictor

        run, report_face = LANDMARK_RUNS[pipeline]
        predictor = SignPredictor(
            checkpoint_path=config.CUSTOM10_MODELS_OUTPUT_DIR / run / "checkpoint.pt", report_face_detection=report_face
        )
        model = predictor.model
        detectors = sorted(predictor.modalities | ({"face"} if predictor.run_face else set()))
    elif pipeline == "cnn_finetuned":
        from src.models import cnn_baseline, model_factory
        from src.vocabulary import ID_TO_LABEL

        ckpt = FINETUNED_CNN_RUN / "checkpoint.pt"
        if not ckpt.exists():
            raise SystemExit(f"{ckpt} missing - run scripts/evaluate_custom10_cnn_finetune.py first.")
        model = cnn_baseline.load_finetuned_classifier(ckpt, len(ID_TO_LABEL), model_factory.DEFAULT_HPARAMS)
        detectors = ["none (pixels)"]
    else:
        from src.models import cnn_baseline, model_factory
        from src.vocabulary import ID_TO_LABEL

        head = cnn_baseline.build_head(len(ID_TO_LABEL), **model_factory.DEFAULT_HPARAMS)
        ckpt = config.CUSTOM10_MODELS_OUTPUT_DIR / "cnn" / cnn_baseline.BACKBONE_NAME / "seed42" / "checkpoint.pt"
        if not ckpt.exists():
            raise SystemExit(f"{ckpt} missing - run scripts/train_custom10_cnn.py first.")
        head.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"])
        model = cnn_baseline.CNNSignClassifier(head).eval()
        detectors = ["none (pixels)"]
    load_s = time.perf_counter() - t_load
    mem_loaded = _memory_mb()

    rows = []
    for i, vid in enumerate(video_ids):
        path = custom10.video_path_for(vid)
        t0 = time.perf_counter()
        frames, ts = _decode(path)
        t1 = time.perf_counter()
        if pipeline in LANDMARK_RUNS:
            res = predictor.predict_frames(frames, top_k=5, timestamps_ms=ts)
            extract_s, forward_s = res.extraction_seconds, res.inference_seconds
        else:
            idx = cnn_baseline.sample_frame_indices(len(frames))
            e0 = time.perf_counter()
            images = cnn_baseline.preprocess_frames([frames[j] for j in idx])
            with torch.no_grad():
                emb = model.encoder(images).unsqueeze(0)
            e1 = time.perf_counter()
            with torch.no_grad():
                model.head(emb, torch.ones(emb.shape[:2], dtype=torch.bool))
            e2 = time.perf_counter()
            extract_s, forward_s = e1 - e0, e2 - e1
        t2 = time.perf_counter()
        if i >= warmup:
            rows.append(
                {"video_id": vid, "frames": len(frames), "decode_s": t1 - t0, "extract_s": extract_s, "forward_s": forward_s, "total_s": t2 - t0}
            )

    clips = pd.DataFrame(rows)
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.head.parameters()) if pipeline == "cnn" else params

    def stat(col: str) -> dict:
        v = clips[col].to_numpy()
        return {"mean": float(v.mean()), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}

    mem_end = _memory_mb()
    return {
        "pipeline": pipeline,
        "detectors_run": detectors,
        "clips_measured": len(clips),
        "warmup_clips": warmup,
        "mean_frames": float(clips["frames"].mean()),
        "params": int(params),
        "trainable_params": int(trainable),
        "state_dict_mb": _state_dict_mb(model),
        "model_load_s": load_s,
        "latency_s": {c: stat(c) for c in ("decode_s", "extract_s", "forward_s", "total_s")},
        "throughput_clips_per_s": float(len(clips) / clips["total_s"].sum()),
        "frames_per_s": float(clips["frames"].sum() / clips["total_s"].sum()),
        "memory_mb": {
            "process_start_rss": mem_start["rss_mb"],
            "after_load_rss": mem_loaded["rss_mb"],
            "end_rss": mem_end["rss_mb"],
            "peak": mem_end["peak_mb"],
        },
        "torch_threads": torch.get_num_threads(),
        "_clips": clips.to_dict("records"),
    }


def write_summary(results: list[dict]) -> None:
    lines = [
        "# Pipeline latency benchmark (generated by scripts/benchmark_latency.py)",
        "",
        f"CPU: {platform.processor() or platform.machine()} | {os.cpu_count()} logical cores | torch threads: {results[0]['torch_threads']}",
        f"Clips: first {results[0]['clips_measured']} test-split videos after {results[0]['warmup_clips']} warm-up; times in ms, mean (p95).",
        "",
        "| Pipeline | Detectors | Params (trainable) | Weights MB | Decode | Features | Model | End-to-end | Clips/s | Peak RSS MB |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lat = r["latency_s"]

        def ms(k: str) -> str:
            return f"{lat[k]['mean'] * 1000:.0f} ({lat[k]['p95'] * 1000:.0f})"

        lines.append(
            f"| {r['pipeline']} | {', '.join(r['detectors_run'])} | {r['params']:,} ({r['trainable_params']:,}) | "
            f"{r['state_dict_mb']:.1f} | {ms('decode_s')} | {ms('extract_s')} | {ms('forward_s')} | {ms('total_s')} | "
            f"{r['throughput_clips_per_s']:.2f} | {r['memory_mb']['peak']:.0f} |"
        )
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # report tables use ±, −, ≤
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default = [p for p in PIPELINES if p != "cnn_finetuned" or (FINETUNED_CNN_RUN / "checkpoint.pt").exists()]
    parser.add_argument("--pipelines", nargs="+", choices=PIPELINES, default=default)
    parser.add_argument("--clips", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--_child", choices=PIPELINES, help=argparse.SUPPRESS)
    args = parser.parse_args()

    split = pd.read_csv(config.CUSTOM10_SPLIT_PATH, dtype={"video_id": str})
    video_ids = list(split[split["split"] == "test"]["video_id"])[: args.clips + args.warmup]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args._child:
        result = measure(args._child, video_ids, args.warmup)
        pd.DataFrame(result.pop("_clips")).to_csv(OUT_DIR / f"{args._child}_clips.csv", index=False)
        (OUT_DIR / f"{args._child}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return

    ran = []
    for p in args.pipelines:
        print(f"benchmarking {p} ...", flush=True)
        cmd = [sys.executable, __file__, "--_child", p, "--clips", str(args.clips), "--warmup", str(args.warmup)]
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            print(f"  {p} FAILED - left out of the summary")
            continue
        ran.append(p)
    # The summary lists every pipeline with a saved result, not only the ones
    # run now, so benchmarking a subset does not drop the other rows.
    results = [json.loads((OUT_DIR / f"{p}.json").read_text(encoding="utf-8")) for p in PIPELINES if (OUT_DIR / f"{p}.json").exists()]
    if ran and results:
        write_summary(results)


if __name__ == "__main__":
    main()

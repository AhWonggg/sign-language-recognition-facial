"""End-to-end latency, throughput and memory of the candidate pipelines on
the same raw videos - CPU by default, or with the PyTorch models on a GPU
(--device cuda) for the CPU-vs-GPU inference comparison.

Pipelines (each measured in its own subprocess so memory figures are not
shared between them):

    hand            production hand-only Transformer, only the detectors it needs
    hand_app        same model, as app.py runs it (also runs FaceLandmarker to
                    report face detection - config.INFERENCE_REPORT_FACE_DETECTION)
    app             hand_app + the facial-expression stage (FER-2013 ResNet-18,
                    src/facial_affect.py), i.e. the full website pipeline.
                    Opt-in: not part of the default set.
    face            face-only Transformer (face detector only)
    hand_pose       hand + pose Transformer (hand and pose detectors only)
    face_hand       hand + face joint Transformer
    face_hand_pose  hand + face + pose joint Transformer
    cnn             frozen MobileNetV3-Small + Transformer head (seed 42 run)
    cnn_finetuned   fine-tuned MobileNetV3-Small + head (seed 42 run; same
                    architecture as cnn, so only the weights differ). Part of
                    the default set once its checkpoint exists.

Per clip: video decode, feature extraction (MediaPipe landmarks, or frame
preprocessing + CNN backbone), model forward, and for `app` the facial-
expression stage split into face mesh + crop and classifier forward; total
is the wall clock of all of it. The first --warmup clips are run but not
counted (they also absorb CUDA/cuDNN start-up). Note: SignPredictor creates
its MediaPipe landmarkers per call, so their start-up cost is inside
"extraction" - that is what a request to app.py pays today.

--device cuda puts the PyTorch models (sign model, CNN backbone, facial-
expression classifier) on the GPU and synchronises before every clock read.
Video decoding (OpenCV) and MediaPipe stay on the CPU unless MediaPipe's own
GPU delegate is switched on with SLR_MEDIAPIPE_DELEGATE=gpu (Linux/macOS).

Writes <out-dir>/<pipeline>.json (+ _clips.csv) and <out-dir>/summary.md
(default out-dir outputs/custom10/latency, test split). Run on an otherwise
idle machine; numbers depend on the hardware, which each JSON records.

Usage:
    python scripts/benchmark_latency.py                # default pipelines, 30 test clips, CPU
    python scripts/benchmark_latency.py --pipelines hand cnn --clips 10
    python scripts/benchmark_latency.py --pipelines app hand cnn_finetuned --split val \\
        --device cuda --out-dir outputs/custom10/latency_device/cloud_gpu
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
    "app": ("hand_only_transformer", True),
    "face": ("face_only_transformer", True),
    "hand_pose": ("hand_pose_transformer", False),
    "face_hand": ("face_hand_joint_transformer", True),
    "face_hand_pose": ("face_hand_pose_joint_transformer", True),
}
AFFECT_PIPELINES = {"app"}  # run the facial-expression stage after the sign model
PIPELINES = (*LANDMARK_RUNS, "cnn", "cnn_finetuned")
FINETUNED_CNN_RUN = config.CUSTOM10_MODELS_OUTPUT_DIR / "cnn" / "mobilenet_v3_small_finetuned" / "seed42"
STAGES = ("decode_s", "extract_s", "forward_s", "affect_face_s", "affect_model_s", "total_s")


def _memory_mb() -> dict:
    import psutil

    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)  # Windows
    if peak is None:
        try:
            import resource  # Linux: ru_maxrss in KiB

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        except (ImportError, AttributeError):
            peak = info.rss
    return {"rss_mb": info.rss / 2**20, "peak_mb": peak / 2**20}


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _hardware(device) -> dict:
    import torch

    hw = {
        "device": device.type,
        "mediapipe_delegate": config.MEDIAPIPE_DELEGATE,
        "cpu": _cpu_name(),
        "cpu_count": os.cpu_count(),
        "cpus_usable": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    try:
        import cv2
        import mediapipe

        hw["opencv"], hw["mediapipe"] = cv2.__version__, mediapipe.__version__
    except Exception:  # noqa: BLE001 - informational only
        pass
    if device.type == "cuda":
        hw["gpu"] = torch.cuda.get_device_name(device)
        hw["cuda"] = torch.version.cuda
    return hw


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


def measure(pipeline: str, video_ids: list[str], warmup: int, device_name: str = "cpu") -> dict:
    import torch

    from src import custom10

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda but no CUDA GPU is visible.")

    def sync() -> None:  # GPU work is asynchronous: wait before reading the clock
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    mem_start = _memory_mb()
    t_load = time.perf_counter()
    predictor = None
    if pipeline in LANDMARK_RUNS:
        from src.inference import SignPredictor

        run, report_face = LANDMARK_RUNS[pipeline]
        predictor = SignPredictor(
            checkpoint_path=config.CUSTOM10_MODELS_OUTPUT_DIR / run / "checkpoint.pt",
            device=device_name,  # explicit: SignPredictor would otherwise pick CUDA whenever it exists
            report_face_detection=report_face,
            facial_affect=pipeline in AFFECT_PIPELINES,
        )
        if pipeline in AFFECT_PIPELINES and predictor.affect_predictor is None:
            raise SystemExit(predictor.affect_error or "facial-expression stage did not load")
        model = predictor.model
        detectors = sorted(predictor.modalities | ({"face"} if predictor.run_face else set()))
        if predictor.affect_predictor is not None:
            detectors.append("face (expression crop)")
    elif pipeline == "cnn_finetuned":
        from src.models import cnn_baseline, model_factory
        from src.vocabulary import ID_TO_LABEL

        ckpt = FINETUNED_CNN_RUN / "checkpoint.pt"
        if not ckpt.exists():
            raise SystemExit(f"{ckpt} missing - run scripts/evaluate_custom10_cnn_finetune.py first.")
        model = cnn_baseline.load_finetuned_classifier(ckpt, len(ID_TO_LABEL), model_factory.DEFAULT_HPARAMS).to(device)
        detectors = ["none (pixels)"]
    else:
        from src.models import cnn_baseline, model_factory
        from src.vocabulary import ID_TO_LABEL

        head = cnn_baseline.build_head(len(ID_TO_LABEL), **model_factory.DEFAULT_HPARAMS)
        ckpt = config.CUSTOM10_MODELS_OUTPUT_DIR / "cnn" / cnn_baseline.BACKBONE_NAME / "seed42" / "checkpoint.pt"
        if not ckpt.exists():
            raise SystemExit(f"{ckpt} missing - run scripts/train_custom10_cnn.py first.")
        head.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"])
        model = cnn_baseline.CNNSignClassifier(head).eval().to(device)
        detectors = ["none (pixels)"]
    sync()
    load_s = time.perf_counter() - t_load
    mem_loaded = _memory_mb()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rows = []
    for i, vid in enumerate(video_ids):
        path = custom10.video_path_for(vid)
        t0 = time.perf_counter()
        frames, ts = _decode(path)
        t1 = time.perf_counter()
        affect_face_s = affect_model_s = 0.0
        if predictor is not None:
            res = predictor.predict_frames(frames, top_k=5, timestamps_ms=ts)
            extract_s, forward_s = res.extraction_seconds, res.inference_seconds  # forward ends in .cpu(): synced
            if predictor.affect_predictor is not None:
                timing = predictor.affect_predictor.last_timing
                affect_face_s, affect_model_s = timing["face_s"], timing["model_s"]
        else:
            idx = cnn_baseline.sample_frame_indices(len(frames))
            e0 = time.perf_counter()
            images = cnn_baseline.preprocess_frames([frames[j] for j in idx]).to(device)
            with torch.no_grad():
                emb = model.encoder(images).unsqueeze(0)
            sync()
            e1 = time.perf_counter()
            with torch.no_grad():
                logits = model.head(emb, torch.ones(emb.shape[:2], dtype=torch.bool, device=device))
            logits.cpu()
            e2 = time.perf_counter()
            extract_s, forward_s = e1 - e0, e2 - e1
        t2 = time.perf_counter()
        if i >= warmup:
            rows.append({
                "video_id": vid, "frames": len(frames), "decode_s": t1 - t0, "extract_s": extract_s, "forward_s": forward_s,
                "affect_face_s": affect_face_s, "affect_model_s": affect_model_s, "total_s": t2 - t0,
            })

    clips = pd.DataFrame(rows)
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.head.parameters()) if pipeline == "cnn" else params

    def stat(col: str) -> dict:
        v = clips[col].to_numpy()
        return {"mean": float(v.mean()), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}

    mem_end = _memory_mb()
    result = {
        "pipeline": pipeline,
        "detectors_run": detectors,
        "clips_measured": len(clips),
        "warmup_clips": warmup,
        "mean_frames": float(clips["frames"].mean()),
        "params": int(params),
        "trainable_params": int(trainable),
        "state_dict_mb": _state_dict_mb(model),
        "model_load_s": load_s,
        "latency_s": {c: stat(c) for c in STAGES},
        "throughput_clips_per_s": float(len(clips) / clips["total_s"].sum()),
        "frames_per_s": float(clips["frames"].sum() / clips["total_s"].sum()),
        "memory_mb": {
            "process_start_rss": mem_start["rss_mb"],
            "after_load_rss": mem_loaded["rss_mb"],
            "end_rss": mem_end["rss_mb"],
            "peak": mem_end["peak_mb"],
        },
        "torch_threads": torch.get_num_threads(),
        "hardware": _hardware(device),
        "_clips": clips.to_dict("records"),
    }
    if predictor is not None and predictor.affect_predictor is not None:
        result["affect_params"] = int(sum(p.numel() for p in predictor.affect_predictor.model.parameters()))
    if device.type == "cuda":
        result["memory_mb"]["gpu_peak_allocated"] = torch.cuda.max_memory_allocated(device) / 2**20
    return result


def write_summary(results: list[dict], out_dir: Path, split: str) -> None:
    hw = results[0].get("hardware", {})
    device = hw.get("gpu", "CPU only") if hw.get("device") == "cuda" else "CPU only"
    affect = any(r["latency_s"].get("affect_model_s", {}).get("mean", 0) > 0 for r in results)
    head = "| Pipeline | Detectors | Params (trainable) | Weights MB | Decode | Features | Model |"
    head += " Expr. face | Expr. model |" if affect else ""
    head += " End-to-end | Clips/s | Peak RSS MB |"
    lines = [
        "# Pipeline latency benchmark (generated by scripts/benchmark_latency.py)",
        "",
        f"CPU: {hw.get('cpu') or platform.processor() or platform.machine()} | {hw.get('cpus_usable', os.cpu_count())} usable cores "
        f"| torch threads: {results[0]['torch_threads']}",
        f"PyTorch models on: {device} | MediaPipe delegate: {hw.get('mediapipe_delegate', 'cpu')}",
        f"Clips: first {results[0]['clips_measured']} {split}-split videos after {results[0]['warmup_clips']} warm-up; times in ms, mean (p95).",
        "",
        head,
        "|" + "---|" * (head.count("|") - 1),
    ]
    for r in results:
        lat = r["latency_s"]

        def ms(k: str) -> str:
            s = lat.get(k, {"mean": 0.0, "p95": 0.0})
            return f"{s['mean'] * 1000:.0f} ({s['p95'] * 1000:.0f})"

        row = (
            f"| {r['pipeline']} | {', '.join(r['detectors_run'])} | {r['params']:,} ({r['trainable_params']:,}) | "
            f"{r['state_dict_mb']:.1f} | {ms('decode_s')} | {ms('extract_s')} | {ms('forward_s')} |"
        )
        if affect:
            row += f" {ms('affect_face_s')} | {ms('affect_model_s')} |"
        row += f" {ms('total_s')} | {r['throughput_clips_per_s']:.2f} | {r['memory_mb']['peak']:.0f} |"
        lines.append(row)
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # report tables use ±, −, ≤
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default = [p for p in PIPELINES if p not in AFFECT_PIPELINES and (p != "cnn_finetuned" or (FINETUNED_CNN_RUN / "checkpoint.pt").exists())]
    parser.add_argument("--pipelines", nargs="+", choices=PIPELINES, default=default)
    parser.add_argument("--clips", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--split", choices=("test", "val", "train"), default="test",
                        help="which split's clips to time (val: for runs off this machine - test clips stay local)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="where the PyTorch models run")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--_child", choices=PIPELINES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir

    split = pd.read_csv(config.CUSTOM10_SPLIT_PATH, dtype={"video_id": str})
    video_ids = list(split[split["split"] == args.split]["video_id"])[: args.clips + args.warmup]
    if len(video_ids) < args.clips + args.warmup:
        raise SystemExit(f"only {len(video_ids)} {args.split} clips, need {args.clips + args.warmup}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args._child:
        result = measure(args._child, video_ids, args.warmup, args.device)
        result["split"] = args.split
        pd.DataFrame(result.pop("_clips")).to_csv(out_dir / f"{args._child}_clips.csv", index=False)
        (out_dir / f"{args._child}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return

    ran = []
    for p in args.pipelines:
        print(f"benchmarking {p} ({args.device}, MediaPipe {config.MEDIAPIPE_DELEGATE}) ...", flush=True)
        cmd = [sys.executable, __file__, "--_child", p, "--clips", str(args.clips), "--warmup", str(args.warmup),
               "--split", args.split, "--device", args.device, "--out-dir", str(out_dir)]
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            print(f"  {p} FAILED - left out of the summary")
            continue
        ran.append(p)
    # The summary lists every pipeline with a saved result, not only the ones
    # run now, so benchmarking a subset does not drop the other rows.
    results = [json.loads((out_dir / f"{p}.json").read_text(encoding="utf-8")) for p in PIPELINES if (out_dir / f"{p}.json").exists()]
    if ran and results:
        write_summary(results, out_dir, args.split)
    if len(ran) < len(args.pipelines):
        sys.exit(1)


if __name__ == "__main__":
    main()

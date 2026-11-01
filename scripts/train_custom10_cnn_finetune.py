"""Fine-tunes the MobileNetV3-Small CNN baseline end to end (RQ2 redo; the
protocol is docs/cnn_finetune_protocol.md). Runs on the GPU host from the
upload bundle (scripts/prepare_custom10_gpu_bundle.py) or locally on CPU
(the CPU/GPU device comparison) with the same code.

Reads the train + val frames that the bundle step decoded with the CPU
inference code (cnn_baseline.read_sampled_frames + resize_frames_uint8), so
training sees exactly the pixels inference sees. The data file holds train
and val only and this script refuses one that contains anything else - the
test split never leaves the local machine and is scored once, after
selection, by scripts/evaluate_custom10_cnn_finetune.py.

Recipe - the landmark Transformer's (scripts/train_custom10.py, src/train.py
fit) wherever the two can share it:
* model: FineTunableFrameEncoder (all weights trainable, BatchNorm statistics
  frozen) + the same Transformer head and hyper-parameters
  (model_factory.DEFAULT_HPARAMS); 32 frames per clip.
* loss: inverse-frequency class-weighted cross-entropy, label smoothing 0.1.
* optimizer: Adam (L2 weight decay, as in fit); backbone at
  cnn_baseline.BACKBONE_LR_RATIO x the head learning rate.
* batch 16 clips; --micro-batch splits a batch for memory with exact
  gradient accumulation (frozen BatchNorm, weight-normalised loss sum).
* model selection: early stopping on validation loss (training criterion,
  per-batch mean weighted by batch size, as fit/evaluate compute it),
  patience 15, cap 100 epochs; the best-validation-loss weights are kept.
* augmentation: cnn_baseline.ClipAugmentor (clip-consistent crop and
  brightness/contrast, temporal cutout of 1-2 of 32 steps, no flip).
* numerics: fp32, deterministic cuDNN, TF32 off (src/train.py set_seed
  flags, repeated here so the bundle does not need scikit-learn).

Each (configuration, seed) run writes <output-root>/<config>/seed<k>/:
* history.jsonl     one line per epoch: losses, val metrics, lr, train/val
                    seconds, GPU utilisation and peak memory
* best.pt           best-validation-loss weights + config
* last.pt           full training state; a rerun resumes from it
* val_metrics.json  validation metrics of best.pt (written last = run done)
* val_predictions.csv, run.log

Usage (bundle root or repo root as the working directory):
    python scripts/train_custom10_cnn_finetune.py                      # 2x2 grid x 5 seeds
    python scripts/train_custom10_cnn_finetune.py --lrs 1e-3 --wds 1e-3 --seeds 42 \
        --max-epochs 10 --no-early-stop --output-root outputs/custom10/cnn_finetune/timing   # timing test
    python scripts/train_custom10_cnn_finetune.py --device cpu --lrs 1e-3 --wds 1e-3      # CPU-trained runs
Smoke test: --subset 8 --max-epochs 2 --output-root <tmp>
From a notebook: import train_custom10_cnn_finetune as t; t.main([...same args...])
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

# Must be set before the first cuBLAS call for deterministic GPU matmuls.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn

from src import config, tuning
from src.models import cnn_baseline, model_factory

DEFAULT_DATA = config.CUSTOM10_REPORTS_DIR / "cnn_finetune" / "data" / "frames_trainval.npy"
RUNS_DIR = config.CUSTOM10_REPORTS_DIR / "cnn_finetune"
CHECKPOINT_FORMAT = 1
EVAL_BATCH_SIZE = 16  # = training batch size, so val loss is averaged exactly as src/train.py evaluate does

logger = logging.getLogger("train_custom10_cnn_finetune")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_commit() -> str:
    bundle = ROOT / "bundle.json"
    if bundle.exists():
        return json.loads(bundle.read_text(encoding="utf-8")).get("git_commit", "unknown")
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def load_frames(path: Path, subset: int | None) -> tuple[dict, dict]:
    """frames_trainval.npy (N, T, H, W, 3) uint8 + its .json metadata ->
    ({"train": {...}, "val": {...}}, metadata)."""
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    splits = np.array(meta["splits"])
    if set(splits.tolist()) != {"train", "val"}:
        raise SystemExit(f"{path}: expected exactly the train and val splits, found {sorted(set(splits.tolist()))}")
    frames = np.load(path, mmap_mode="r")
    if frames.dtype != np.uint8 or frames.ndim != 5 or frames.shape[0] != len(splits):
        raise SystemExit(f"{path}: expected (N, T, H, W, 3) uint8 for {len(splits)} clips, got {frames.shape} {frames.dtype}")
    out = {}
    for split, n_keep in (("train", subset), ("val", None if subset is None else max(subset // 4, 2))):
        idx = np.flatnonzero(splits == split)
        if n_keep is not None:
            idx = idx[:n_keep]
        out[split] = {
            "frames": np.ascontiguousarray(frames[idx]),
            "labels": np.asarray(meta["class_ids"], dtype=np.int64)[idx],
            "video_ids": [meta["video_ids"][i] for i in idx],
        }
    return out, meta


def class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """Same formula as src/train.py compute_class_weights."""
    counts = np.maximum(np.bincount(labels, minlength=num_classes).astype(np.float64), 1.0)
    return torch.tensor(len(labels) / (num_classes * counts), dtype=torch.float32)


def classification_metrics(y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> dict:
    """Accuracy, top-5, macro precision/recall/F1 (zero_division=0) and the
    confusion matrix - the definitions src/train.py takes from scikit-learn."""
    y_pred = probs.argmax(1)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(cm.sum(0) > 0, tp / cm.sum(0), 0.0)
        recall = np.where(cm.sum(1) > 0, tp / cm.sum(1), 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    top5 = np.argsort(-probs, axis=1)[:, :5]
    return {
        "accuracy": float((y_pred == y_true).mean()),
        "top5_accuracy": float((top5 == y_true[:, None]).any(1).mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class_f1": f1.tolist(),
        "confusion_matrix": cm.tolist(),
    }


class GpuSampler:
    """Samples GPU utilisation (%) once a second with nvidia-smi in a
    background thread; take() returns and clears the samples. Silent no-op
    where nvidia-smi is unavailable."""

    def __init__(self, device: torch.device) -> None:
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread = None
        if device.type == "cuda":
            index = device.index if device.index is not None else torch.cuda.current_device()
            self._cmd = ["nvidia-smi", f"--id={index}", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.run(self._cmd, capture_output=True, text=True, timeout=5).stdout.strip()
                self.samples.append(float(out.splitlines()[0]))
            except Exception:
                return
            self._stop.wait(1.0)

    def take(self) -> float | None:
        samples, self.samples = self.samples, []
        return float(np.mean(samples)) if samples else None

    def stop(self) -> None:
        self._stop.set()


def device_info(device: torch.device) -> dict:
    info = {
        "device": str(device), "torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform(),
        "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count(),
    }
    if hasattr(os, "sched_getaffinity"):
        info["cpus_usable"] = len(os.sched_getaffinity(0))
    if device.type == "cuda":
        info |= {
            "gpu": torch.cuda.get_device_name(device), "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32, "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        }
    return info


def set_determinism(seed: int) -> None:
    """src/train.py set_seed's flags (kept local so the GPU bundle needs no
    scikit-learn); warn_only because a few CUDA backward kernels used by
    MobileNetV3 (adaptive average pooling) have no deterministic version."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


@torch.no_grad()
def predict(model: nn.Module, frames: torch.Tensor, labels: torch.Tensor, criterion: nn.Module) -> tuple[np.ndarray, float]:
    """Softmax probabilities and the val loss as src/train.py evaluate
    computes it (per-batch criterion mean x batch size / n)."""
    model.eval()
    probs, loss_sum = [], 0.0
    for start in range(0, len(frames), EVAL_BATCH_SIZE):
        x, _ = cnn_baseline.model_input(frames[start : start + EVAL_BATCH_SIZE])
        logits = model(x)
        y = labels[start : start + EVAL_BATCH_SIZE]
        loss_sum += float(criterion(logits, y)) * len(y)
        probs.append(torch.softmax(logits, dim=1).cpu())
    return torch.cat(probs).numpy(), loss_sum / len(frames)


def atomic_torch_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def run(lr: float, wd: float, seed: int, data: dict, meta: dict, args: argparse.Namespace, device: torch.device) -> dict:
    run_dir = args.output_root / tuning.config_name(lr, wd) / f"seed{seed}"
    done_path = run_dir / "val_metrics.json"
    if done_path.exists() and not args.force:
        print(f"[{run_dir.parent.name} seed {seed}] already complete - skipping ({done_path})")
        return json.loads(done_path.read_text(encoding="utf-8"))
    if args.force:
        for name in ("last.pt", "best.pt", "history.jsonl", "val_metrics.json"):
            (run_dir / name).unlink(missing_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
    logger.addHandler(handler)
    try:
        return _run(lr, wd, seed, data, meta, args, device, run_dir)
    finally:
        logger.removeHandler(handler)
        handler.close()


def _run(lr: float, wd: float, seed: int, data: dict, meta: dict, args: argparse.Namespace, device: torch.device, run_dir: Path) -> dict:
    num_classes = len(meta["label_names"])
    augmentor = cnn_baseline.ClipAugmentor()
    micro = args.micro_batch or (args.batch_size if device.type == "cuda" else 2)
    cfg = {
        "variant": cnn_baseline.FINETUNED_VARIANT, "lr": lr, "weight_decay": wd, "seed": seed,
        "backbone_lr": lr * cnn_baseline.BACKBONE_LR_RATIO, "batch_size": args.batch_size, "micro_batch": micro,
        "max_epochs": args.max_epochs, "patience": args.patience, "early_stopping": not args.no_early_stop,
        "label_smoothing": args.label_smoothing, "hparams": model_factory.DEFAULT_HPARAMS, "num_frames": int(data["train"]["frames"].shape[1]),
        "augmentation": vars(augmentor) | {"clip_consistent": True, "horizontal_flip": False},
        "subset": args.subset, "data_file": args.data.name, "data_sha256": meta.get("sha256", "not recorded"),
        "label_names": meta["label_names"], "source_commit": source_commit(), "checkpoint_format": CHECKPOINT_FORMAT,
    }

    set_determinism(seed)
    train_x = torch.from_numpy(data["train"]["frames"]).to(device)
    train_y = torch.from_numpy(data["train"]["labels"]).to(device)
    val_x = torch.from_numpy(data["val"]["frames"]).to(device)
    val_y = torch.from_numpy(data["val"]["labels"]).to(device)
    weights = class_weights(data["train"]["labels"], num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    per_sample = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing, reduction="none")

    model = cnn_baseline.FineTunedCNN(
        cnn_baseline.FineTunableFrameEncoder(args.backbone_weights), cnn_baseline.build_head(num_classes, **model_factory.DEFAULT_HPARAMS)
    ).to(device)
    optimizer = torch.optim.Adam(model.param_groups(lr), weight_decay=wd)
    shuffle_gen = torch.Generator().manual_seed(seed)
    aug_gen = torch.Generator(device=device).manual_seed(seed + 1)
    state = {"epoch": 0, "best_val_loss": None, "best_epoch": 0, "epochs_since_best": 0, "train_seconds": 0.0, "stopped_early": False}

    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if last_path.exists():
        last = torch.load(last_path, map_location="cpu", weights_only=True)
        keys = ("lr", "weight_decay", "seed", "batch_size", "max_epochs", "patience", "early_stopping", "subset", "data_sha256")
        if any(last["config"][k] != cfg[k] for k in keys):
            raise SystemExit(f"{last_path} was written with a different config - remove the run directory or pass --force.")
        model.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        shuffle_gen.set_state(last["rng"]["shuffle"])
        aug_gen.set_state(last["rng"]["aug"].to(aug_gen.get_state().device))
        torch.set_rng_state(last["rng"]["torch"])
        if device.type == "cuda" and last["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state(last["rng"]["cuda"], device)
        state = dict(last["state"])
        logger.info("Resumed %s seed %d after epoch %d", run_dir.parent.name, seed, state["epoch"])
    else:
        logger.info(
            "Start %s seed %d on %s: %d train / %d val clips, micro-batch %d, %d parameters",
            run_dir.parent.name, seed, device, len(train_y), len(val_y), micro, sum(p.numel() for p in model.parameters()),
        )

    sampler = GpuSampler(device)
    n_train = len(train_y)
    try:
        while state["epoch"] < args.max_epochs and not (cfg["early_stopping"] and state["epochs_since_best"] >= args.patience):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            sampler.take()
            t0 = time.perf_counter()
            model.train()
            order = torch.randperm(n_train, generator=shuffle_gen).to(device)
            loss_sum, correct = 0.0, 0
            for start in range(0, n_train, args.batch_size):
                idx = order[start : start + args.batch_size]
                total_weight = weights[train_y[idx]].sum()
                optimizer.zero_grad(set_to_none=True)
                batch_loss = 0.0
                for m in range(0, len(idx), micro):
                    mi = idx[m : m + micro]
                    x, tmask = cnn_baseline.model_input(train_x[mi], augmentor, aug_gen)
                    logits = model(x, tmask)
                    # sum of weighted per-sample losses / the whole batch's weight
                    # = the batch's CrossEntropyLoss(weight=...) mean, exactly
                    loss = per_sample(logits, train_y[mi]).sum() / total_weight
                    loss.backward()
                    batch_loss += float(loss.detach())
                    correct += int((logits.argmax(1) == train_y[mi]).sum())
                optimizer.step()
                loss_sum += batch_loss * len(idx)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            val_probs, val_loss = predict(model, val_x, val_y, criterion)
            val_m = classification_metrics(data["val"]["labels"], val_probs, num_classes)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t2 = time.perf_counter()

            state["epoch"] += 1
            state["train_seconds"] += t2 - t0
            improved = state["best_val_loss"] is None or val_loss < state["best_val_loss"]
            if improved:
                state.update(best_val_loss=val_loss, best_epoch=state["epoch"], epochs_since_best=0)
                atomic_torch_save(
                    {"model": model.state_dict(), "config": cfg, "epoch": state["epoch"], "val_loss": val_loss, "checkpoint_format": CHECKPOINT_FORMAT},
                    best_path,
                )
            else:
                state["epochs_since_best"] += 1
            record = {
                "epoch": state["epoch"], "lr": lr, "train_loss": loss_sum / n_train, "train_accuracy": correct / n_train,
                "val_loss": val_loss, "val_accuracy": val_m["accuracy"], "val_macro_f1": val_m["macro_f1"],
                "train_seconds": t1 - t0, "val_seconds": t2 - t1, "seconds": t2 - t0, "best": improved,
                "gpu_util_mean": sampler.take(),
                "gpu_mem_peak_gb": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None,
            }
            with open(run_dir / "history.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            state["stopped_early"] = cfg["early_stopping"] and state["epochs_since_best"] >= args.patience
            atomic_torch_save({
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "rng": {
                    "shuffle": shuffle_gen.get_state(), "aug": aug_gen.get_state().cpu(), "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                },
                "state": state, "config": cfg,
            }, last_path)
            logger.info(
                "%s seed %d epoch %d: train loss %.4f acc %.3f | val loss %.4f acc %.3f F1 %.3f%s | %.1fs (+%.1fs val)%s",
                run_dir.parent.name, seed, state["epoch"], record["train_loss"], record["train_accuracy"], val_loss,
                val_m["accuracy"], val_m["macro_f1"], " *" if improved else "", t1 - t0, t2 - t1,
                f" | GPU {record['gpu_util_mean']:.0f}% {record['gpu_mem_peak_gb']:.1f} GB" if record["gpu_util_mean"] is not None else "",
            )
    finally:
        sampler.stop()

    best = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best["model"])
    val_probs, val_loss = predict(model, val_x, val_y, criterion)
    metrics = classification_metrics(data["val"]["labels"], val_probs, num_classes)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["video_id", "y_true", "y_pred", *(f"p_{n}" for n in meta["label_names"])])
    for vid, y, probs in zip(data["val"]["video_ids"], data["val"]["labels"], val_probs):
        writer.writerow([vid, int(y), int(probs.argmax()), *(f"{v:.8f}" for v in probs)])
    atomic_write_text(run_dir / "val_predictions.csv", buf.getvalue())
    result = {
        "config_name": tuning.config_name(lr, wd), "seed": seed, "split": "val", "loss": val_loss, **metrics,
        "best_epoch": state["best_epoch"], "epochs_run": state["epoch"], "stopped_early": state["stopped_early"],
        "training_time_seconds": state["train_seconds"],
        "training_time_note": "sum of per-epoch train + validation seconds; checkpoint writes excluded",
        "params": sum(p.numel() for p in model.parameters()), "hardware": device_info(device), "config": cfg,
    }
    atomic_write_text(run_dir / "val_metrics.json", json.dumps(result, indent=2))
    logger.info(
        "Done %s seed %d: best epoch %d/%d, val loss %.4f macro-F1 %.4f acc %.4f, %.0f s",
        run_dir.parent.name, seed, state["best_epoch"], state["epoch"], val_loss, metrics["macro_f1"], metrics["accuracy"], state["train_seconds"],
    )
    return result


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--lrs", type=float, nargs="+", default=list(tuning.GRID_LRS))
    parser.add_argument("--wds", type=float, nargs="+", default=list(tuning.GRID_WEIGHT_DECAYS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(tuning.SEEDS))
    parser.add_argument("--output-root", type=Path, default=None, help="default: outputs/custom10/cnn_finetune/runs_<cpu|cuda>")
    parser.add_argument("--backbone-weights", type=Path, default=None, help="mobilenet_v3_small-*.pth; default: torch hub cache")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's choice)")
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--no-early-stop", action="store_true", help="timing test: run exactly --max-epochs")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--micro-batch", type=int, default=None, help="clips per forward pass (default: whole batch on GPU, 2 on CPU)")
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--subset", type=int, default=None, help="smoke test: first N train clips (N/4 val)")
    parser.add_argument("--force", action="store_true", help="retrain runs that already have val_metrics.json")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict]:
    args = parse_args(argv)
    if not logger.handlers:
        stream = logging.StreamHandler(sys.stdout)
        stream.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s", "%H:%M:%S"))
        logger.addHandler(stream)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.output_root is None:
        args.output_root = RUNS_DIR / f"runs_{device.type}"
    data, meta = load_frames(args.data, args.subset)
    return [run(lr, wd, seed, data, meta, args, device) for lr in args.lrs for wd in args.wds for seed in args.seeds]


if __name__ == "__main__":
    main()

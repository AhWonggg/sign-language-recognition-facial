"""F4 of the FER-2013 affect pilot: train one arch x seed per run on the
train split, early-stopping on validation macro-F1. Runs on the GPU host
from the upload bundle (scripts/prepare_fer2013.py) or locally on CPU.

The data file holds train and val only - the test split never leaves the
local machine, and this script refuses a file that contains it. Test
evaluation is a separate, local step after model selection.

Fixed recipe (same for every seed; nothing is tuned): class-weighted
cross-entropy (inverse frequency, train only), AdamW, cosine learning-rate
decay over MAX_EPOCHS, early stopping on val macro-F1, augmentation from
src/fer_affect.py. Each run writes to <output-root>/<arch>/seed<k>/:
* history.jsonl     - one line per epoch (losses, val macro-F1/accuracy, lr, seconds)
* best.pt           - weights + label set + preprocessing spec + provenance
* last.pt           - full training state; a rerun resumes from it
* val_metrics.json  - final validation metrics of best.pt (written last = run done)
* val_confusion_matrix.csv, val_predictions.csv, run.log

Usage (bundle root as working directory):
    python scripts/train_fer2013.py --arch small_cnn --seeds 42 43 44
    python scripts/train_fer2013.py --arch resnet18 --seeds 42 43 44 \
        --pretrained-weights data/resnet18-f37072fd.pth
Smoke test: add --subset 500 --max-epochs 1 --output-root runs_smoke
From a notebook: import train_fer2013; train_fer2013.main([...same args...])
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn

from src import fer_affect, fer_labels

RECIPE = {
    "small_cnn": {"lr": 1e-3},
    "resnet18": {"lr": 3e-4},
    "common": {"weight_decay": 0.01, "batch_size": 128, "max_epochs": 40, "patience": 8, "eval_batch_size": 512},
}
CHECKPOINT_FORMAT = 1

logger = logging.getLogger("train_fer2013")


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


def load_trainval(path: Path, subset: int | None, seed: int) -> dict:
    with np.load(path, allow_pickle=False) as npz:
        data = {k: npz[k] for k in ("images", "labels", "splits", "relpaths")}
        label_names = tuple(str(x) for x in npz["label_names"])
    if label_names != fer_labels.AFFECT_LABELS:
        raise SystemExit(f"{path}: label_names {label_names} != src/fer_labels.py {fer_labels.AFFECT_LABELS}")
    present = set(np.unique(data["splits"]).tolist())
    if present != {"train", "val"}:
        raise SystemExit(f"{path}: expected exactly the train and val splits, found {sorted(present)}")
    out = {}
    rng = np.random.default_rng(seed)
    for split, n_keep in (("train", subset), ("val", None if subset is None else max(subset // 4, 1))):
        idx = np.flatnonzero(data["splits"] == split)
        if n_keep is not None and n_keep < len(idx):
            idx = np.sort(rng.choice(idx, n_keep, replace=False))
        out[split] = {k: data[k][idx] for k in ("images", "labels", "relpaths")}
    return out


def atomic_torch_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


@torch.no_grad()
def predict(model: nn.Module, arch: str, images: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Softmax probabilities for (N, 48, 48) uint8 images already on the model's device."""
    model.eval()
    probs = []
    for start in range(0, len(images), batch_size):
        x = fer_affect.to_model_input(fer_affect.to_unit_float(images[start : start + batch_size]), arch)
        probs.append(torch.softmax(model(x).float(), dim=1))
    return torch.cat(probs)


def device_info(device: torch.device) -> dict:
    info = {"device": str(device), "torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform()}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
    return info


def run(arch: str, seed: int, args: argparse.Namespace, device: torch.device) -> dict:
    run_dir = args.output_root / arch / f"seed{seed}"
    done_path = run_dir / "val_metrics.json"
    if done_path.exists() and not args.force:
        print(f"[{arch} seed {seed}] already complete - skipping ({done_path})")
        return json.loads(done_path.read_text(encoding="utf-8"))
    run_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
    logger.addHandler(handler)
    try:
        return _run(arch, seed, args, device, run_dir)
    finally:
        logger.removeHandler(handler)
        handler.close()


def _run(arch: str, seed: int, args: argparse.Namespace, device: torch.device, run_dir: Path) -> dict:
    recipe = {**RECIPE["common"], **RECIPE[arch]}
    for key in ("max_epochs", "patience", "batch_size"):
        if getattr(args, key) is not None:
            recipe[key] = getattr(args, key)
    config = {
        "arch": arch, "seed": seed, "recipe": recipe, "subset": args.subset,
        "arch_spec": vars(fer_affect.ARCHS[arch]) | {"source_size": fer_affect.SOURCE_SIZE},
        "augmentation": {
            "hflip_p": fer_affect.HFLIP_P, "max_rotation_deg": fer_affect.MAX_ROTATION_DEG, "scale_range": fer_affect.SCALE_RANGE,
            "brightness_range": fer_affect.BRIGHTNESS_RANGE, "contrast_range": fer_affect.CONTRAST_RANGE,
        },
        "label_names": list(fer_labels.AFFECT_LABELS),
        "data_file": args.data.name, "data_sha256": sha256_file(args.data),
        "pretrained": None if arch != "resnet18" else (Path(args.pretrained_weights).name if args.pretrained_weights else "torchvision IMAGENET1K_V1 download"),
        "source_commit": source_commit(),
        "checkpoint_format": CHECKPOINT_FORMAT,
    }

    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    data = load_trainval(args.data, args.subset, seed)
    train_x = torch.from_numpy(data["train"]["images"]).to(device)
    train_y = torch.from_numpy(data["train"]["labels"].astype(np.int64)).to(device)
    val_x = torch.from_numpy(data["val"]["images"]).to(device)
    val_y_np = data["val"]["labels"].astype(np.int64)
    val_y = torch.from_numpy(val_y_np).to(device)
    weights = fer_affect.class_weights(data["train"]["labels"].astype(np.int64), fer_labels.NUM_CLASSES)
    config["class_weights"] = weights.tolist()
    config["n_train"], config["n_val"] = len(train_y), len(val_y)

    model = fer_affect.build_model(
        arch, fer_labels.NUM_CLASSES, pretrained_weights=args.pretrained_weights, download_imagenet=arch == "resnet18" and not args.pretrained_weights
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=recipe["max_epochs"])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    shuffle_gen = torch.Generator().manual_seed(seed)
    aug_gen = torch.Generator(device=device).manual_seed(seed + 1)
    state = {"epoch": 0, "best_macro_f1": -1.0, "best_epoch": 0, "epochs_since_best": 0, "train_seconds": 0.0, "stopped_early": False}

    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if last_path.exists():
        # CPU map_location: RNG states must be CPU tensors; model/optimizer
        # states are copied onto the parameters' device by load_state_dict.
        last = torch.load(last_path, map_location="cpu", weights_only=True)
        if any(last["config"][k] != config[k] for k in ("arch", "seed", "recipe", "subset", "data_sha256")):
            raise SystemExit(f"{last_path} was written with a different config - remove the run directory or pass a new --output-root.")
        model.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        scheduler.load_state_dict(last["scheduler"])
        shuffle_gen.set_state(last["rng"]["shuffle"])
        aug_gen.set_state(last["rng"]["aug"])
        torch.set_rng_state(last["rng"]["torch"])
        if device.type == "cuda" and last["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state(last["rng"]["cuda"], device)
        state = dict(last["state"])
        logger.info("Resumed %s seed %d after epoch %d (best val macro-F1 %.4f)", arch, seed, state["epoch"], state["best_macro_f1"])
    else:
        logger.info("Start %s seed %d on %s: %d train / %d val, %d parameters", arch, seed, device, len(train_y), len(val_y), fer_affect.count_parameters(model))

    n_train = len(train_y)
    while state["epoch"] < recipe["max_epochs"] and state["epochs_since_best"] < recipe["patience"]:
        t0 = time.perf_counter()
        model.train()
        order = torch.randperm(n_train, generator=shuffle_gen).to(device)
        loss_sum, correct = 0.0, 0
        for start in range(0, n_train, recipe["batch_size"]):
            idx = order[start : start + recipe["batch_size"]]
            x = fer_affect.to_model_input(fer_affect.augment(fer_affect.to_unit_float(train_x[idx]), aug_gen), arch)
            logits = model(x)
            loss = criterion(logits, train_y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(idx)
            correct += int((logits.argmax(1) == train_y[idx]).sum())
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        val_probs = predict(model, arch, val_x, recipe["eval_batch_size"])
        val_loss = float(criterion(torch.log(val_probs.clamp_min(1e-12)), val_y)) if len(val_y) else float("nan")
        val_metrics = fer_affect.classification_metrics(val_y_np, val_probs.argmax(1).cpu().numpy(), fer_labels.AFFECT_LABELS)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - t0
        state["epoch"] += 1
        state["train_seconds"] += seconds
        improved = val_metrics["macro_f1"] > state["best_macro_f1"]
        if improved:
            state.update(best_macro_f1=val_metrics["macro_f1"], best_epoch=state["epoch"], epochs_since_best=0)
            atomic_torch_save({
                "model": model.state_dict(), "arch": arch, "label_names": list(fer_labels.AFFECT_LABELS),
                "arch_spec": config["arch_spec"], "config": config, "epoch": state["epoch"],
                "val_macro_f1": val_metrics["macro_f1"], "checkpoint_format": CHECKPOINT_FORMAT,
            }, best_path)
        else:
            state["epochs_since_best"] += 1
        record = {
            "epoch": state["epoch"], "lr": lr, "train_loss": loss_sum / n_train, "train_accuracy": correct / n_train,
            "val_loss": val_loss, "val_macro_f1": val_metrics["macro_f1"], "val_accuracy": val_metrics["accuracy"],
            "seconds": seconds, "best": improved,
        }
        with open(run_dir / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        state["stopped_early"] = state["epochs_since_best"] >= recipe["patience"]
        atomic_torch_save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "rng": {
                "shuffle": shuffle_gen.get_state(), "aug": aug_gen.get_state(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            },
            "state": state, "config": config,
        }, last_path)
        logger.info(
            "%s seed %d epoch %d: train loss %.4f acc %.3f | val macro-F1 %.4f acc %.3f%s | %.1fs",
            arch, seed, state["epoch"], record["train_loss"], record["train_accuracy"],
            record["val_macro_f1"], record["val_accuracy"], " *" if improved else "", seconds,
        )

    best = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(best["model"])
    val_probs = predict(model, arch, val_x, recipe["eval_batch_size"]).cpu().numpy()
    val_pred = val_probs.argmax(1)
    metrics = fer_affect.classification_metrics(val_y_np, val_pred, fer_labels.AFFECT_LABELS)
    names = fer_labels.AFFECT_LABELS
    cm_lines = ["true\\pred," + ",".join(names)] + [f"{names[i]}," + ",".join(map(str, row)) for i, row in enumerate(metrics["confusion_matrix"])]
    atomic_write_text(run_dir / "val_confusion_matrix.csv", "\n".join(cm_lines) + "\n")
    pred_lines = ["relpath,label_id,pred_id," + ",".join(f"p_{n}" for n in names)]
    for relpath, y, p, probs in zip(data["val"]["relpaths"], val_y_np, val_pred, val_probs):
        pred_lines.append(f"{relpath},{y},{p}," + ",".join(f"{v:.6f}" for v in probs))
    atomic_write_text(run_dir / "val_predictions.csv", "\n".join(pred_lines) + "\n")
    result = {
        "arch": arch, "seed": seed, "split": "val", **metrics,
        "best_epoch": state["best_epoch"], "epochs_run": state["epoch"], "stopped_early": state["stopped_early"],
        "train_seconds": state["train_seconds"], "parameters": fer_affect.count_parameters(model),
        "hardware": device_info(device), "config": config,
    }
    atomic_write_text(run_dir / "val_metrics.json", json.dumps(result, indent=2))
    logger.info("Done %s seed %d: best epoch %d, val macro-F1 %.4f, accuracy %.4f, %.0f s", arch, seed, state["best_epoch"], metrics["macro_f1"], metrics["accuracy"], state["train_seconds"])
    return result


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "fer5_48_trainval.npz")
    parser.add_argument("--arch", choices=sorted(fer_affect.ARCHS), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--pretrained-weights", type=str, default=None, help="torchvision resnet18-*.pth; omit to download")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--subset", type=int, default=None, help="smoke test: N train images (N/4 val)")
    parser.add_argument("--max-epochs", type=int, default=None, help="override the recipe (smoke test only)")
    parser.add_argument("--patience", type=int, default=None, help="override the recipe (smoke test only)")
    parser.add_argument("--batch-size", type=int, default=None, help="override the recipe (smoke test only)")
    parser.add_argument("--force", action="store_true", help="retrain a run that already has val_metrics.json")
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
    if args.force:
        for seed in args.seeds:
            for name in ("last.pt", "best.pt", "history.jsonl", "val_metrics.json"):
                (args.output_root / args.arch / f"seed{seed}" / name).unlink(missing_ok=True)
    return [run(args.arch, seed, args, device) for seed in args.seeds]


if __name__ == "__main__":
    main()

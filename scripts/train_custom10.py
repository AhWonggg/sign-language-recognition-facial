"""Trains and evaluates one model on the custom 10-word dataset
(WLASL + ASL Citizen), reusing the Milestone 6 harness (src/train.py) and
models (src/models/fusion_variants.py) unchanged.

--mode picks which part of the fused tensor the model sees (see
src/models/model_factory.py): `hand` is the gesture-only baseline,
`face_hand` / `face_hand_pose` are the combined hand+face models, `face` and
`hand_pose` complete the ablation.

Writes, under outputs/models/custom10/<run-name>/:
    checkpoint.pt, history.json, test_confusion_matrix.csv
    test_predictions.csv per-clip prediction + class probabilities (paired tests)
    val_predictions.csv  same for the validation split (selection, CPU/GPU checks)
    metrics.json        train/val/test metrics + per-class precision/recall/F1,
                        plus the hardware training_time_seconds was measured on
    model_config.json   mode, hyper-parameters, label map, target_length -
                        everything src/inference.py needs to rebuild the model

--skip-test trains and evaluates train/val only (hyper-parameter grid runs and
GPU-host runs, where the test tensors are not even present); --score-only
later loads that run's checkpoint.pt and adds the test evaluation, with the
same code, once the configuration has been selected on validation data.

Usage:
    python scripts/train_custom10.py --mode hand --run-name hand_only_transformer --class-weighted --augment
    python scripts/train_custom10.py --mode face_hand --run-name face_hand_joint_transformer --class-weighted --augment
    python scripts/train_custom10.py --mode hand --run-name grid/hand/lr0.001_wd0.001/seed42 --class-weighted --augment --skip-test
    python scripts/train_custom10.py --mode hand --run-name grid/hand/lr0.001_wd0.001/seed42 --score-only
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from sklearn.metrics import classification_report
from torch import nn
from torch.utils.data import DataLoader

from src import config, train as train_lib, vocabulary
from src.dataset import MultimodalSignDataset
from src.models import model_factory
from src.preprocessing.landmark_augmentation import SequenceAugmentor

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=model_factory.MODES, required=True)
    parser.add_argument("--run-name", required=True, help="Output subdir under outputs/models/custom10/")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=model_factory.DEFAULT_HPARAMS["d_model"])
    parser.add_argument("--nhead", type=int, default=model_factory.DEFAULT_HPARAMS["nhead"])
    parser.add_argument("--num-layers", type=int, default=model_factory.DEFAULT_HPARAMS["num_layers"])
    parser.add_argument("--dropout", type=float, default=model_factory.DEFAULT_HPARAMS["dropout"])
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-weighted", action="store_true")
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default="auto", help="auto (CUDA if available), cpu or cuda")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--skip-test", action="store_true", help="Never load or evaluate the test split")
    group.add_argument("--score-only", action="store_true", help="Evaluate the run's existing checkpoint.pt on all splits; no training")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    train_lib.set_seed(args.seed)
    device = train_lib.get_device() if args.device == "auto" else torch.device(args.device)

    id_to_label = json.loads(config.CUSTOM10_ID_TO_LABEL_PATH.read_text(encoding="utf-8"))
    if id_to_label != vocabulary.ID_TO_LABEL:
        raise SystemExit(
            f"{config.CUSTOM10_ID_TO_LABEL_PATH} does not match src/vocabulary.py - "
            "re-run scripts/build_custom10_dataset.py."
        )
    num_classes = len(id_to_label)
    target_length = json.loads(config.CUSTOM10_SEQUENCE_STATS_PATH.read_text(encoding="utf-8"))["target_length"]
    logger.info("Device: %s | mode=%s | run=%s | classes=%d | target_length=%d", device, args.mode, args.run_name, num_classes, target_length)

    common = dict(
        split_csv=config.CUSTOM10_SPLIT_PATH,
        features_dir=config.CUSTOM10_RAW_FACE_HAND_POSE_DIR,
        masks_dir=config.CUSTOM10_MASKS_DIR,
        labels_dir=config.CUSTOM10_LABELS_DIR,
    )
    splits = ("train", "val") if args.skip_test else ("train", "val", "test")
    datasets = {split: MultimodalSignDataset(split, **common) for split in splits}
    logger.info(" ".join(f"{s}={len(ds)}" for s, ds in datasets.items()))
    loaders = {s: DataLoader(ds, batch_size=args.batch_size, shuffle=(s == "train")) for s, ds in datasets.items()}

    output_dir = args.output_dir or (config.CUSTOM10_MODELS_OUTPUT_DIR / args.run_name)
    checkpoint_path = output_dir / "checkpoint.pt"

    if args.score_only:
        saved_config = json.loads((output_dir / "model_config.json").read_text(encoding="utf-8"))
        if saved_config["mode"] != args.mode:
            raise SystemExit(f"{output_dir} holds a {saved_config['mode']!r} model, not {args.mode!r}")
        hparams = saved_config["hparams"]
    else:
        hparams = dict(d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers, dropout=args.dropout)
    model = model_factory.build_model(args.mode, num_classes=num_classes, max_len=target_length + 1, **hparams)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("%s params: %d", type(model).__name__, n_params)

    if args.score_only:
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True)["model_state_dict"])
        model.to(device)
        report = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
        report["scored"] = {"device": str(device), "note": "test evaluated with --score-only after selection on validation"}
    else:
        class_weights = None
        if args.class_weighted:
            class_weights = train_lib.compute_class_weights(list(datasets["train"].rows["class_id"]), num_classes)
        weight_t = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=weight_t, label_smoothing=args.label_smoothing)

        train_augment = None
        if args.augment:
            uses_face = "face" in model_factory.MODE_MODALITIES[args.mode]
            train_augment = SequenceAugmentor(
                rotation_deg_std=5.0 if uses_face else 0.0,
                landmark_slice=config.CUSTOM10_RAW_FACE_SLICE if uses_face else None,
            )

        fit_result = train_lib.fit(
            model,
            loaders["train"],
            loaders["val"],
            device,
            num_classes,
            checkpoint_path,
            num_epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            criterion=criterion,
            train_augment=train_augment,
        )
        report = {
            "model": f"custom10_{args.mode}",
            "run_name": args.run_name,
            "mode": args.mode,
            "params": n_params,
            "splits": {s: len(ds) for s, ds in datasets.items()},
            "best_epoch": fit_result["best_epoch"],
            "epochs_run": len(fit_result["history"]["train_loss"]),
            "training_time_seconds": fit_result["training_time_seconds"],
            "hardware": train_lib.hardware_info(device),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        }

    eval_criterion = nn.CrossEntropyLoss()
    metrics = {s: train_lib.evaluate(model, loaders[s], eval_criterion, device, num_classes) for s in splits}
    report |= {s: metrics[s].to_json() for s in splits}
    report["splits"] = {s: len(ds) for s, ds in datasets.items()}
    if "test" in metrics:
        labels = [id_to_label[str(i)] for i in range(num_classes)]
        per_class = classification_report(
            metrics["test"].y_true, metrics["test"].y_pred, labels=list(range(num_classes)), target_names=labels, output_dict=True, zero_division=0
        )
        report["test_per_class"] = {label: per_class[label] for label in labels}

    train_lib.save_json(report, output_dir / "metrics.json")
    train_lib.save_predictions(metrics["val"], list(datasets["val"].rows["video_id"]), id_to_label, output_dir / "val_predictions.csv")
    if "test" in metrics:
        train_lib.save_confusion_matrix(metrics["test"].confusion, id_to_label, output_dir / "test_confusion_matrix.csv")
        train_lib.save_predictions(metrics["test"], list(datasets["test"].rows["video_id"]), id_to_label, output_dir / "test_predictions.csv")
    if not args.score_only:
        model_config = {
            "profile": "custom10",
            "mode": args.mode,
            "hparams": hparams,
            "num_classes": num_classes,
            "target_length": target_length,
            "id_to_label": id_to_label,
            "feature_layout": "raw_face[0:1434] + hand[1434:1566] + pose[1566:1598]",
        }
        train_lib.save_json(model_config, output_dir / "model_config.json")
        train_lib.save_json(fit_result["history"], output_dir / "history.json")

    print(f"\n=== custom10 [{args.mode} / {args.run_name}] ===")
    print(f"Best epoch {report['best_epoch']} of {report['epochs_run']} run, {report['training_time_seconds']:.0f}s")
    print("Accuracy  " + "  ".join(f"{s}={metrics[s].accuracy:.4f}" for s in splits))
    if "test" in metrics:
        t = metrics["test"]
        print(f"Test macro: F1={t.macro_f1:.4f} precision={t.macro_precision:.4f} recall={t.macro_recall:.4f}")
    print(f"Outputs: {output_dir}")


if __name__ == "__main__":
    main()

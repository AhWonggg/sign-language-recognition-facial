"""Milestone 6 experiments A/B/C: pure single-modality Transformer ablations
(hand-only, hand+pose-only, face-only), using
src.models.fusion_variants.SingleBranchTransformerSLRModel - the same
Transformer building block as the winning fusion model
(JointTransformerFusionSLRModel), so accuracy differences against the
pre-existing single-modality BiLSTM baselines
(scripts/train_wlasl300_hand_only.py Exp1, scripts/train_wlasl300_baseline.py
Exp2) isolate the architecture change alone, before any fusion mechanism is
introduced.

All three modes read from the same dataset/processed/wlasl300/raw_face_hand_pose
tensor (raw_face[0:1434] + hand[1434:1566] + pose[1566:1598]) that
scripts/train_wlasl300_hybrid.py already uses, so results are directly
comparable across experiments A-H without a separate feature pipeline.

Usage:
    python scripts/train_wlasl300_single_modality.py --mode hand --run-name exp_a_hand_only_transformer \\
        --class-weighted --augment --dropout 0.4 --weight-decay 1e-3 --label-smoothing 0.1
    python scripts/train_wlasl300_single_modality.py --mode hand_pose --run-name exp_b_hand_pose_transformer ...
    python scripts/train_wlasl300_single_modality.py --mode face --run-name exp_c_face_only_transformer ...
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch import nn
from torch.utils.data import DataLoader

from src import config, train as train_lib
from src.dataset import MultimodalSignDataset
from src.models.fusion_variants import RAW_FACE_DIM, SingleBranchTransformerSLRModel
from src.preprocessing.landmark_augmentation import SequenceAugmentor

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Sub-slices of the 1598-dim raw_face_hand_pose tensor (raw_face[0:1434] + hand[1434:1566] + pose[1566:1598]).
_HAND_SLICE = slice(RAW_FACE_DIM, RAW_FACE_DIM + 132)

MODES = {
    "hand": dict(input_slice=_HAND_SLICE, input_dim=132, normalize_face=False),
    "hand_pose": dict(input_slice=config.WLASL300_RAW_HAND_POSE_SLICE, input_dim=164, normalize_face=False),
    "face": dict(input_slice=config.WLASL300_RAW_FACE_SLICE, input_dim=RAW_FACE_DIM, normalize_face=True),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=list(MODES), required=True)
    parser.add_argument("--run-name", required=True, help="Output subdir under WLASL300_HYBRID_OUTPUT_DIR")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--class-weighted", action="store_true")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--augment", action="store_true", help="Only affects --mode face (needs raw landmark geometry)")
    parser.add_argument("--jitter-std", type=float, default=0.01)
    parser.add_argument("--scale-std", type=float, default=0.05)
    parser.add_argument("--time-mask-prob", type=float, default=0.3)
    parser.add_argument("--rotation-deg-std", type=float, default=5.0)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_lib.set_seed(args.seed)
    device = train_lib.get_device()
    mode_cfg = MODES[args.mode]
    logger.info("Device: %s | mode=%s | run_name=%s", device, args.mode, args.run_name)

    id_to_label = json.loads(config.WLASL300_ID_TO_LABEL_PATH.read_text(encoding="utf-8"))
    num_classes = len(id_to_label)
    logger.info("num_classes=%d", num_classes)

    common = dict(
        split_csv=config.WLASL300_SPLIT_PATH,
        features_dir=config.WLASL300_RAW_FACE_HAND_POSE_DIR,
        masks_dir=config.WLASL300_MULTIMODAL_MASKS_DIR,
        labels_dir=config.WLASL300_MULTIMODAL_LABELS_DIR,
    )
    train_ds = MultimodalSignDataset("train", **common)
    val_ds = MultimodalSignDataset("val", **common)
    test_ds = MultimodalSignDataset("test", **common)
    logger.info("train=%d val=%d test=%d", len(train_ds), len(val_ds), len(test_ds))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = SingleBranchTransformerSLRModel(
        input_dim=mode_cfg["input_dim"],
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dropout=args.dropout,
        num_classes=num_classes,
        input_slice=mode_cfg["input_slice"],
        normalize_face=mode_cfg["normalize_face"],
        max_len=json.loads(config.WLASL300_SEQUENCE_STATS_PATH.read_text(encoding="utf-8"))["target_length"] + 1,
    )
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("SingleBranchTransformerSLRModel[%s] params: %d", args.mode, n_params)

    class_weights = None
    if args.class_weighted:
        train_labels = [int(json.loads((config.WLASL300_MULTIMODAL_LABELS_DIR / f"{vid}.json").read_text())["class_id"]) for vid in train_ds.rows["video_id"]]
        class_weights = train_lib.compute_class_weights(train_labels, num_classes)
        logger.info("Using inverse-frequency class weights (min=%.3f max=%.3f)", class_weights.min().item(), class_weights.max().item())

    fit_criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    train_augment = None
    if args.augment and mode_cfg["normalize_face"]:
        train_augment = SequenceAugmentor(
            jitter_std=args.jitter_std,
            scale_std=args.scale_std,
            time_mask_prob=args.time_mask_prob,
            rotation_deg_std=args.rotation_deg_std,
            landmark_slice=config.WLASL300_RAW_FACE_SLICE,
            num_landmark_points=478,
        )
        logger.info("Training-time augmentation enabled: %s", train_augment)
    elif args.augment:
        train_augment = SequenceAugmentor(
            jitter_std=args.jitter_std,
            scale_std=args.scale_std,
            time_mask_prob=args.time_mask_prob,
            rotation_deg_std=0.0,  # no landmark geometry to rotate for engineered hand/pose features
        )
        logger.info("Training-time augmentation enabled (jitter/scale/time-mask only): %s", train_augment)

    output_dir = args.output_dir or (config.WLASL300_HYBRID_OUTPUT_DIR / args.run_name)
    checkpoint_path = output_dir / "checkpoint.pt"

    fit_result = train_lib.fit(
        model,
        train_loader,
        val_loader,
        device,
        num_classes,
        checkpoint_path,
        num_epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        criterion=fit_criterion,
        train_augment=train_augment,
    )

    eval_criterion = nn.CrossEntropyLoss()
    train_metrics = train_lib.evaluate(model, train_loader, eval_criterion, device, num_classes)
    val_metrics = train_lib.evaluate(model, val_loader, eval_criterion, device, num_classes)
    test_metrics = train_lib.evaluate(model, test_loader, eval_criterion, device, num_classes)

    gap = train_metrics.accuracy - val_metrics.accuracy
    if gap > 0.20:
        overfit_note = f"Likely overfitting: train-val accuracy gap = {gap:.4f} (> 0.20)."
    elif gap > 0.10:
        overfit_note = f"Mild overfitting signs: train-val accuracy gap = {gap:.4f} (0.10-0.20)."
    else:
        overfit_note = f"No strong overfitting signs: train-val accuracy gap = {gap:.4f} (<= 0.10)."

    report = {
        "model": f"wlasl300_single_modality_{args.mode}",
        "run_name": args.run_name,
        "params": n_params,
        "best_epoch": fit_result["best_epoch"],
        "epochs_run": len(fit_result["history"]["train_loss"]),
        "training_time_seconds": fit_result["training_time_seconds"],
        "train": train_metrics.to_json(),
        "val": val_metrics.to_json(),
        "test": test_metrics.to_json(),
        "overfitting_note": overfit_note,
        "args": vars(args) | {"output_dir": str(output_dir)},
    }
    train_lib.save_json(report, output_dir / "metrics.json")
    train_lib.save_json(fit_result["history"], output_dir / "history.json")
    train_lib.save_confusion_matrix(test_metrics.confusion, id_to_label, output_dir / "test_confusion_matrix.csv")

    print(f"\n=== WLASL300 Single-modality [{args.mode} / {args.run_name}] results ===")
    print(f"Best epoch: {fit_result['best_epoch']} / {report['epochs_run']} epochs run")
    print(f"Train accuracy:      {train_metrics.accuracy:.4f}")
    print(f"Validation accuracy: {val_metrics.accuracy:.4f}")
    print(f"Test accuracy:       {test_metrics.accuracy:.4f}")
    print(f"Test top-5 accuracy: {test_metrics.top5_accuracy:.4f}")
    print(f"Test macro F1:       {test_metrics.macro_f1:.4f}")
    print(overfit_note)
    print(f"\nCheckpoint: {checkpoint_path}")
    print(f"Metrics:    {output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()

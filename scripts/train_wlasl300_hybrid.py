"""Experiment 6 (Phase 6/7): the "best architecture selected from research"
(archived architecture-selection note, Option C; docs/PROJECT_DOCUMENTATION.md §12.1) - Transformer branches for face
and hand+pose, fused via either cross-modal attention or a joint Transformer
(src/models/fusion_variants.py) - plus the regularization/augmentation/
class-weighting toolkit from Phase 7, since the four prior WLASL300 baselines
(outputs/models/wlasl300_{baseline_hand_pose,multimodal_face_hand_pose,
raw_face_hand_pose,deep_facial_gated}/) all overfit or underfit badly at
~3.5 train samples/class.

Not a bare architecture swap: --class-weighted, --focal-loss,
--label-smoothing, and --augment are all wired in from the first run, since
the diagnosis for the prior failures (Phase 7 causes list) is capacity
outrunning data, not "wrong architecture" alone - a plain unregularized
Transformer would very likely overfit at least as fast as the BiLSTMs did.

Usage:
    python scripts/train_wlasl300_hybrid.py --architecture cross_modal --run-name cross_modal_v1
    python scripts/train_wlasl300_hybrid.py --architecture joint_transformer --run-name joint_transformer_v1 \\
        --class-weighted --augment --dropout 0.4 --weight-decay 1e-3 --label-smoothing 0.1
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
from src.models.fusion_variants import (
    ConcatTransformerFusionSLRModel,
    CrossModalAttentionSLRModel,
    JointTransformerFusionSLRModel,
)
from src.preprocessing.landmark_augmentation import SequenceAugmentor

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

ARCHITECTURES = {
    "cross_modal": CrossModalAttentionSLRModel,
    "joint_transformer": JointTransformerFusionSLRModel,
    # Experiments D/E: independent Transformer branches, simply concatenated
    # (no cross-attention, no joint tokenization) - isolates the fusion
    # *mechanism* from the branch architecture (see fusion_variants.py docstring).
    "concat_transformer": ConcatTransformerFusionSLRModel,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=list(ARCHITECTURES), required=True)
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
    parser.add_argument("--class-weighted", action="store_true", help="Inverse-frequency class weights in the loss")
    parser.add_argument("--focal-loss", action="store_true", help="Use focal loss (gamma below) instead of CE")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--augment", action="store_true", help="Apply SequenceAugmentor to training batches")
    parser.add_argument("--jitter-std", type=float, default=0.01)
    parser.add_argument("--scale-std", type=float, default=0.05)
    parser.add_argument("--time-mask-prob", type=float, default=0.3)
    parser.add_argument("--rotation-deg-std", type=float, default=5.0)
    parser.add_argument(
        "--drop-pose",
        action="store_true",
        help="Fuse face+hand only (132-dim hand slice, no pose) - iteration motivated by "
        "Experiment 1 (hand-only, 15.7% test acc) outperforming Experiment 2 (hand+pose, 7.67%), "
        "suggesting pose adds noise rather than signal at this data scale.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_lib.set_seed(args.seed)
    device = train_lib.get_device()
    logger.info("Device: %s | architecture=%s | run_name=%s", device, args.architecture, args.run_name)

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

    raw_face_dim = 478 * 3
    if args.drop_pose:
        hand_pose_dim = 132
        hand_pose_slice = slice(raw_face_dim, raw_face_dim + 132)  # hand only, excludes the trailing 32 pose dims
    else:
        hand_pose_dim = 164
        hand_pose_slice = config.WLASL300_RAW_HAND_POSE_SLICE

    model_cls = ARCHITECTURES[args.architecture]
    model = model_cls(
        hand_pose_dim=hand_pose_dim,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dropout=args.dropout,
        num_classes=num_classes,
        face_slice=config.WLASL300_RAW_FACE_SLICE,
        hand_pose_slice=hand_pose_slice,
        max_len=json.loads(config.WLASL300_SEQUENCE_STATS_PATH.read_text(encoding="utf-8"))["target_length"] + 1,
    )
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("%s params: %d", model_cls.__name__, n_params)

    class_weights = None
    if args.class_weighted:
        train_labels = [int(json.loads((config.WLASL300_MULTIMODAL_LABELS_DIR / f"{vid}.json").read_text())["class_id"]) for vid in train_ds.rows["video_id"]]
        class_weights = train_lib.compute_class_weights(train_labels, num_classes)
        logger.info("Using inverse-frequency class weights (min=%.3f max=%.3f)", class_weights.min().item(), class_weights.max().item())

    if args.focal_loss:
        fit_criterion = train_lib.FocalLoss(gamma=args.focal_gamma, weight=class_weights, label_smoothing=args.label_smoothing)
    else:
        fit_criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    train_augment = None
    if args.augment:
        train_augment = SequenceAugmentor(
            jitter_std=args.jitter_std,
            scale_std=args.scale_std,
            time_mask_prob=args.time_mask_prob,
            rotation_deg_std=args.rotation_deg_std,
            landmark_slice=config.WLASL300_RAW_FACE_SLICE,
            num_landmark_points=478,
        )
        logger.info("Training-time augmentation enabled: %s", train_augment)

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
        "model": f"wlasl300_hybrid_{args.architecture}",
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

    print(f"\n=== WLASL300 Hybrid [{args.architecture} / {args.run_name}] results ===")
    print(f"Best epoch: {fit_result['best_epoch']} / {report['epochs_run']} epochs run")
    print(f"Train accuracy:      {train_metrics.accuracy:.4f}")
    print(f"Validation accuracy: {val_metrics.accuracy:.4f}")
    print(f"Test accuracy:       {test_metrics.accuracy:.4f}")
    print(f"Test top-5 accuracy: {test_metrics.top5_accuracy:.4f}")
    print(f"Test macro F1:       {test_metrics.macro_f1:.4f}")
    print(f"Test macro precision:{test_metrics.macro_precision:.4f}")
    print(f"Test macro recall:   {test_metrics.macro_recall:.4f}")
    print(overfit_note)
    print(f"\nCheckpoint: {checkpoint_path}")
    print(f"Metrics:    {output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()

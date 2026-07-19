"""WLASL300 raw-facial ablation: face + hand+pose multimodal fusion BiLSTM,
identical architecture and training harness to scripts/train_wlasl300_multimodal.py
(MultimodalFaceHandPoseModel), but with the engineered 20-dim face features
swapped for the raw 1434-dim MediaPipe face mesh landmarks - hand+pose stay
engineered and unchanged. Isolates whether gloss information lives in the raw
landmark stream but is lost by the 20-dim engineering step (src/face_features.py),
using the same face-branch capacity (face_hidden_dim) as the engineered run so
the comparison differs only in input representation, not model capacity.

Loads dataset/processed/wlasl300/raw_face_hand_pose/<video_id>.npy (1598-dim,
src/preprocessing/build_wlasl300_raw_face_hand_pose.py) with the reused
WLASL300 multimodal masks/labels - does not touch WLASL100's or the
engineered WLASL300 run's files.

Usage:
    python scripts/train_wlasl300_raw_face_hand_pose.py
    python scripts/train_wlasl300_raw_face_hand_pose.py --epochs 100 --batch-size 16 --seed 42
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from torch import nn
from torch.utils.data import DataLoader

from src import config, train as train_lib
from src.dataset import MultimodalSignDataset
from src.models.multimodal_face_hand_pose import MultimodalFaceHandPoseModel

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--face-hidden-dim", type=int, default=32)
    parser.add_argument("--hand-pose-hidden-dim", type=int, default=128)
    parser.add_argument("--fusion-dim", type=int, default=128)
    parser.add_argument("--lstm-hidden-dim", type=int, default=128)
    parser.add_argument("--lstm-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=config.WLASL300_RAW_FACE_HAND_POSE_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_lib.set_seed(args.seed)
    device = train_lib.get_device()
    logger.info("Device: %s", device)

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

    model = MultimodalFaceHandPoseModel(
        face_dim=478 * 3,
        hand_pose_dim=164,
        face_hidden_dim=args.face_hidden_dim,
        hand_pose_hidden_dim=args.hand_pose_hidden_dim,
        fusion_dim=args.fusion_dim,
        lstm_hidden_dim=args.lstm_hidden_dim,
        lstm_layers=args.lstm_layers,
        num_classes=num_classes,
        dropout=args.dropout,
        face_slice=config.WLASL300_RAW_FACE_SLICE,
        hand_pose_slice=config.WLASL300_RAW_HAND_POSE_SLICE,
    )
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("MultimodalFaceHandPoseModel (raw face) params: %d", n_params)

    output_dir = args.output_dir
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
    )

    criterion = nn.CrossEntropyLoss()
    train_metrics = train_lib.evaluate(model, train_loader, criterion, device, num_classes)
    val_metrics = train_lib.evaluate(model, val_loader, criterion, device, num_classes)
    test_metrics = train_lib.evaluate(model, test_loader, criterion, device, num_classes)

    gap = train_metrics.accuracy - val_metrics.accuracy
    if gap > 0.20:
        overfit_note = f"Likely overfitting: train-val accuracy gap = {gap:.4f} (> 0.20)."
    elif gap > 0.10:
        overfit_note = f"Mild overfitting signs: train-val accuracy gap = {gap:.4f} (0.10-0.20)."
    else:
        overfit_note = f"No strong overfitting signs: train-val accuracy gap = {gap:.4f} (<= 0.10)."

    report = {
        "model": "wlasl300_raw_face_hand_pose",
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

    print("\n=== WLASL300 Raw Face + Hand + Pose ablation results ===")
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

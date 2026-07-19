"""Trains the raw-facial-landmark ablation model: BiLSTM over raw MediaPipe
face mesh landmarks (1434-dim: 478 landmarks x XYZ), no feature engineering.

Loads the same train/val/test split from dataset/metadata/multimodal_split.csv
via src.dataset.MultimodalSignDataset as scripts/train_baseline.py,
scripts/train_multimodal.py, and scripts/train_face_only.py - does not touch
the dataset or split definition. Reads (target_length, 1434) tensors from
dataset/processed/raw_face/ (built by
src.preprocessing.build_raw_face_dataset) and reuses the existing multimodal
masks/labels, since raw landmarks and engineered face features share the same
per-frame count and split assignment.

Same dataset split, seed, and training settings as the engineered face-only
run, so results are directly comparable:
- engineered face (20-dim, scripts/train_face_only.py): tests whether the
  hand-engineered expression features carry gloss information
- raw face (1434-dim, this script): tests whether that information exists in
  the raw landmark stream but was lost during feature engineering

Usage:
    python scripts/train_raw_face.py
    python scripts/train_raw_face.py --epochs 100 --batch-size 16 --seed 42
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
from src.models.raw_face_multimodal import RawFaceModel

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lstm-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=config.RAW_FACE_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_lib.set_seed(args.seed)
    device = train_lib.get_device()
    logger.info("Device: %s", device)

    id_to_label = json.loads(config.MULTIMODAL_ID_TO_LABEL_PATH.read_text(encoding="utf-8"))
    num_classes = len(id_to_label)
    logger.info("num_classes=%d", num_classes)

    train_ds = MultimodalSignDataset("train", features_dir=config.RAW_FACE_FEATURES_DIR)
    val_ds = MultimodalSignDataset("val", features_dir=config.RAW_FACE_FEATURES_DIR)
    test_ds = MultimodalSignDataset("test", features_dir=config.RAW_FACE_FEATURES_DIR)
    logger.info("train=%d val=%d test=%d", len(train_ds), len(val_ds), len(test_ds))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = RawFaceModel(
        hidden_dim=args.hidden_dim,
        lstm_layers=args.lstm_layers,
        num_classes=num_classes,
        dropout=args.dropout,
    )
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("RawFaceModel params: %d", n_params)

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
        "model": "raw_face_multimodal",
        "params": n_params,
        "best_epoch": fit_result["best_epoch"],
        "epochs_run": len(fit_result["history"]["train_loss"]),
        "train": train_metrics.to_json(),
        "val": val_metrics.to_json(),
        "test": test_metrics.to_json(),
        "overfitting_note": overfit_note,
        "args": vars(args) | {"output_dir": str(output_dir)},
    }
    train_lib.save_json(report, output_dir / "metrics.json")
    train_lib.save_json(fit_result["history"], output_dir / "history.json")
    train_lib.save_confusion_matrix(test_metrics.confusion, id_to_label, output_dir / "test_confusion_matrix.csv")

    print("\n=== Raw face landmark ablation results ===")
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

"""CNN baseline for the CNN-vs-Transformer comparison (see
src/models/cnn_baseline.py for the design and its documented differences).

Stage 1 (--extract, once): decode every included clip, sample NUM_FRAMES
frames, run the frozen ImageNet MobileNetV3-Small, and cache one
(NUM_FRAMES, 576) embedding per clip under
outputs/custom10/cnn_embeddings/<backbone>_T<frames>/ (git-ignored, derived
from non-redistributable video). Per-clip decode/preprocess/forward times go
to timing.csv next to them.

Stage 2 (default): train the temporal Transformer head on the cached
embeddings with the same split, recipe and evaluation as
scripts/train_custom10.py (class-weighted CE, label smoothing 0.1, Adam,
early stopping on val loss, same d_model/heads/layers/dropout), once per
--seeds entry, into outputs/models/custom10/cnn/<backbone>/seed<k>/.

Usage:
    python scripts/train_custom10_cnn.py --extract
    python scripts/train_custom10_cnn.py --seeds 42 43 44 45 46
    python scripts/analyze_custom10_seeds.py

Sensitivity check (not part of the primary comparison - kept out of the
folders scripts/analyze_custom10_seeds.py reads):
    python scripts/train_custom10_cnn.py --patience 30         --output-root outputs/models/custom10/sensitivity/cnn_mobilenet_v3_small_patience30
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src import config, custom10, train as train_lib, vocabulary
from src.models import cnn_baseline, model_factory

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

EMBEDDINGS_DIR = config.CUSTOM10_REPORTS_DIR / "cnn_embeddings" / f"{cnn_baseline.BACKBONE_NAME}_T{cnn_baseline.NUM_FRAMES}"
OUTPUT_ROOT = config.CUSTOM10_MODELS_OUTPUT_DIR / "cnn" / cnn_baseline.BACKBONE_NAME


class EmbeddingDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, embeddings_dir: Path) -> None:
        self.rows = rows.reset_index(drop=True)
        self.embeddings_dir = embeddings_dir
        missing = [v for v in self.rows["video_id"] if not (embeddings_dir / f"{v}.npy").exists()]
        if missing:
            raise SystemExit(f"{len(missing)} clips have no cached embedding (e.g. {missing[0]}) - run with --extract.")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows.iloc[idx]
        emb = np.load(self.embeddings_dir / f"{row['video_id']}.npy")
        return {
            "features": torch.from_numpy(emb).float(),
            "mask": torch.ones(emb.shape[0], dtype=torch.bool),
            "label": torch.tensor(int(row["class_id"])),
            "video_id": row["video_id"],
        }


def load_split() -> pd.DataFrame:
    split = pd.read_csv(config.CUSTOM10_SPLIT_PATH, dtype={"video_id": str, "signer_id": str})
    return split[split["split"].isin(["train", "val", "test"])].reset_index(drop=True)


def extract(split: pd.DataFrame) -> None:
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    encoder = cnn_baseline.FrozenFrameEncoder()
    timings = []
    for video_id in tqdm(split["video_id"], desc="CNN embeddings"):
        out = EMBEDDINGS_DIR / f"{video_id}.npy"
        t0 = time.perf_counter()
        frames, n_decoded = cnn_baseline.read_sampled_frames(custom10.video_path_for(video_id))
        t1 = time.perf_counter()
        images = cnn_baseline.preprocess_frames(frames)
        t2 = time.perf_counter()
        emb = encoder(images).numpy().astype(np.float32)
        t3 = time.perf_counter()
        np.save(out, emb)
        timings.append(
            {"video_id": video_id, "decoded_frames": n_decoded, "decode_s": t1 - t0, "preprocess_s": t2 - t1, "cnn_forward_s": t3 - t2}
        )
    pd.DataFrame(timings).to_csv(EMBEDDINGS_DIR / "timing.csv", index=False)
    t = pd.DataFrame(timings)
    logger.info(
        "Cached %d embeddings in %s | mean decode %.3fs, preprocess %.3fs, CNN forward %.3fs per clip",
        len(t), EMBEDDINGS_DIR, t["decode_s"].mean(), t["preprocess_s"].mean(), t["cnn_forward_s"].mean(),
    )


def train_one(split: pd.DataFrame, seed: int, args: argparse.Namespace) -> None:
    out_dir = (args.output_root.resolve() if args.output_root else OUTPUT_ROOT) / f"seed{seed}"
    if (out_dir / "metrics.json").exists() and not args.overwrite:
        print(f"skip seed {seed} (done)")
        return
    train_lib.set_seed(seed)
    device = train_lib.get_device()
    id_to_label = vocabulary.ID_TO_LABEL
    num_classes = len(id_to_label)

    datasets = {s: EmbeddingDataset(split[split["split"] == s], EMBEDDINGS_DIR) for s in ("train", "val", "test")}
    loaders = {s: DataLoader(ds, batch_size=args.batch_size, shuffle=(s == "train")) for s, ds in datasets.items()}

    hparams = dict(model_factory.DEFAULT_HPARAMS)
    head = cnn_baseline.build_head(num_classes, **hparams)
    head_params = sum(p.numel() for p in head.parameters())
    backbone_params = sum(p.numel() for p in cnn_baseline.FrozenFrameEncoder().parameters())

    weights = train_lib.compute_class_weights(list(datasets["train"].rows["class_id"]), num_classes)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    fit = train_lib.fit(
        head, loaders["train"], loaders["val"], device, num_classes, out_dir / "checkpoint.pt",
        num_epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay, patience=args.patience, criterion=criterion,
    )
    eval_crit = nn.CrossEntropyLoss()
    m = {s: train_lib.evaluate(head, loaders[s], eval_crit, device, num_classes) for s in ("train", "val", "test")}

    labels = [id_to_label[str(i)] for i in range(num_classes)]
    per_class = classification_report(
        m["test"].y_true, m["test"].y_pred, labels=list(range(num_classes)), target_names=labels, output_dict=True, zero_division=0
    )
    report = {
        "model": f"custom10_cnn_{cnn_baseline.BACKBONE_NAME}",
        "run_name": str(out_dir.relative_to(config.CUSTOM10_MODELS_OUTPUT_DIR)).replace("\\", "/"),
        "mode": "cnn_pixels",
        "params": head_params + backbone_params,
        "trainable_params": head_params,
        "frozen_backbone_params": backbone_params,
        "num_frames": cnn_baseline.NUM_FRAMES,
        "splits": {s: len(ds) for s, ds in datasets.items()},
        "best_epoch": fit["best_epoch"],
        "epochs_run": len(fit["history"]["train_loss"]),
        "training_time_seconds": fit["training_time_seconds"],
        "training_time_note": "head only, on cached embeddings; one-off embedding extraction time is in cnn_embeddings/timing.csv",
        **{s: m[s].to_json() for s in ("train", "val", "test")},
        "test_per_class": {label: per_class[label] for label in labels},
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()} | {"seed": seed},
    }
    model_config = {
        "profile": "custom10",
        "mode": "cnn_pixels",
        "backbone": cnn_baseline.BACKBONE_NAME,
        "num_frames": cnn_baseline.NUM_FRAMES,
        "hparams": hparams,
        "num_classes": num_classes,
        "id_to_label": id_to_label,
    }
    train_lib.save_json(report, out_dir / "metrics.json")
    train_lib.save_json(model_config, out_dir / "model_config.json")
    train_lib.save_json(fit["history"], out_dir / "history.json")
    train_lib.save_confusion_matrix(m["test"].confusion, id_to_label, out_dir / "test_confusion_matrix.csv")
    train_lib.save_predictions(m["test"], list(datasets["test"].rows["video_id"]), id_to_label, out_dir / "test_predictions.csv")
    print(f"seed {seed}: test acc={m['test'].accuracy:.4f} macro-F1={m['test'].macro_f1:.4f} ({fit['training_time_seconds']:.0f}s)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--extract", action="store_true", help="Compute and cache frame embeddings, then exit")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument(
        "--output-root", type=Path, default=None,
        help="Write runs here instead of the primary cnn/<backbone>/ folder (used for sensitivity checks, "
        "which must stay out of the primary analysis)",
    )
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    split = load_split()
    if args.extract:
        extract(split)
        return
    for seed in args.seeds:
        train_one(split, seed, args)


if __name__ == "__main__":
    main()

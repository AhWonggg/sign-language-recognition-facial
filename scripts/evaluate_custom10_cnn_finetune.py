"""Scores fine-tuned CNN runs locally on CPU, through the inference path
(cnn_baseline.read_sampled_frames + preprocess_frames on the raw videos),
and writes them in the format scripts/analyze_custom10_seeds.py reads.

Only the configuration recorded in outputs/custom10/cnn_finetune/selection.json
is scored, so the test split is evaluated once, after selection on
validation data. Each clip is decoded once and passed through every seed's
model.

    --source cuda (default)  GPU-trained runs (runs_cuda/) -> outputs/models/custom10/cnn/mobilenet_v3_small_finetuned/seed<k>/
                             (the primary RQ2 result, picked up by the seed analysis)
    --source cpu             CPU-trained runs (runs_cpu/)  -> outputs/models/custom10/device_runs/cpu/cnn_finetuned/<config>/seed<k>/
                             (device comparison only; kept out of the primary analysis)

Per seed: metrics.json (train/val/test + per-class test metrics + training
time and hardware of the run), test_predictions.csv, val_predictions.csv,
test_confusion_matrix.csv, model_config.json, checkpoint.pt (copy of best.pt)
and parity.json - CPU vs training-device validation predictions of the same
weights (how many argmax predictions differ, largest probability gap).

Usage:
    python scripts/evaluate_custom10_cnn_finetune.py
    python scripts/evaluate_custom10_cnn_finetune.py --source cpu
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report
from tqdm import tqdm

from src import config, custom10, train as train_lib, tuning, vocabulary
from src.models import cnn_baseline

FINETUNE_DIR = config.CUSTOM10_REPORTS_DIR / "cnn_finetune"
SELECTION_PATH = FINETUNE_DIR / "selection.json"
OUT_ROOTS = {
    "cuda": config.CUSTOM10_MODELS_OUTPUT_DIR / "cnn" / cnn_baseline.FINETUNED_VARIANT,
    "cpu": config.CUSTOM10_MODELS_OUTPUT_DIR / "device_runs" / "cpu" / "cnn_finetuned",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=list(OUT_ROOTS), default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(tuning.SEEDS))
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="re-score seeds that already have test results")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    if not SELECTION_PATH.exists() or "cnn_finetuned" not in json.loads(SELECTION_PATH.read_text(encoding="utf-8")):
        raise SystemExit(f"No CNN selection in {SELECTION_PATH} - run scripts/select_custom10_configs.py first.")
    selected = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))["cnn_finetuned"]["selected"]
    runs_root = FINETUNE_DIR / f"runs_{args.source}" / selected
    out_root = OUT_ROOTS["cuda"] if args.source == "cuda" else OUT_ROOTS["cpu"] / selected

    id_to_label = vocabulary.ID_TO_LABEL
    num_classes = len(id_to_label)
    labels = [id_to_label[str(i)] for i in range(num_classes)]
    models, trained = {}, {}
    for seed in args.seeds:
        run = runs_root / f"seed{seed}"
        if not (run / "val_metrics.json").exists():
            raise SystemExit(f"{run} is not a finished run (no val_metrics.json).")
        if (out_root / f"seed{seed}" / "test_predictions.csv").exists() and not args.force:
            print(f"seed {seed}: already scored - skipping (use --force to redo)")
            continue
        trained[seed] = json.loads((run / "val_metrics.json").read_text(encoding="utf-8"))
        models[seed] = cnn_baseline.load_finetuned_classifier(run / "best.pt", num_classes, trained[seed]["config"]["hparams"])
    if not models:
        return

    split = pd.read_csv(config.CUSTOM10_SPLIT_PATH, dtype={"video_id": str, "signer_id": str})
    split = split[split["split"].isin(["train", "val", "test"])].reset_index(drop=True)
    probs = {seed: np.zeros((len(split), num_classes)) for seed in models}
    for i, vid in enumerate(tqdm(split["video_id"], desc=f"Scoring {len(models)} model(s) on CPU")):
        frames, _ = cnn_baseline.read_sampled_frames(custom10.video_path_for(vid))
        images = cnn_baseline.preprocess_frames(frames)
        for seed, model in models.items():
            probs[seed][i] = torch.softmax(model(images), dim=1)[0].numpy()

    eval_criterion = torch.nn.CrossEntropyLoss()
    for seed, model in models.items():
        out = out_root / f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        m = {}
        for s in ("train", "val", "test"):
            rows = split["split"] == s
            p = probs[seed][rows.to_numpy()]
            y = split.loc[rows, "class_id"].astype(int).to_numpy()
            loss = float(eval_criterion(torch.log(torch.from_numpy(p).clamp_min(1e-12)), torch.from_numpy(y)))
            m[s] = train_lib.metrics_from_probs(y, p, loss, num_classes)
            if s in ("val", "test"):
                train_lib.save_predictions(m[s], list(split.loc[rows, "video_id"]), id_to_label, out / f"{s}_predictions.csv")

        device_val = pd.read_csv(runs_root / f"seed{seed}" / "val_predictions.csv", dtype={"video_id": str}).set_index("video_id")
        cpu_val = pd.read_csv(out / "val_predictions.csv", dtype={"video_id": str}).set_index("video_id").loc[device_val.index]
        pcols = [f"p_{n}" for n in labels]
        parity = {
            "split": "val",
            "training_device": trained[seed]["hardware"]["device"],
            "n_clips": len(device_val),
            "argmax_differs": int((cpu_val["y_pred"].to_numpy() != device_val["y_pred"].to_numpy()).sum()),
            "max_abs_prob_diff": float(np.abs(cpu_val[pcols].to_numpy() - device_val[pcols].to_numpy()).max()),
            "note": "same weights; CPU decodes the raw videos, the training device read the pre-decoded frames",
        }

        per_class = classification_report(
            m["test"].y_true, m["test"].y_pred, labels=list(range(num_classes)), target_names=labels, output_dict=True, zero_division=0
        )
        cfg = trained[seed]["config"]
        n_params = sum(p.numel() for p in model.parameters())
        report = {
            "model": f"custom10_cnn_{cnn_baseline.FINETUNED_VARIANT}",
            "run_name": str(out.relative_to(config.CUSTOM10_MODELS_OUTPUT_DIR)).replace("\\", "/"),
            "mode": "cnn_pixels_finetuned",
            "params": n_params,
            "trainable_params": n_params,
            "num_frames": cfg["num_frames"],
            "splits": {s: int((split["split"] == s).sum()) for s in ("train", "val", "test")},
            "best_epoch": trained[seed]["best_epoch"],
            "epochs_run": trained[seed]["epochs_run"],
            "training_time_seconds": trained[seed]["training_time_seconds"],
            "training_time_note": trained[seed]["training_time_note"],
            "hardware": trained[seed]["hardware"],
            **{s: m[s].to_json() for s in ("train", "val", "test")},
            "test_per_class": {label: per_class[label] for label in labels},
            "selected_config": selected,
            "config": cfg,
            "scored": {"device": "cpu", "path": "read_sampled_frames + preprocess_frames on the raw videos", "val_parity": parity},
        }
        train_lib.save_json(report, out / "metrics.json")
        train_lib.save_json(parity, out / "parity.json")
        train_lib.save_json(
            {
                "profile": "custom10", "mode": "cnn_pixels_finetuned", "backbone": cnn_baseline.BACKBONE_NAME,
                "num_frames": cfg["num_frames"], "hparams": cfg["hparams"], "num_classes": num_classes, "id_to_label": id_to_label,
            },
            out / "model_config.json",
        )
        train_lib.save_confusion_matrix(m["test"].confusion, id_to_label, out / "test_confusion_matrix.csv")
        shutil.copy2(runs_root / f"seed{seed}" / "best.pt", out / "checkpoint.pt")
        print(
            f"seed {seed}: test acc={m['test'].accuracy:.4f} macro-F1={m['test'].macro_f1:.4f} | "
            f"val parity: {parity['argmax_differs']}/{parity['n_clips']} predictions differ, max |dp| {parity['max_abs_prob_diff']:.2e}"
        )
    print(f"Outputs: {out_root}")


if __name__ == "__main__":
    main()

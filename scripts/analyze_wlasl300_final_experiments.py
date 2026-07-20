"""Milestone 6 deeper analysis (Phase 3 of the final-report task): per-class
accuracy, prediction confidence, and concrete error examples, on top of the
aggregate metrics already in every experiment's metrics.json.

Two parts:

1. Per-class accuracy - read straight from each experiment's
   test_confusion_matrix.csv (already saved by every training script; no
   retraining or checkpoint reload needed). Written to one combined CSV so
   per-class trends are comparable across every experiment in the table.

2. Confidence analysis + error examples - reloads checkpoints for the
   headline single/dual-modality Transformer models (A hand-only, B
   hand+pose, C face-only, D face+hand concat, H joint-fusion final) plus
   the original Exp2 BiLSTM baseline, re-runs the test set once each
   (seconds, not minutes - no training), and reports mean softmax
   confidence for correct vs. incorrect predictions plus the most
   confidently-wrong examples per model.

Read-only against dataset/ and outputs/models/*/checkpoint.pt - writes only
to outputs/models/wlasl300_analysis/.

Usage:
    python scripts/analyze_wlasl300_final_experiments.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src import config, train as train_lib
from src.dataset import MultimodalSignDataset
from src.models.baseline_hand_pose import BaselineHandPoseModel
from src.models.fusion_variants import (
    RAW_FACE_DIM,
    ConcatTransformerFusionSLRModel,
    JointTransformerFusionSLRModel,
    SingleBranchTransformerSLRModel,
)

OUT_DIR = config.MODELS_OUTPUT_DIR / "wlasl300_analysis"
HYBRID_DIR = config.WLASL300_HYBRID_OUTPUT_DIR
device = train_lib.get_device()
id_to_label = json.loads(config.WLASL300_ID_TO_LABEL_PATH.read_text(encoding="utf-8"))
num_classes = len(id_to_label)
max_len = json.loads(config.WLASL300_SEQUENCE_STATS_PATH.read_text(encoding="utf-8"))["target_length"] + 1
_HAND_SLICE = slice(RAW_FACE_DIM, RAW_FACE_DIM + 132)

# --- Part 1: per-class accuracy from every experiment's confusion matrix ---

CONFUSION_MATRICES = {
    "Exp1_hand_only_bilstm": config.WLASL300_HAND_ONLY_OUTPUT_DIR / "test_confusion_matrix.csv",
    "Exp2_hand_pose_baseline_bilstm": config.WLASL300_BASELINE_OUTPUT_DIR / "test_confusion_matrix.csv",
    "Exp3_engineered_concat_bilstm": config.WLASL300_MULTIMODAL_MODEL_OUTPUT_DIR / "test_confusion_matrix.csv",
    "Exp4_raw_concat_bilstm": config.WLASL300_RAW_FACE_HAND_POSE_OUTPUT_DIR / "test_confusion_matrix.csv",
    "Exp5_gated_fusion_bilstm": config.WLASL300_DEEP_FACIAL_GATED_OUTPUT_DIR / "test_confusion_matrix.csv",
}
if HYBRID_DIR.exists():
    for run_dir in sorted(HYBRID_DIR.iterdir()):
        cm_path = run_dir / "test_confusion_matrix.csv"
        if cm_path.exists():
            CONFUSION_MATRICES[run_dir.name] = cm_path


def per_class_accuracy_from_confusion(cm_path: Path) -> pd.Series:
    cm = pd.read_csv(cm_path, index_col=0)
    values = cm.values.astype(np.float64)
    row_sums = values.sum(axis=1)
    diag = np.diag(values)
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = np.where(row_sums > 0, diag / row_sums, np.nan)
    return pd.Series(acc, index=cm.index)


def build_per_class_table() -> pd.DataFrame:
    columns = {}
    for name, path in CONFUSION_MATRICES.items():
        if not path.exists():
            continue
        columns[name] = per_class_accuracy_from_confusion(path)
    table = pd.DataFrame(columns)
    table.index.name = "gloss"
    table["n_experiments_correct_at_least_once"] = (table > 0).sum(axis=1)
    table = table.sort_index()
    return table


# --- Part 2: confidence analysis + error examples for headline models ------


def load_test_loader(features_dir: Path) -> DataLoader:
    ds = MultimodalSignDataset(
        "test",
        split_csv=config.WLASL300_SPLIT_PATH,
        features_dir=features_dir,
        masks_dir=config.WLASL300_MULTIMODAL_MASKS_DIR,
        labels_dir=config.WLASL300_MULTIMODAL_LABELS_DIR,
    )
    return DataLoader(ds, batch_size=16, shuffle=False)


def build_model_for_run(name: str, run_dir: Path):
    """Reconstructs a model + its matching test DataLoader from a saved
    metrics.json's `args`, for the model families used by the headline
    Transformer experiments (A/B/C/D/H) plus the original Exp2 BiLSTM
    baseline (kept as the pre-Transformer reference point)."""
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return None, None, None
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    args = saved["args"]

    if name == "Exp2_hand_pose_baseline_bilstm":
        model = BaselineHandPoseModel(input_dim=164, num_classes=num_classes)
        loader = load_test_loader(config.WLASL300_MULTIMODAL_FEATURES_DIR)
        return model, loader, (lambda f: f[..., config.WLASL300_HAND_POSE_SLICE])

    if "mode" in args:  # SingleBranchTransformerSLRModel (A/B/C)
        mode_cfg = {
            "hand": dict(input_slice=_HAND_SLICE, input_dim=132, normalize_face=False),
            "hand_pose": dict(input_slice=config.WLASL300_RAW_HAND_POSE_SLICE, input_dim=164, normalize_face=False),
            "face": dict(input_slice=config.WLASL300_RAW_FACE_SLICE, input_dim=RAW_FACE_DIM, normalize_face=True),
        }[args["mode"]]
        model = SingleBranchTransformerSLRModel(
            input_dim=mode_cfg["input_dim"],
            d_model=args["d_model"],
            nhead=args["nhead"],
            num_layers=args["num_layers"],
            dropout=args["dropout"],
            num_classes=num_classes,
            input_slice=mode_cfg["input_slice"],
            normalize_face=mode_cfg["normalize_face"],
            max_len=max_len,
        )
        loader = load_test_loader(config.WLASL300_RAW_FACE_HAND_POSE_DIR)
        return model, loader, None

    if args.get("architecture") in ("concat_transformer", "joint_transformer", "cross_modal"):
        drop_pose = args.get("drop_pose", False)
        hand_pose_dim = 132 if drop_pose else 164
        hand_pose_slice = _HAND_SLICE if drop_pose else config.WLASL300_RAW_HAND_POSE_SLICE
        model_cls = {
            "concat_transformer": ConcatTransformerFusionSLRModel,
            "joint_transformer": JointTransformerFusionSLRModel,
        }.get(args["architecture"])
        if model_cls is None:
            return None, None, None
        model = model_cls(
            hand_pose_dim=hand_pose_dim,
            d_model=args["d_model"],
            nhead=args["nhead"],
            num_layers=args["num_layers"],
            dropout=args["dropout"],
            num_classes=num_classes,
            face_slice=config.WLASL300_RAW_FACE_SLICE,
            hand_pose_slice=hand_pose_slice,
            max_len=max_len,
        )
        loader = load_test_loader(config.WLASL300_RAW_FACE_HAND_POSE_DIR)
        return model, loader, None

    return None, None, None


HEADLINE_RUNS = {
    "Exp2_hand_pose_baseline_bilstm": config.WLASL300_BASELINE_OUTPUT_DIR,
    "ExpA_hand_only_transformer": HYBRID_DIR / "exp_a_hand_only_transformer",
    "ExpB_hand_pose_transformer": HYBRID_DIR / "exp_b_hand_pose_transformer",
    "ExpC_face_only_transformer": HYBRID_DIR / "exp_c_face_only_transformer",
    "ExpD_face_hand_concat_transformer": HYBRID_DIR / "exp_d_face_hand_concat_transformer",
    "ExpH_joint_transformer_final": HYBRID_DIR / "joint_transformer_v2_nopose",
}


@torch.no_grad()
def run_inference(model, loader, feature_transform=None) -> pd.DataFrame:
    model.to(device).eval()
    rows = []
    for batch in loader:
        features = batch["features"].to(device)
        if feature_transform is not None:
            features = feature_transform(features)
        mask = batch["mask"].to(device)
        logits = model(features, mask)
        probs = torch.softmax(logits, dim=1)
        confidences, preds = probs.max(dim=1)
        labels = batch["label"].tolist()
        for vid, y, p, c in zip(batch["video_id"], labels, preds.cpu().tolist(), confidences.cpu().tolist()):
            rows.append({"video_id": vid, "true_id": y, "pred_id": p, "confidence": c, "correct": y == p})
    return pd.DataFrame(rows)


def analyze_confidence() -> tuple[dict, pd.DataFrame]:
    summary = {}
    all_errors = []
    for name, run_dir in HEADLINE_RUNS.items():
        ckpt_path = run_dir / "checkpoint.pt"
        if not ckpt_path.exists():
            print(f"[skip] {name}: no checkpoint at {ckpt_path}")
            continue
        model, loader, feature_transform = build_model_for_run(name, run_dir)
        if model is None:
            print(f"[skip] {name}: could not reconstruct model from metrics.json args")
            continue
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        preds_df = run_inference(model, loader, feature_transform)

        correct = preds_df[preds_df["correct"]]
        wrong = preds_df[~preds_df["correct"]]
        summary[name] = {
            "test_accuracy": float(preds_df["correct"].mean()),
            "mean_confidence_correct": float(correct["confidence"].mean()) if len(correct) else None,
            "mean_confidence_incorrect": float(wrong["confidence"].mean()) if len(wrong) else None,
            "confidence_gap": (
                float(correct["confidence"].mean() - wrong["confidence"].mean())
                if len(correct) and len(wrong)
                else None
            ),
            "n_correct": int(len(correct)),
            "n_incorrect": int(len(wrong)),
        }

        top_wrong = wrong.sort_values("confidence", ascending=False).head(10).copy()
        top_wrong["model"] = name
        top_wrong["true_gloss"] = top_wrong["true_id"].astype(str).map(id_to_label)
        top_wrong["pred_gloss"] = top_wrong["pred_id"].astype(str).map(id_to_label)
        all_errors.append(top_wrong)
        print(f"[ok] {name}: acc={summary[name]['test_accuracy']:.4f} "
              f"conf_correct={summary[name]['mean_confidence_correct']} "
              f"conf_wrong={summary[name]['mean_confidence_incorrect']}")

    errors_df = pd.concat(all_errors, ignore_index=True) if all_errors else pd.DataFrame()
    return summary, errors_df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    per_class = build_per_class_table()
    per_class.to_csv(OUT_DIR / "per_class_accuracy.csv")
    print(f"Per-class accuracy table: {per_class.shape[0]} classes x {per_class.shape[1]} columns "
          f"-> {OUT_DIR / 'per_class_accuracy.csv'}")

    confidence_summary, error_examples = analyze_confidence()
    (OUT_DIR / "confidence_analysis.json").write_text(json.dumps(confidence_summary, indent=2), encoding="utf-8")
    print(f"Confidence analysis -> {OUT_DIR / 'confidence_analysis.json'}")
    if not error_examples.empty:
        error_examples.to_csv(OUT_DIR / "confidently_wrong_examples.csv", index=False)
        print(f"Confidently-wrong error examples -> {OUT_DIR / 'confidently_wrong_examples.csv'}")


if __name__ == "__main__":
    main()

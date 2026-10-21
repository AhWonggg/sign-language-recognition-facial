"""Investigates why the face-only Transformer scores at chance (about 10%).

Checks, each written to outputs/custom10/face_only_diagnosis.json:

1. Training curves of every face-only run on disk: did the model ever fit the
   *training* split? (Under-fitting and over-fitting have different causes.)
2. Input validity: NaN/Inf, frames without a face, value scale of the
   normalized face mesh vs. its clip-to-clip spread.
3. Linear probes (standardized clip-level mean+std features, logistic
   regression, fit on train, scored on the signer-independent test split):
   does face input carry *any* sign information a simple model can use?
   Run for the normalized raw mesh, the 19 engineered facial features, and
   hand features as a reference.
4. Signer identification: how well the same face features identify the
   signer (5-fold CV within train+val+test pooled). High signer accuracy and
   chance sign accuracy together point to the face encoding who is signing,
   not what is signed - which cannot transfer to unseen test signers.

5. (optional, --retrain-standardized) the face-only Transformer retrained
   with its input z-scored per feature on training-split statistics - a
   direct test of the scaling hypothesis behind check 2.

No production model is changed and nothing is tuned on the test split;
test scores are reported once per probe.

Usage:
    python scripts/diagnose_face_only.py
    python scripts/diagnose_face_only.py --retrain-standardized 42 43 44
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.models.fusion_variants import normalize_landmarks

OUT_PATH = config.CUSTOM10_REPORTS_DIR / "face_only_diagnosis.json"


def training_curves() -> dict:
    out = {}
    for hist in sorted(config.CUSTOM10_MODELS_OUTPUT_DIR.glob("**/history.json")):
        cfg = hist.parent / "model_config.json"
        if not cfg.exists() or json.loads(cfg.read_text(encoding="utf-8")).get("mode") not in ("face", "hand"):
            continue
        h = json.loads(hist.read_text(encoding="utf-8"))
        rel = str(hist.parent.relative_to(config.CUSTOM10_MODELS_OUTPUT_DIR)).replace("\\", "/")
        out[rel] = {
            "mode": json.loads(cfg.read_text(encoding="utf-8"))["mode"],
            "epochs": len(h["train_accuracy"]),
            "max_train_accuracy": max(h["train_accuracy"]),
            "max_val_accuracy": max(h["val_accuracy"]),
            "min_val_loss_epoch": int(np.argmin(h["val_loss"])) + 1,
        }
    return out


def clip_features(split: pd.DataFrame) -> dict[str, np.ndarray]:
    """Clip-level mean and std over valid (unpadded) frames, per input type."""
    feats: dict[str, list] = {"face_mesh_normalized": [], "face_engineered_19": [], "hand": []}
    checks = {"nonfinite_values": 0, "clips": 0, "face_missing_frames": 0, "valid_frames": 0}
    within_clip_sd, between_clip_sd_src = [], []
    for vid in split["video_id"]:
        x = np.load(config.CUSTOM10_RAW_FACE_HAND_POSE_DIR / f"{vid}.npy")
        m = np.load(config.CUSTOM10_MASKS_DIR / f"{vid}.npy").astype(bool)
        checks["nonfinite_values"] += int((~np.isfinite(x)).sum())
        checks["clips"] += 1
        valid = x[m]
        face_raw = valid[:, config.CUSTOM10_RAW_FACE_SLICE]
        checks["face_missing_frames"] += int((np.abs(face_raw).sum(axis=1) == 0).sum())
        checks["valid_frames"] += len(valid)
        face_norm = normalize_landmarks(torch.from_numpy(face_raw).float().unsqueeze(0)).squeeze(0).numpy()
        within_clip_sd.append(face_norm.std(axis=0).mean())
        between_clip_sd_src.append(face_norm.mean(axis=0))
        hand = valid[:, config.CUSTOM10_HAND_SLICE]
        eng = np.load(config.CUSTOM10_FACE_FEATURES_DIR / f"{vid}.npy")[:, :19]
        for key, arr in (("face_mesh_normalized", face_norm), ("face_engineered_19", eng), ("hand", hand)):
            feats[key].append(np.concatenate([arr.mean(axis=0), arr.std(axis=0)]))
    checks["mean_within_clip_sd_of_normalized_mesh"] = float(np.mean(within_clip_sd))
    checks["between_clip_sd_of_mean_normalized_mesh"] = float(np.stack(between_clip_sd_src).std(axis=0).mean())
    return {k: np.nan_to_num(np.stack(v)) for k, v in feats.items()}, checks


def probe(X: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray) -> dict:
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"))
    clf.fit(X[train], y[train])
    pred = clf.predict(X[test])
    return {
        "train_accuracy": float(accuracy_score(y[train], clf.predict(X[train]))),
        "test_accuracy": float(accuracy_score(y[test], pred)),
        "test_macro_f1": float(f1_score(y[test], pred, average="macro", zero_division=0)),
    }


def signer_id(X: np.ndarray, signers: np.ndarray) -> dict:
    counts = pd.Series(signers).value_counts()
    keep = np.isin(signers, counts[counts >= 5].index)  # 5-fold CV needs >= 5 clips per signer
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scores = cross_val_score(clf, X[keep], signers[keep], cv=cv)
    n_signers = int(len(np.unique(signers[keep])))
    return {"signers": n_signers, "clips": int(keep.sum()), "cv_accuracy": float(scores.mean()), "chance": 1 / n_signers}


class StandardizedFaceTransformer(torch.nn.Module):
    """Face-only Transformer whose normalized mesh + velocity input is
    z-scored per feature with statistics from the training split (stored as
    buffers). Tests the hypothesis that the original face-only model fails
    because clip-to-clip differences are tiny relative to the mean face."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, num_classes: int, max_len: int) -> None:
        super().__init__()
        from src.models import model_factory
        from src.models.fusion_variants import SingleBranchTransformerSLRModel

        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.inner = SingleBranchTransformerSLRModel(
            input_dim=mean.numel(), num_classes=num_classes, max_len=max_len, **model_factory.DEFAULT_HPARAMS
        )

    @staticmethod
    def face_input(features: torch.Tensor) -> torch.Tensor:
        from src.models.fusion_variants import temporal_movement

        n = normalize_landmarks(features[..., config.CUSTOM10_RAW_FACE_SLICE])
        return torch.cat([n, temporal_movement(n)], dim=-1)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = (self.face_input(features) - self.mean) / self.std
        x = x * mask.unsqueeze(-1)  # padded frames stay zero after standardization
        return self.inner(x, mask)


def retrain_standardized(seeds: list[int]) -> dict:
    from torch.utils.data import DataLoader

    from src import train as train_lib
    from src.dataset import MultimodalSignDataset

    common = dict(
        split_csv=config.CUSTOM10_SPLIT_PATH,
        features_dir=config.CUSTOM10_RAW_FACE_HAND_POSE_DIR,
        masks_dir=config.CUSTOM10_MASKS_DIR,
        labels_dir=config.CUSTOM10_LABELS_DIR,
    )
    ds = {s: MultimodalSignDataset(s, **common) for s in ("train", "val", "test")}
    target_length = json.loads(config.CUSTOM10_SEQUENCE_STATS_PATH.read_text(encoding="utf-8"))["target_length"]

    # Feature statistics from valid training frames only.
    total, total_sq, n = 0.0, 0.0, 0
    for batch in DataLoader(ds["train"], batch_size=32):
        x = StandardizedFaceTransformer.face_input(batch["features"])[batch["mask"].bool()]
        total = total + x.sum(0)
        total_sq = total_sq + (x**2).sum(0)
        n += x.shape[0]
    mean = total / n
    std = torch.sqrt(torch.clamp(total_sq / n - mean**2, min=1e-12)) + 1e-6

    out = {}
    for seed in seeds:
        train_lib.set_seed(seed)
        loaders = {s: DataLoader(d, batch_size=16, shuffle=(s == "train")) for s, d in ds.items()}
        model = StandardizedFaceTransformer(mean, std, num_classes=10, max_len=target_length + 1)
        weights = train_lib.compute_class_weights(list(ds["train"].rows["class_id"]), 10)
        crit = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
        ckpt = config.CUSTOM10_REPORTS_DIR / "face_only_diagnosis_ckpt" / f"seed{seed}.pt"
        fit = train_lib.fit(
            model, loaders["train"], loaders["val"], torch.device("cpu"), 10, ckpt,
            num_epochs=100, lr=1e-3, weight_decay=1e-3, patience=15, criterion=crit,
        )
        ev = torch.nn.CrossEntropyLoss()
        m = {s: train_lib.evaluate(model, loaders[s], ev, torch.device("cpu"), 10) for s in ("train", "val", "test")}
        out[f"seed{seed}"] = {
            "max_train_accuracy_during_training": max(fit["history"]["train_accuracy"]),
            "best_epoch": fit["best_epoch"],
            **{f"{s}_accuracy": m[s].accuracy for s in m},
            "test_macro_f1": m["test"].macro_f1,
        }
        ckpt.unlink(missing_ok=True)
    return out


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--retrain-standardized", nargs="*", type=int, metavar="SEED",
        help="Also retrain the face-only Transformer on train-standardized input for these seeds (default 42 43 44)",
    )
    args = parser.parse_args()

    split = pd.read_csv(config.CUSTOM10_SPLIT_PATH, dtype={"video_id": str, "signer_id": str})
    split = split[split["split"].isin(["train", "val", "test"])].reset_index(drop=True)
    y = split["class_id"].to_numpy()
    signers = (split["source"] + ":" + split["signer_id"]).to_numpy()
    train = (split["split"] == "train").to_numpy()
    test = (split["split"] == "test").to_numpy()

    feats, checks = clip_features(split)
    result = {
        "training_curves": training_curves(),
        "input_checks": checks,
        "sign_probe_train_to_test": {k: probe(X, y, train, test) for k, X in feats.items()},
        "signer_identification_5fold": {k: signer_id(X, signers) for k, X in feats.items()},
        "chance_sign_accuracy": 0.1,
    }
    if args.retrain_standardized is not None:
        result["standardized_face_transformer"] = retrain_standardized(args.retrain_standardized or [42, 43, 44])
    OUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

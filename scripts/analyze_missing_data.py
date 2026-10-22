"""How sensitive are the trained models to missing hand detections?
Uses the existing multi-seed checkpoints and the fixed 126-clip test split;
nothing is retrained and no clip is removed.

Part A - observational (outputs/custom10/robustness/accuracy_by_subgroup.csv)
    Seed-averaged accuracy of each model group per test-clip subgroup:
    hand-detection rate, clip length, and source dataset. Read from the saved
    test_predictions.csv files. Subgroups are small and confounded with sign
    and signer, so this describes where errors fall; it does not show cause.

Part B - controlled stress test (outputs/custom10/robustness/stress_test.csv)
    For every test clip, a fixed fraction of the frames in which MediaPipe
    found a hand has its hand landmarks removed (as if the detector had missed
    them), then hand/pose features are recomputed with the same code the
    offline pipeline uses (compute_features_for_clip), so velocity features
    stay consistent. The dropped frames are chosen with a fixed RNG and are
    identical for every model and seed (paired). For face models, a
    "face removed" condition zeroes the whole face mesh: an out-of-distribution
    input (faces were present in 99.9% of training frames), so it bounds how
    much the prediction leans on the face rather than measuring a real
    failure mode.

Usage:
    python scripts/analyze_missing_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from src import config, vocabulary
from src.hand_pose_features import is_valid_hand
from src.models import model_factory
from src.preprocessing.extract_hand_pose_features import compute_features_for_clip

OUT_DIR = config.CUSTOM10_REPORTS_DIR / "robustness"
SEEDS_DIR = config.CUSTOM10_MODELS_OUTPUT_DIR / "seeds"
DROP_RATES = (0.0, 0.25, 0.5, 0.75)
STRESS_MODES = ("hand", "hand_pose", "face_hand", "face_hand_pose")
RNG_SEED = 0
LABELS = list(range(len(vocabulary.TARGET_WORDS)))


def test_rows() -> pd.DataFrame:
    split = pd.read_csv(config.CUSTOM10_SPLIT_PATH, dtype={"video_id": str, "signer_id": str})
    test = split[split["split"] == "test"].reset_index(drop=True)
    det = pd.read_csv(config.CUSTOM10_DETECTION_REPORT_PATH, dtype={"video_id": str})
    return test.merge(det[["video_id", "frames", "hand_rate", "hand_frames"]], on="video_id", how="left")


def part_a(test: pd.DataFrame) -> pd.DataFrame:
    groups = {f"transformer:{p.name}": p for p in sorted(SEEDS_DIR.glob("*"))}
    cnn_root = config.CUSTOM10_MODELS_OUTPUT_DIR / "cnn"
    groups |= {f"cnn:{p.name}": p for p in sorted(cnn_root.glob("*"))} if cnn_root.exists() else {}
    df = test.copy()
    df["hand_rate_bin"] = pd.cut(df["hand_rate"], [0, 0.2, 0.35, 0.5, np.inf], right=False, labels=["<0.20", "0.20-0.35", "0.35-0.50", ">=0.50"]).astype(str)
    if df["hand_rate_bin"].eq("nan").any() or df["hand_rate"].isna().any():
        raise SystemExit("a test clip has no hand rate / fell outside the bins")
    df["length_bin"] = pd.cut(df["frames"], [0, 60, 90, 134, 10_000], labels=["<=60", "61-90", "91-134", ">134 (truncated)"]).astype(str)
    for group, path in groups.items():
        correct = []
        for pred in sorted(path.glob("seed*/test_predictions.csv")):
            p = pd.read_csv(pred, dtype={"video_id": str}).set_index("video_id")
            correct.append(p.loc[df["video_id"], "correct"].astype(float).to_numpy())
        df[group] = np.mean(correct, axis=0)
    rows = []
    for dim in ("hand_rate_bin", "length_bin", "source"):
        for level, g in df.groupby(dim):
            rows.append({"subgroup": dim, "level": level, "clips": len(g), "signers": g["signer_id"].nunique()} | {k: g[k].mean() for k in groups})
    return pd.DataFrame(rows)


def build_condition(video_id: str, rate: float, remove_face: bool, target_length: int) -> np.ndarray:
    """Stored training tensor with a fraction of hand detections removed and
    hand/pose features recomputed from the landmarks."""
    x = np.load(config.CUSTOM10_RAW_FACE_HAND_POSE_DIR / f"{video_id}.npy").copy()
    if rate > 0:
        hands = np.load(config.CUSTOM10_HAND_LANDMARKS_DIR / f"{video_id}.npy").copy()
        poses = np.load(config.CUSTOM10_POSE_LANDMARKS_DIR / f"{video_id}.npy")
        detected = np.flatnonzero([is_valid_hand(h[0]) or is_valid_hand(h[1]) for h in hands])
        rng = np.random.default_rng([RNG_SEED, int(rate * 100), sum(map(ord, video_id))])
        drop = rng.choice(detected, size=int(round(rate * len(detected))), replace=False)
        hands[drop] = 0.0
        hand_f, pose_f = compute_features_for_clip(hands, poses)
        n = min(len(hand_f), target_length)
        x[:n, config.CUSTOM10_HAND_SLICE] = hand_f[:n]
        x[:n, config.CUSTOM10_HAND_SLICE.stop :] = pose_f[:n]
    if remove_face:
        x[:, config.CUSTOM10_RAW_FACE_SLICE] = 0.0
    return x


def part_b(test: pd.DataFrame, target_length: int) -> pd.DataFrame:
    masks = torch.from_numpy(np.stack([np.load(config.CUSTOM10_MASKS_DIR / f"{v}.npy") for v in test["video_id"]]))
    y = test["class_id"].to_numpy()

    # Sanity check: recomputing features from landmarks with nothing dropped
    # must reproduce the stored tensor, or the stress test is not like-for-like.
    for vid in test["video_id"].head(10):
        hands = np.load(config.CUSTOM10_HAND_LANDMARKS_DIR / f"{vid}.npy")
        poses = np.load(config.CUSTOM10_POSE_LANDMARKS_DIR / f"{vid}.npy")
        hand_f, _ = compute_features_for_clip(hands, poses)
        stored = np.load(config.CUSTOM10_RAW_FACE_HAND_POSE_DIR / f"{vid}.npy")
        n = min(len(hand_f), target_length)
        if not np.allclose(hand_f[:n], stored[:n, config.CUSTOM10_HAND_SLICE], atol=1e-5):
            raise SystemExit(f"{vid}: recomputed hand features differ from the stored tensor - stress test would not be paired")

    conditions = [(r, False) for r in DROP_RATES] + [(0.0, True)]
    rows = []
    for rate, remove_face in conditions:
        x = torch.from_numpy(np.stack([build_condition(v, rate, remove_face, target_length) for v in test["video_id"]]))
        for mode in STRESS_MODES:
            if remove_face and "face" not in mode:
                continue
            for run in sorted((SEEDS_DIR / mode).glob("seed*")):
                cfg = json.loads((run / "model_config.json").read_text(encoding="utf-8"))
                ckpt = run / "checkpoint.pt"
                if not ckpt.exists():
                    print(f"skip {run}: checkpoint not on disk")
                    continue
                model = model_factory.build_model(mode, num_classes=cfg["num_classes"], max_len=cfg["target_length"] + 1, **cfg["hparams"])
                model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"])
                model.eval()
                with torch.no_grad():
                    pred = model(x, masks).argmax(1).numpy()
                rows.append(
                    {
                        "mode": mode,
                        "seed": int(run.name.removeprefix("seed")),
                        "hand_frames_dropped": rate,
                        "face_removed": remove_face,
                        "accuracy": float((pred == y).mean()),
                        "macro_f1": float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)),
                    }
                )
        print(f"done: drop {rate:.0%} face_removed={remove_face}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target_length = json.loads(config.CUSTOM10_SEQUENCE_STATS_PATH.read_text(encoding="utf-8"))["target_length"]
    test = test_rows()

    a = part_a(test)
    a.to_csv(OUT_DIR / "accuracy_by_subgroup.csv", index=False)
    b = part_b(test, target_length)
    b.to_csv(OUT_DIR / "stress_test.csv", index=False)

    group_cols = [c for c in a.columns if ":" in c]
    lines = [
        "# Missing-data robustness (generated by scripts/analyze_missing_data.py)",
        "",
        "## A. Seed-averaged test accuracy by subgroup (observational; small, confounded subgroups)",
        "",
        "| Subgroup | Level | Clips | Signers | " + " | ".join(group_cols) + " |",
        "|---|---|---|---|" + "---|" * len(group_cols),
    ]
    for _, r in a.iterrows():
        lines.append(
            f"| {r['subgroup']} | {r['level']} | {r['clips']} | {r['signers']} | " + " | ".join(f"{r[c]:.3f}" for c in group_cols) + " |"
        )
    summary = b.groupby(["mode", "face_removed", "hand_frames_dropped"])[["accuracy", "macro_f1"]].agg(["mean", "std"]).reset_index()
    lines += [
        "",
        "## B. Stress test: hand detections removed at random (paired, 5 seeds each, mean ± SD)",
        "",
        "| Model | Face removed | Hand frames dropped | Top-1 | Macro-F1 |",
        "|---|---|---|---|---|",
    ]
    for r in summary.itertuples(index=False):
        lines.append(f"| {r[0]} | {'yes' if r[1] else 'no'} | {r[2]:.0%} | {r[3]:.3f} ± {r[4]:.3f} | {r[5]:.3f} ± {r[6]:.3f} |")
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

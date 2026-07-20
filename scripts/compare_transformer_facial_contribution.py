"""Milestone 6 facial-contribution re-check under the controlled Transformer
ablation (Exp A/B/C/D/E/H): the original comparison
(scripts/compare_hand_only_vs_hybrid_predictions.py) pitted an
under-regularized BiLSTM hand-only model against a fully-regularized
Transformer fusion model, so its "face helps a little" conclusion partly
reflected the regularization/architecture upgrade, not facial information
itself. This script repeats the per-video overlap analysis with the
apples-to-apples pair introduced in this session: Exp A (hand-only
Transformer) vs Exp D (face+hand concat Transformer) - same branch
architecture, same regularization recipe, same training run, differing only
in whether the face branch is present - plus Exp A vs Exp H (joint fusion)
for reference.

Usage:
    python scripts/compare_transformer_facial_contribution.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from analyze_wlasl300_final_experiments import HEADLINE_RUNS, build_model_for_run, device, run_inference
from src import config


def load_predictions(name: str) -> dict[str, tuple[int, int]]:
    run_dir = HEADLINE_RUNS[name]
    model, loader, feature_transform = build_model_for_run(name, run_dir)
    ckpt = torch.load(run_dir / "checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    df = run_inference(model, loader, feature_transform)
    return {row.video_id: (row.true_id, row.pred_id) for row in df.itertuples()}


def compare(name_a: str, name_b: str) -> dict:
    preds_a = load_predictions(name_a)
    preds_b = load_predictions(name_b)
    assert set(preds_a) == set(preds_b), "test sets differ"

    both_right = only_a_right = only_b_right = both_wrong = 0
    for vid, (y, pa) in preds_a.items():
        _, pb = preds_b[vid]
        a_correct = pa == y
        b_correct = pb == y
        if a_correct and b_correct:
            both_right += 1
        elif a_correct and not b_correct:
            only_a_right += 1
        elif not a_correct and b_correct:
            only_b_right += 1
        else:
            both_wrong += 1

    total = len(preds_a)
    result = {
        "model_a": name_a,
        "model_b": name_b,
        "total": total,
        "both_right": both_right,
        "only_a_right": only_a_right,
        "only_b_right": only_b_right,
        "both_wrong": both_wrong,
        "a_accuracy": (both_right + only_a_right) / total,
        "b_accuracy": (both_right + only_b_right) / total,
        "net_videos_flipped_by_b": only_b_right - only_a_right,
    }
    print(f"\n=== {name_a} vs {name_b} ===")
    print(f"Test videos: {total}")
    print(f"Both correct:        {both_right:4d} ({both_right/total:.1%})")
    print(f"Only {name_a} correct: {only_a_right:4d} ({only_a_right/total:.1%})")
    print(f"Only {name_b} correct: {only_b_right:4d} ({only_b_right/total:.1%})")
    print(f"Both wrong:          {both_wrong:4d} ({both_wrong/total:.1%})")
    print(f"{name_a} accuracy: {result['a_accuracy']:.4f}")
    print(f"{name_b} accuracy: {result['b_accuracy']:.4f}")
    print(f"Net videos flipped correct by {name_b}: {result['net_videos_flipped_by_b']:+d}")
    return result


def main() -> None:
    a_vs_d = compare("ExpA_hand_only_transformer", "ExpD_face_hand_concat_transformer")
    a_vs_h = compare("ExpA_hand_only_transformer", "ExpH_joint_transformer_final")

    out_path = config.MODELS_OUTPUT_DIR / "wlasl300_analysis" / "facial_contribution_transformer_controlled.json"
    out_path.write_text(json.dumps({"a_vs_d": a_vs_d, "a_vs_h": a_vs_h}, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()

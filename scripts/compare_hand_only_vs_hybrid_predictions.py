"""Phase 9 facial-contribution analysis: loads the best checkpoints for
Experiment 1 (hand-only) and the winning Experiment 6 model
(joint_transformer_v2_nopose, face+hand) and compares their per-video test
predictions - not just aggregate accuracy - to check whether adding the face
branch helps on a genuinely different subset of videos (evidence it
contributes independent information) or is just noisy variance around the
same predictions.

Usage:
    python scripts/compare_hand_only_vs_hybrid_predictions.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader

from src import config, train as train_lib
from src.dataset import MultimodalSignDataset
from src.models.baseline_hand_pose import BaselineHandPoseModel
from src.models.fusion_variants import JointTransformerFusionSLRModel

device = train_lib.get_device()
id_to_label = json.loads(config.WLASL300_ID_TO_LABEL_PATH.read_text(encoding="utf-8"))
num_classes = len(id_to_label)

# Hand-only model + its dataset (184-dim multimodal features, hand-only slice).
hand_only_model = BaselineHandPoseModel(input_dim=132, num_classes=num_classes)
hand_only_ckpt = torch.load(
    config.WLASL300_HAND_ONLY_OUTPUT_DIR / "checkpoint.pt", map_location=device, weights_only=False
)
hand_only_model.load_state_dict(hand_only_ckpt["model_state_dict"])
hand_only_model.to(device).eval()

hand_only_test_ds = MultimodalSignDataset(
    "test",
    split_csv=config.WLASL300_SPLIT_PATH,
    features_dir=config.WLASL300_MULTIMODAL_FEATURES_DIR,
    masks_dir=config.WLASL300_MULTIMODAL_MASKS_DIR,
    labels_dir=config.WLASL300_MULTIMODAL_LABELS_DIR,
)
hand_only_loader = DataLoader(hand_only_test_ds, batch_size=16, shuffle=False)

# Winning face+hand model + its dataset (1598-dim raw_face_hand_pose features).
hybrid_model = JointTransformerFusionSLRModel(
    hand_pose_dim=132,
    d_model=96,
    nhead=4,
    num_layers=2,
    num_classes=num_classes,
    face_slice=config.WLASL300_RAW_FACE_SLICE,
    hand_pose_slice=slice(478 * 3, 478 * 3 + 132),
    max_len=118,
)
hybrid_ckpt = torch.load(
    config.WLASL300_HYBRID_OUTPUT_DIR / "joint_transformer_v2_nopose" / "checkpoint.pt",
    map_location=device,
    weights_only=False,
)
hybrid_model.load_state_dict(hybrid_ckpt["model_state_dict"])
hybrid_model.to(device).eval()

hybrid_test_ds = MultimodalSignDataset(
    "test",
    split_csv=config.WLASL300_SPLIT_PATH,
    features_dir=config.WLASL300_RAW_FACE_HAND_POSE_DIR,
    masks_dir=config.WLASL300_MULTIMODAL_MASKS_DIR,
    labels_dir=config.WLASL300_MULTIMODAL_LABELS_DIR,
)
hybrid_loader = DataLoader(hybrid_test_ds, batch_size=16, shuffle=False)


def predict(model, loader, feature_transform=None) -> dict[str, tuple[int, int]]:
    """Returns {video_id: (true_label, pred_label)}."""
    results = {}
    with torch.no_grad():
        for batch in loader:
            features = batch["features"].to(device)
            if feature_transform is not None:
                features = feature_transform(features)
            mask = batch["mask"].to(device)
            logits = model(features, mask)
            preds = logits.argmax(dim=1).cpu().tolist()
            labels = batch["label"].tolist()
            for vid, y, p in zip(batch["video_id"], labels, preds):
                results[vid] = (y, p)
    return results


def hand_only_transform(features: torch.Tensor) -> torch.Tensor:
    return features[..., config.WLASL300_HAND_ONLY_SLICE]


hand_only_preds = predict(hand_only_model, hand_only_loader, hand_only_transform)
hybrid_preds = predict(hybrid_model, hybrid_loader)

assert set(hand_only_preds) == set(hybrid_preds), "test sets differ between the two loaders"

both_right = only_hand_right = only_hybrid_right = both_wrong = 0
for vid, (y, p_hand) in hand_only_preds.items():
    _, p_hybrid = hybrid_preds[vid]
    hand_correct = p_hand == y
    hybrid_correct = p_hybrid == y
    if hand_correct and hybrid_correct:
        both_right += 1
    elif hand_correct and not hybrid_correct:
        only_hand_right += 1
    elif not hand_correct and hybrid_correct:
        only_hybrid_right += 1
    else:
        both_wrong += 1

total = len(hand_only_preds)
print(f"Test videos: {total}")
print(f"Both correct:            {both_right:4d} ({both_right/total:.1%})")
print(f"Only hand-only correct:  {only_hand_right:4d} ({only_hand_right/total:.1%})")
print(f"Only face+hand correct:  {only_hybrid_right:4d} ({only_hybrid_right/total:.1%})")
print(f"Both wrong:              {both_wrong:4d} ({both_wrong/total:.1%})")
print(f"\nHand-only accuracy:  {(both_right+only_hand_right)/total:.4f}")
print(f"Face+Hand accuracy:  {(both_right+only_hybrid_right)/total:.4f}")
print(f"Net videos flipped correct by adding face: {only_hybrid_right - only_hand_right:+d}")

output = {
    "total": total,
    "both_right": both_right,
    "only_hand_only_right": only_hand_right,
    "only_face_hand_right": only_hybrid_right,
    "both_wrong": both_wrong,
    "hand_only_accuracy": (both_right + only_hand_right) / total,
    "face_hand_accuracy": (both_right + only_hybrid_right) / total,
}
out_path = config.WLASL300_HYBRID_OUTPUT_DIR / "facial_contribution_analysis.json"
out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
print(f"\nSaved: {out_path}")

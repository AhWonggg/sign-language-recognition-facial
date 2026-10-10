"""One place that turns a modality "mode" into a model, shared by
scripts/train_custom10.py and src/inference.py so a checkpoint is always
rebuilt with exactly the architecture it was trained with.

Every mode reads the same (time, 1598) raw_face + hand + pose tensor
(config.CUSTOM10_*_SLICE) and simply looks at a different part of it:

    hand            hand features only                     (gesture-only baseline)
    hand_pose       hand + upper-body pose
    face            raw face mesh only
    face_hand       face mesh + hand, joint Transformer    (combined)
    face_hand_pose  face mesh + hand + pose, joint Transformer
"""

from __future__ import annotations

from torch import nn

from src import config
from src.models.fusion_variants import (
    RAW_FACE_DIM,
    JointTransformerFusionSLRModel,
    SingleBranchTransformerSLRModel,
)

MODES = ("hand", "hand_pose", "face", "face_hand", "face_hand_pose")

# Which MediaPipe detectors a mode needs at inference time.
MODE_MODALITIES: dict[str, frozenset[str]] = {
    "hand": frozenset({"hand"}),
    "hand_pose": frozenset({"hand", "pose"}),
    "face": frozenset({"face"}),
    "face_hand": frozenset({"face", "hand"}),
    "face_hand_pose": frozenset({"face", "hand", "pose"}),
}

DEFAULT_HPARAMS = {"d_model": 96, "nhead": 4, "num_layers": 2, "dropout": 0.4}


def build_model(mode: str, num_classes: int, max_len: int, **hparams) -> nn.Module:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    hp = DEFAULT_HPARAMS | {k: v for k, v in hparams.items() if k in DEFAULT_HPARAMS}
    common = dict(num_classes=num_classes, max_len=max_len, **hp)

    if mode == "hand":
        return SingleBranchTransformerSLRModel(input_dim=132, input_slice=config.CUSTOM10_HAND_SLICE, **common)
    if mode == "hand_pose":
        return SingleBranchTransformerSLRModel(input_dim=164, input_slice=config.CUSTOM10_HAND_POSE_SLICE, **common)
    if mode == "face":
        return SingleBranchTransformerSLRModel(
            input_dim=RAW_FACE_DIM, input_slice=config.CUSTOM10_RAW_FACE_SLICE, normalize_face=True, **common
        )
    hand_pose_slice = config.CUSTOM10_HAND_SLICE if mode == "face_hand" else config.CUSTOM10_HAND_POSE_SLICE
    return JointTransformerFusionSLRModel(
        hand_pose_dim=hand_pose_slice.stop - hand_pose_slice.start,
        face_slice=config.CUSTOM10_RAW_FACE_SLICE,
        hand_pose_slice=hand_pose_slice,
        **common,
    )

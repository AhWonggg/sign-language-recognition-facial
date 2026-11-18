"""The two landmark Transformer architectures used by src/models/model_factory.py:

  SingleBranchTransformerSLRModel - one input slice (hand, hand+pose, or the
     raw face mesh) through one TransformerSequenceEncoder.
  JointTransformerFusionSLRModel - face and hand(+pose) tokens concatenated
     into one sequence (with learned modality-type embeddings), encoded by a
     single shared Transformer, then pooled.

Both read the (time, 1598) raw_face + hand + pose tensor
(config.CUSTOM10_*_SLICE). The raw face slice is normalised
(nose-centering + inter-eye scaling + per-frame velocity,
src/models/face_encoder.py) before it enters a Transformer.
"""

from __future__ import annotations

import torch
from torch import nn

from src.models.attention import AttentionPooling
from src.models.face_encoder import RAW_FACE_DIM, normalize_landmarks, temporal_movement
from src.models.transformer_encoder import TransformerSequenceEncoder

HAND_POSE_DIM = 164


def _default_slices(raw_face_dim: int, hand_pose_dim: int) -> tuple[slice, slice]:
    return slice(0, raw_face_dim), slice(raw_face_dim, raw_face_dim + hand_pose_dim)


class SingleBranchTransformerSLRModel(nn.Module):
    """Single-modality Transformer (modes hand, hand_pose, face).

    Set `normalize_face=True` for the face-only case to apply the same
    nose-centered/inter-eye-scaled/velocity normalization as the face input
    of JointTransformerFusionSLRModel; leave False for hand/hand+pose input,
    which is already engineered (no raw landmark geometry to normalize)."""

    def __init__(
        self,
        input_dim: int,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_classes: int = 100,
        input_slice: slice | None = None,
        normalize_face: bool = False,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        self.input_slice = input_slice
        self.normalize_face = normalize_face
        encoder_input_dim = input_dim * 2 if normalize_face else input_dim
        self.encoder = TransformerSequenceEncoder(
            input_dim=encoder_input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
            max_len=max_len,
        )
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = features[..., self.input_slice] if self.input_slice is not None else features
        if self.normalize_face:
            normalized = normalize_landmarks(x)
            velocity = temporal_movement(normalized)
            x = torch.cat([normalized, velocity], dim=-1)
        pooled = self.encoder(x, mask)
        return self.classifier(pooled)


class JointTransformerFusionSLRModel(nn.Module):
    """Concatenates face and hand+pose tokens into one sequence (2x time
    length) with learned modality-type embeddings, encodes them jointly with
    a single shared Transformer, then attention-pools over all tokens."""

    def __init__(
        self,
        raw_face_dim: int = RAW_FACE_DIM,
        hand_pose_dim: int = HAND_POSE_DIM,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 192,
        dropout: float = 0.3,
        num_classes: int = 100,
        face_slice: slice | None = None,
        hand_pose_slice: slice | None = None,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        default_face_slice, default_hp_slice = _default_slices(raw_face_dim, hand_pose_dim)
        self.face_slice = face_slice if face_slice is not None else default_face_slice
        self.hand_pose_slice = hand_pose_slice if hand_pose_slice is not None else default_hp_slice
        self.max_len = max_len

        self.face_proj = nn.Sequential(nn.Linear(raw_face_dim * 2, d_model), nn.ReLU(), nn.Dropout(dropout))
        self.hand_pose_proj = nn.Sequential(nn.Linear(hand_pose_dim, d_model), nn.ReLU(), nn.Dropout(dropout))
        self.face_type_embedding = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.hand_pose_type_embedding = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len * 2, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True
        )
        self.joint_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool = AttentionPooling(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        raw_face = features[..., self.face_slice]
        hand_pose = features[..., self.hand_pose_slice]
        time_steps = features.shape[1]
        if time_steps > self.max_len:
            raise ValueError(f"sequence length {time_steps} exceeds max_len {self.max_len}")

        normalized = normalize_landmarks(raw_face)
        velocity = temporal_movement(normalized)
        face_input = torch.cat([normalized, velocity], dim=-1)

        face_tok = self.face_proj(face_input) + self.face_type_embedding
        hp_tok = self.hand_pose_proj(hand_pose) + self.hand_pose_type_embedding
        tokens = torch.cat([face_tok, hp_tok], dim=1)  # (batch, 2*time, d_model)
        tokens = tokens + self.pos_embedding[:, : tokens.shape[1], :]

        joint_mask = torch.cat([mask, mask], dim=1)  # (batch, 2*time)
        key_padding_mask = ~joint_mask
        encoded = self.joint_encoder(tokens, src_key_padding_mask=key_padding_mask)
        pooled = self.pool(encoded, joint_mask)
        return self.classifier(pooled)

"""Model 4 (proposed, deep facial representation): a raw-landmark FaceEncoder
(nose-centered + inter-eye-scaled normalization, per-frame movement features,
projection -> BiLSTM temporal encoder -> attention pooling) fused with a
hand+pose encoder (same trunk shape as BaselineHandPoseModel, stopping at the
pooled embedding) via a learned Gated Multimodal Unit
(src/models/gated_fusion.py) - not the fixed-weight concat fusion used by
MultimodalFaceHandPoseModel / the raw-face-hand-pose ablation.

Intended as a first, untuned WLASL300 run to establish this architecture
family's baseline - hyperparameters mirror the earlier controlled
experiments' defaults, not a tuned search (see scripts/train_wlasl300_deep_facial_gated.py).
"""

from __future__ import annotations

import torch
from torch import nn

from src.models.attention import AttentionPooling
from src.models.face_encoder import RAW_FACE_DIM, FaceEncoder
from src.models.gated_fusion import GatedMultimodalUnit

HAND_POSE_DIM = 164


class HandPoseEncoder(nn.Module):
    """Same projection -> BiLSTM -> attention-pooling trunk as
    BaselineHandPoseModel, stopping at the pooled embedding (no classifier
    head) so it can feed the gated fusion instead."""

    def __init__(
        self,
        input_dim: int = HAND_POSE_DIM,
        hidden_dim: int = 128,
        lstm_layers: int = 1,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.attention_pool = AttentionPooling(hidden_dim * 2)
        self.embedding_dim = hidden_dim * 2

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(features)
        lstm_out, _ = self.lstm(x)
        return self.attention_pool(lstm_out, mask)


class DeepFacialGatedModel(nn.Module):
    def __init__(
        self,
        raw_face_dim: int = RAW_FACE_DIM,
        hand_pose_dim: int = HAND_POSE_DIM,
        face_proj_dim: int = 128,
        face_lstm_hidden_dim: int = 64,
        hand_pose_hidden_dim: int = 128,
        fused_dim: int = 128,
        num_classes: int = 100,
        dropout: float = 0.3,
        face_slice: slice | None = None,
        hand_pose_slice: slice | None = None,
    ) -> None:
        super().__init__()
        self.face_slice = face_slice if face_slice is not None else slice(0, raw_face_dim)
        self.hand_pose_slice = (
            hand_pose_slice if hand_pose_slice is not None else slice(raw_face_dim, raw_face_dim + hand_pose_dim)
        )

        self.face_encoder = FaceEncoder(
            input_dim=raw_face_dim,
            proj_dim=face_proj_dim,
            lstm_hidden_dim=face_lstm_hidden_dim,
            dropout=dropout,
        )
        self.hand_pose_encoder = HandPoseEncoder(
            input_dim=hand_pose_dim, hidden_dim=hand_pose_hidden_dim, dropout=dropout
        )
        self.fusion = GatedMultimodalUnit(
            face_dim=self.face_encoder.embedding_dim,
            hand_pose_dim=self.hand_pose_encoder.embedding_dim,
            fused_dim=fused_dim,
        )
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, num_classes),
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """features: (batch, time, raw_face_dim + hand_pose_dim). mask:
        (batch, time) bool. Returns class logits (batch, num_classes)."""
        raw_face = features[..., self.face_slice]
        hand_pose = features[..., self.hand_pose_slice]
        face_embedding = self.face_encoder(raw_face, mask)
        hand_pose_embedding = self.hand_pose_encoder(hand_pose, mask)
        fused = self.fusion(face_embedding, hand_pose_embedding)
        return self.classifier(fused)

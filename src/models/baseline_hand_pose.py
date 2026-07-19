"""Model 1 (baseline): BiLSTM sequence encoder over hand+pose features only.

Input: (batch, time, 164) = 132 hand + 32 pose features (already sliced from
the 184-dim fused vector via config.MULTIMODAL_HAND_POSE_SLICE by the
caller - this module has no knowledge of the face features).

Architecture: input projection -> BiLSTM -> attention pooling -> FC
classifier. Hidden sizes mirror the hand+pose branch of
MultimodalFaceHandPoseModel so the two models differ only by the presence of
the face branch and fusion layer, keeping the comparison controlled.
"""

from __future__ import annotations

import torch
from torch import nn

from src.models.attention import AttentionPooling

HAND_POSE_FEATURE_DIM = 164


class BaselineHandPoseModel(nn.Module):
    def __init__(
        self,
        input_dim: int = HAND_POSE_FEATURE_DIM,
        hidden_dim: int = 128,
        lstm_layers: int = 1,
        num_classes: int = 100,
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
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """features: (batch, time, input_dim). mask: (batch, time) bool.
        Returns class logits (batch, num_classes)."""
        x = self.input_proj(features)
        lstm_out, _ = self.lstm(x)
        context = self.attention_pool(lstm_out, mask)
        return self.classifier(context)

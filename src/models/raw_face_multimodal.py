"""Raw facial landmark ablation model: BiLSTM sequence encoder over the raw,
un-engineered MediaPipe face mesh (478 landmarks x XYZ = 1434 features/frame).

Tests whether gloss information exists in the raw landmark stream but was
lost during the 20-dim engineered feature step (src/face_features.py) -
compare against src/models/face_only.py (20-dim engineered face input).

Architecture mirrors FaceOnlyModel/BaselineHandPoseModel exactly (same
hidden_dim, same BiLSTM/attention/classifier), differing only in input_dim,
so the ablation isolates the effect of the raw-vs-engineered representation
rather than a change in model capacity.
"""

from __future__ import annotations

import torch
from torch import nn

from src.models.attention import AttentionPooling

RAW_FACE_FEATURE_DIM = 478 * 3  # 1434


class RawFaceModel(nn.Module):
    def __init__(
        self,
        input_dim: int = RAW_FACE_FEATURE_DIM,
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

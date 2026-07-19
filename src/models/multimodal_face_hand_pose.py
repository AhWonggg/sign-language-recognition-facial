"""Model 2 (proposed): face + hand+pose multimodal fusion BiLSTM.

Input: (batch, time, 184) fused feature vectors, column order
face[0:20] + hand+pose[20:184] (config.MULTIMODAL_FACE_SLICE /
config.MULTIMODAL_HAND_POSE_SLICE by default - overridable via face_slice/
hand_pose_slice, see below).

Architecture: separate face and hand+pose branches -> concat fusion layer ->
BiLSTM -> attention pooling -> FC classifier. The BiLSTM, attention pool and
classifier are identical in shape to BaselineHandPoseModel, and the
hand+pose branch mirrors the baseline's input projection, so the only
architectural difference between the two models is the added face branch and
fusion layer - keeping the comparison controlled.

face_dim/hand_pose_dim and face_slice/hand_pose_slice are constructor
parameters (not hardcoded to the 184-dim WLASL100 layout) so this same class
can be reused for WLASL300's raw-facial ablation (raw_face[0:1434] +
hand+pose[1434:1598], config.WLASL300_RAW_FACE_SLICE /
WLASL300_RAW_HAND_POSE_SLICE) without duplicating the module - only the face
branch's input width and capacity change, exactly the isolated variable that
ablation is meant to test. Defaults are unchanged from the original 184-dim
WLASL100 usage.
"""

from __future__ import annotations

import torch
from torch import nn

from src import config
from src.models.attention import AttentionPooling

FACE_FEATURE_DIM = 20
HAND_POSE_FEATURE_DIM = 164


class MultimodalFaceHandPoseModel(nn.Module):
    def __init__(
        self,
        face_dim: int = FACE_FEATURE_DIM,
        hand_pose_dim: int = HAND_POSE_FEATURE_DIM,
        face_hidden_dim: int = 32,
        hand_pose_hidden_dim: int = 128,
        fusion_dim: int = 128,
        lstm_hidden_dim: int = 128,
        lstm_layers: int = 1,
        num_classes: int = 100,
        dropout: float = 0.3,
        face_slice: slice = config.MULTIMODAL_FACE_SLICE,
        hand_pose_slice: slice = config.MULTIMODAL_HAND_POSE_SLICE,
    ) -> None:
        super().__init__()
        self.face_slice = face_slice
        self.hand_pose_slice = hand_pose_slice
        self.face_branch = nn.Sequential(
            nn.Linear(face_dim, face_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.hand_pose_branch = nn.Sequential(
            nn.Linear(hand_pose_dim, hand_pose_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.fusion = nn.Sequential(
            nn.Linear(face_hidden_dim + hand_pose_hidden_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            input_size=fusion_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.attention_pool = AttentionPooling(lstm_hidden_dim * 2)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden_dim * 2, lstm_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden_dim, num_classes),
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """features: (batch, time, 184) fused face+hand+pose vectors.
        mask: (batch, time) bool. Returns class logits (batch, num_classes)."""
        face = features[..., self.face_slice]
        hand_pose = features[..., self.hand_pose_slice]
        fused = torch.cat([self.face_branch(face), self.hand_pose_branch(hand_pose)], dim=-1)
        x = self.fusion(fused)
        lstm_out, _ = self.lstm(x)
        context = self.attention_pool(lstm_out, mask)
        return self.classifier(context)

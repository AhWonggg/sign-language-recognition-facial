"""Gated Multimodal Unit (Arevalo et al., 2017) fusion for two modality
embeddings - here, a facial embedding and a hand+pose embedding. Replaces the
fixed concat-and-project fusion used in
src/models/multimodal_face_hand_pose.py with a per-sample *learned* gate that
decides how much each modality contributes, instead of a single linear layer
always weighting both the same way for every video."""

from __future__ import annotations

import torch
from torch import nn


class GatedMultimodalUnit(nn.Module):
    def __init__(self, face_dim: int, hand_pose_dim: int, fused_dim: int = 128) -> None:
        super().__init__()
        self.face_proj = nn.Sequential(nn.Linear(face_dim, fused_dim), nn.Tanh())
        self.hand_pose_proj = nn.Sequential(nn.Linear(hand_pose_dim, fused_dim), nn.Tanh())
        self.gate = nn.Sequential(nn.Linear(face_dim + hand_pose_dim, fused_dim), nn.Sigmoid())
        self.fused_dim = fused_dim

    def forward(self, face_embedding: torch.Tensor, hand_pose_embedding: torch.Tensor) -> torch.Tensor:
        """face_embedding: (batch, face_dim). hand_pose_embedding:
        (batch, hand_pose_dim). Returns (batch, fused_dim)."""
        h_face = self.face_proj(face_embedding)
        h_hand_pose = self.hand_pose_proj(hand_pose_embedding)
        z = self.gate(torch.cat([face_embedding, hand_pose_embedding], dim=-1))
        return z * h_face + (1.0 - z) * h_hand_pose

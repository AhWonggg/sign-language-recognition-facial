"""Masked additive attention pooling shared by every landmark Transformer,
so the hand-only vs face-inclusive comparison isolates the effect of the
input rather than differences in how time is pooled."""

from __future__ import annotations

import torch
from torch import nn


class AttentionPooling(nn.Module):
    """Reduces a (batch, time, dim) sequence to (batch, dim) via learned
    additive attention weights, ignoring padded timesteps."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.score_proj = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.Tanh(),
            nn.Linear(input_dim, 1),
        )

    def forward(self, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """sequence: (batch, time, dim) encoder outputs.
        mask: (batch, time) bool, True where the frame is real (not padding).
        Returns (batch, dim) context vectors.
        """
        scores = self.score_proj(sequence).squeeze(-1)  # (batch, time)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), sequence).squeeze(1)
        return context

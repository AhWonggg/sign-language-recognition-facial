"""Shared Transformer sequence-encoder block for the Phase 2/3 hybrid
architecture (archived architecture-selection note; docs/PROJECT_DOCUMENTATION.md §12.1): replaces the BiLSTM used in
the four earlier WLASL300 baselines with multi-head self-attention, per the
Phase 1 research finding that non-manual/grammatical facial cues are carried
by specific frames rather than smooth local transitions - self-attention can
weight any frame against any other directly, where a BiLSTM must propagate
that information step-by-step through the recurrence.
"""

from __future__ import annotations

import torch
from torch import nn

from src.models.attention import AttentionPooling


class TransformerSequenceEncoder(nn.Module):
    """input_dim-per-frame features -> linear projection + learned positional
    embedding -> nn.TransformerEncoder -> (optionally) attention-pooled
    embedding.

    Set `return_sequence=True` in forward() to get the raw (batch, time,
    d_model) encoded sequence instead of the pooled (batch, d_model)
    embedding - used by fusion variants that need per-timestep tokens
    (src/models/fusion_variants.py) rather than a single pooled vector.
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.3,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.attention_pool = AttentionPooling(d_model)
        self.embedding_dim = d_model
        self.max_len = max_len

    def encode(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """features: (batch, time, input_dim). mask: (batch, time) bool,
        True = real frame. Returns (batch, time, d_model)."""
        time_steps = features.shape[1]
        if time_steps > self.max_len:
            raise ValueError(f"sequence length {time_steps} exceeds max_len {self.max_len}")
        x = self.input_proj(features) + self.pos_embedding[:, :time_steps, :]
        key_padding_mask = ~mask  # nn.TransformerEncoder: True means "ignore this position"
        return self.encoder(x, src_key_padding_mask=key_padding_mask)

    def forward(self, features: torch.Tensor, mask: torch.Tensor, return_sequence: bool = False) -> torch.Tensor:
        encoded = self.encode(features, mask)
        if return_sequence:
            return encoded
        return self.attention_pool(encoded, mask)

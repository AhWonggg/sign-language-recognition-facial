"""Deep facial representation encoder: nose-centered + inter-eye-scaled
landmark normalization, per-frame velocity ("temporal movement") features,
then a projection -> BiLSTM temporal encoder -> attention pooling stack that
reduces a raw (batch, time, 478*3) landmark sequence to a single facial
embedding per video.

Runs on the raw, un-engineered landmark stream (not the 20-dim
src/face_features.py output) - the point of this architecture is to test
whether a learned, temporally-aware encoder recovers facial signal that a
handful of fixed formulas (eyebrow raise, EAR, mouth opening, ...) discard.
Normalization mirrors the reference points src/face_features.py already uses
(config.NOSE_TIP for centering, config.LEFT_EYE_OUTER_CORNER/
RIGHT_EYE_OUTER_CORNER for inter-eye scale) so this stays consistent with the
project's established facial-landmark conventions, just applied to the whole
478-point mesh instead of a handful of hand-picked distances.
"""

from __future__ import annotations

import torch
from torch import nn

from src import config
from src.models.attention import AttentionPooling

NUM_FACE_LANDMARKS = 478
RAW_FACE_DIM = NUM_FACE_LANDMARKS * 3  # 1434


def normalize_landmarks(flat_landmarks: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """flat_landmarks: (..., 1434), the flattened (478, 3) mesh for one frame.
    Returns nose-centered, inter-eye-distance-scaled landmarks in the same
    shape. Zero-padded frames (from Dataset padding) stay exactly zero: the
    nose tip of an all-zero frame is itself zero, so centering is a no-op,
    and dividing by `eps` instead of the (zero) inter-eye distance avoids
    inf/nan without requiring the caller to pre-mask before this layer."""
    shape = flat_landmarks.shape
    points = flat_landmarks.view(*shape[:-1], NUM_FACE_LANDMARKS, 3)

    nose = points[..., config.NOSE_TIP, :].unsqueeze(-2)
    centered = points - nose

    left_eye = points[..., config.LEFT_EYE_OUTER_CORNER, :]
    right_eye = points[..., config.RIGHT_EYE_OUTER_CORNER, :]
    inter_eye = torch.linalg.norm(left_eye - right_eye, dim=-1, keepdim=True).unsqueeze(-2)
    scaled = centered / (inter_eye + eps)

    return scaled.reshape(*shape)


def temporal_movement(normalized: torch.Tensor) -> torch.Tensor:
    """normalized: (batch, time, 1434). Returns frame-to-frame velocity in
    the same shape; the first frame's velocity is zero (no prior frame to
    difference against)."""
    velocity = torch.zeros_like(normalized)
    velocity[:, 1:, :] = normalized[:, 1:, :] - normalized[:, :-1, :]
    return velocity


class FaceEncoder(nn.Module):
    """landmark input -> projection -> temporal encoder -> facial embedding.

    Input: (batch, time, 1434) raw flattened face-mesh landmarks.
    Output: (batch, embedding_dim) pooled facial embedding, where
    embedding_dim == 2 * lstm_hidden_dim (bidirectional).
    """

    def __init__(
        self,
        input_dim: int = RAW_FACE_DIM,
        proj_dim: int = 128,
        lstm_hidden_dim: int = 64,
        lstm_layers: int = 1,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        # Position (normalized) + velocity, concatenated per frame.
        self.projection = nn.Sequential(
            nn.Linear(input_dim * 2, proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.temporal_encoder = nn.LSTM(
            input_size=proj_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.attention_pool = AttentionPooling(lstm_hidden_dim * 2)
        self.embedding_dim = lstm_hidden_dim * 2

    def forward(self, raw_landmarks: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """raw_landmarks: (batch, time, 1434). mask: (batch, time) bool.
        Returns (batch, embedding_dim) facial embeddings."""
        normalized = normalize_landmarks(raw_landmarks)
        velocity = temporal_movement(normalized)
        x = torch.cat([normalized, velocity], dim=-1)
        x = self.projection(x)
        lstm_out, _ = self.temporal_encoder(x)
        return self.attention_pool(lstm_out, mask)

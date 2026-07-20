"""Phase 5 fusion variants 3 and 4 (variants 1-2, concat and gated, already
exist as MultimodalFaceHandPoseModel / DeepFacialGatedModel):

  3. CrossModalAttentionSLRModel - face and hand+pose token sequences
     cross-attend to each other (each modality's tokens as query against the
     other's as key/value, nn.MultiheadAttention) before pooling.
  4. JointTransformerFusionSLRModel - face and hand+pose tokens are
     concatenated into one sequence (with learned modality-type embeddings)
     and encoded by a single shared Transformer, then pooled.

Both operate on the raw_face+hand+pose input
(dataset/processed/wlasl300/raw_face_hand_pose, 1598-dim) used by the deep
facial gated model, normalizing the raw face slice
(nose-centering + inter-eye scaling + per-frame velocity,
src/models/face_encoder.py) before their own Transformer branch - i.e. these
are the "Experiment 6" architecture candidates: Transformer branches (Phase
2/3) + a genuinely cross-modal fusion (Phase 5), rather than a repeat of the
earlier BiLSTM + concat/gate designs.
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


class CrossModalAttentionFusion(nn.Module):
    """face_seq: (batch, time, d_model). hand_pose_seq: (batch, time,
    d_model). Each modality attends to the other (bidirectional
    cross-attention), then both attended sequences are pooled and combined."""

    def __init__(self, d_model: int = 128, nhead: int = 4, dropout: float = 0.3, fused_dim: int = 128) -> None:
        super().__init__()
        self.face_to_hp_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.hp_to_face_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.face_pool = AttentionPooling(d_model)
        self.hp_pool = AttentionPooling(d_model)
        self.output_proj = nn.Sequential(
            nn.Linear(d_model * 2, fused_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, face_seq: torch.Tensor, hand_pose_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        key_padding_mask = ~mask
        face_attended, _ = self.face_to_hp_attn(
            query=face_seq, key=hand_pose_seq, value=hand_pose_seq, key_padding_mask=key_padding_mask
        )
        hp_attended, _ = self.hp_to_face_attn(
            query=hand_pose_seq, key=face_seq, value=face_seq, key_padding_mask=key_padding_mask
        )
        face_pooled = self.face_pool(face_attended, mask)
        hp_pooled = self.hp_pool(hp_attended, mask)
        return self.output_proj(torch.cat([face_pooled, hp_pooled], dim=-1))


class CrossModalAttentionSLRModel(nn.Module):
    def __init__(
        self,
        raw_face_dim: int = RAW_FACE_DIM,
        hand_pose_dim: int = HAND_POSE_DIM,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.3,
        fused_dim: int = 128,
        num_classes: int = 100,
        face_slice: slice | None = None,
        hand_pose_slice: slice | None = None,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        default_face_slice, default_hp_slice = _default_slices(raw_face_dim, hand_pose_dim)
        self.face_slice = face_slice if face_slice is not None else default_face_slice
        self.hand_pose_slice = hand_pose_slice if hand_pose_slice is not None else default_hp_slice

        self.face_branch = TransformerSequenceEncoder(
            input_dim=raw_face_dim * 2,  # normalized position + velocity
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
            max_len=max_len,
        )
        self.hand_pose_branch = TransformerSequenceEncoder(
            input_dim=hand_pose_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
            max_len=max_len,
        )
        self.fusion = CrossModalAttentionFusion(d_model=d_model, nhead=nhead, dropout=dropout, fused_dim=fused_dim)
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, num_classes),
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        raw_face = features[..., self.face_slice]
        hand_pose = features[..., self.hand_pose_slice]

        normalized = normalize_landmarks(raw_face)
        velocity = temporal_movement(normalized)
        face_input = torch.cat([normalized, velocity], dim=-1)

        face_seq = self.face_branch(face_input, mask, return_sequence=True)
        hp_seq = self.hand_pose_branch(hand_pose, mask, return_sequence=True)
        fused = self.fusion(face_seq, hp_seq, mask)
        return self.classifier(fused)


class SingleBranchTransformerSLRModel(nn.Module):
    """Single-modality Transformer ablation (Milestone 6 experiments A/B/C:
    hand-only, hand+pose-only, face-only), built from the same
    TransformerSequenceEncoder block the fusion models above use, so that
    accuracy differences against the pre-existing BiLSTM single-modality
    baselines (scripts/train_wlasl300_hand_only.py,
    scripts/train_wlasl300_baseline.py) isolate the architecture change
    (BiLSTM -> Transformer) from the fusion-mechanism changes tested
    elsewhere in this module.

    Set `normalize_face=True` for the face-only case to apply the same
    nose-centered/inter-eye-scaled/velocity normalization as the face branch
    of the fusion models above; leave False for hand/hand+pose input, which
    is already engineered (no raw landmark geometry to normalize)."""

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


class ConcatTransformerFusionSLRModel(nn.Module):
    """Experiments D/E: face and hand(+pose) each get their own
    TransformerSequenceEncoder branch, independently attention-pooled, then
    simply concatenated before the classifier - no cross-modal attention
    (CrossModalAttentionSLRModel) and no joint token-level fusion
    (JointTransformerFusionSLRModel). This isolates the effect of the fusion
    *mechanism*: same two Transformer branches as the joint-fusion winner,
    but combined the same naive way as the pre-existing BiLSTM concat
    baseline (MultimodalFaceHandPoseModel) - so Exp D/E vs Exp F (BiLSTM
    concat) measures the architecture swap alone, and Exp D/E vs Exp H
    (joint fusion) measures the fusion mechanism alone."""

    def __init__(
        self,
        raw_face_dim: int = RAW_FACE_DIM,
        hand_pose_dim: int = HAND_POSE_DIM,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 2,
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

        self.face_branch = TransformerSequenceEncoder(
            input_dim=raw_face_dim * 2,  # normalized position + velocity
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
            max_len=max_len,
        )
        self.hand_pose_branch = TransformerSequenceEncoder(
            input_dim=hand_pose_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
            max_len=max_len,
        )
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        raw_face = features[..., self.face_slice]
        hand_pose = features[..., self.hand_pose_slice]

        normalized = normalize_landmarks(raw_face)
        velocity = temporal_movement(normalized)
        face_input = torch.cat([normalized, velocity], dim=-1)

        face_pooled = self.face_branch(face_input, mask, return_sequence=False)
        hp_pooled = self.hand_pose_branch(hand_pose, mask, return_sequence=False)
        fused = torch.cat([face_pooled, hp_pooled], dim=-1)
        return self.classifier(fused)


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

# Phase 2 — Architecture Selection

## Option A: Skeleton-based (hand+pose+face landmarks)

**Input available today:** engineered face(20)/hand(132)/pose(32), raw face
landmarks(478x3), all already extracted for all 1,551 WLASL300 videos, split,
and validated (zero signer leakage, zero NaN/Inf -
`reports/preprocessing/wlasl300_dataset_validation_summary.txt`).

**Advantages:** zero additional extraction cost, matches the WLASL paper's
own finding that pose-based models are competitive with appearance-based
ones on this exact dataset, cheap enough to iterate many times on CPU.

**Disadvantage:** loses whatever signal isn't captured by MediaPipe's 478
face-mesh / 21-hand / 33-pose landmark detectors (e.g. skin texture,
fine wrinkling) - though the facial-features-importance research (Phase 1)
suggests landmark-derived geometry captures most of what matters (mouth,
eyebrows, head pose).

## Option B: RGB video-based (I3D / ViViT / TimeSformer / Video Swin)

**Input available today:** the original 1,551 `dataset/videos/*.mp4` files
exist, so this is technically possible.

**Advantages:** learns its own features, no dependence on MediaPipe's
detection quality (36/1551 videos already have flagged/failed face
detection - `ok_face_flagged` in the extraction log).

**Disadvantages, decisive here:**
1. No GPU in this environment (`torch.cuda.is_available() == False`,
   `torch==2.13.0+cpu`) - a 3D-CNN or video transformer forward+backward
   pass over even short clips is minutes-per-batch on CPU, making a real
   training run impractical within this task.
2. These architectures need large-scale video pretraining (Kinetics-400+)
   to be competitive; fine-tuning from scratch on ~1,043 training clips
   over 296 classes (~3.5 samples/class) would overfit far worse than the
   already-overfitting BiLSTM baselines.
3. WLASL's own paper (Phase 1) found pose-based methods **match** I3D
   appearance-based accuracy on this dataset - so Option B's main
   theoretical advantage doesn't clearly hold here anyway.

**Verdict: rejected**, but documented as future work if GPU access and a
Kinetics-pretrained checkpoint become available (see final report,
Limitations).

## Option C: Hybrid multimodal (hand/pose encoder + deep facial encoder + cross-modal fusion)

Combines Option A's practicality with the two-stream manual/non-manual
literature finding (Phase 1, Scientific Reports 2025 two-stream paper) that
**separately encoding then fusing** manual and non-manual streams
outperforms a single flat concatenation. This is also directly buildable on
top of the WLASL300 assets already validated in this repo (no new
extraction, no dataset modification).

## Decision

**Option C is selected.** Rationale, weighted against the stated criteria:

| Criterion | A (skeleton) | B (RGB video) | C (hybrid, selected) |
|---|---|---|---|
| Expected accuracy on this dataset | Matches WLASL paper's pose baseline | Theoretically higher, but data-starved here | Best of A, plus fusion literature shows a further gain over naive concat |
| Research relevance | Standard, well-supported | Standard but mismatched to our compute | Directly follows Phase 1's closest-matching paper |
| Implementation feasibility (CPU-only, ~1 session) | High | Very low | High (built from A's inputs) |
| Compatible with current dataset/pipeline | Yes, no new extraction | Requires new video-decoding pipeline | Yes, reuses `dataset/processed/wlasl300/*` as-is |

**Concretely, Option C is implemented as:**
- **Hand+Pose branch:** Transformer sequence encoder (multi-head
  self-attention over time) replacing the BiLSTM used in the four prior
  baselines - self-attention is a better match for the "grammatical timing"
  literature finding (Phase 1) that specific frames, not smooth local
  transitions, carry the discriminative signal.
- **Facial branch:** the existing `src/models/face_encoder.py`
  (nose-centered + inter-eye-scaled normalization + per-frame velocity),
  upgraded from BiLSTM to the same Transformer block for architectural
  consistency and a fair fusion comparison.
- **Fusion:** cross-modal attention (face queries attend to hand+pose
  keys/values and vice versa) and a joint-sequence Transformer fusion are
  both implemented and compared against the two fusion methods already
  built (concat, gated) - four fusion strategies total, per Phase 5.
- **Graph convolution (ST-GCN) was not implemented**, despite being the
  closest architectural match in the literature review: our engineered
  hand(132)/pose(32) features are already-aggregated per-frame vectors
  (distances, angles, velocities), not raw per-joint (x,y,z) coordinate
  sequences, so there is no explicit joint graph to convolve over without
  re-deriving it from the raw landmark files. This is recorded as a
  documented limitation/future-work item rather than silently skipped.

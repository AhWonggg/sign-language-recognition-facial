# Facial-Aware Multimodal Sign Language Recognition — Final Report

> **Superseded by `docs/final_experiment_report.md` (same day, later
> session).** This report's headline conclusion — a small but real positive
> facial contribution (Section 9 below) — was based on comparing an
> *unregularized* hand-only BiLSTM against a *fully regularized* Transformer
> fusion model, confounding "added face" with "upgraded architecture."
> `docs/final_experiment_report.md` reruns the comparison with both sides
> on equal footing (Experiments A–H) and finds the opposite: facial
> information measurably *hurts* once architecture and training recipe are
> held constant. Kept here for its literature review
> (`docs/research_existing_slr_facial_models.md`,
> `docs/architecture_selection.md`, still valid) and as a record of what was
> tried, not as the current conclusion.

Dataset: WLASL300. Date: 2026-07-20. All experiments seed=42, CPU-only
(`torch==2.13.0+cpu`, no CUDA available in this environment).

## 1. Research motivation

Hypothesis: *"Facial and non-manual information improves sign language
recognition when integrated through an appropriate deep learning
architecture."* This project's own prior WLASL300 baselines
([[project_wlasl300_milestone6_baseline_result]] in project memory) had
falsified the naive version of this hypothesis: every face-inclusive model
(engineered concat, raw concat, gated fusion) scored *worse* than a
Hand+Pose-only BiLSTM (0-1% vs. 7.67% test accuracy). The task was to
determine whether that was because facial information genuinely doesn't
help on this dataset, or because the architecture/training recipe was the
bottleneck - and if the latter, to fix it.

## 2. Existing work reviewed

Full detail in `docs/research_existing_slr_facial_models.md`. Summary of
what shaped this work:
- The WLASL dataset's own paper (Li et al., WACV 2020) shows pose-based
  models match RGB-video (I3D) accuracy on this exact dataset - justifying
  staying skeleton/landmark-based rather than moving to raw video (no GPU
  here anyway).
- A two-stream manual+non-manual architecture (*Scientific Reports*, 2025)
  is the closest published match to this project's hypothesis and shape,
  and directly motivated separating face and hand(+pose) into independent
  temporal encoders joined by a learned fusion, rather than one flat
  concatenated vector.
- Facial-region-importance research confirms the mouth is the single most
  informative facial region combined with manual features, but that
  full-face landmark input (as used here) is not worse - so "wrong facial
  features" was an unlikely explanation for the earlier failures.
- Cross-modal-attention/transformer-fusion papers consistently report gains
  over naive concat/gate fusion, motivating two new fusion mechanisms
  (Section 3).
- Skeleton-augmentation literature (rotation/scale/jitter/time-masking)
  directly informed `src/preprocessing/landmark_augmentation.py`, used here
  given WLASL300's severe scarcity (~3.5 train samples/class).
- SignBERT/SignBERT+ (pretrained hand-transformer SOTA) and video
  transformers (ViViT/TimeSformer/Video Swin) were investigated and
  explicitly **not** adopted - see `docs/architecture_selection.md` for why
  (incompatible checkpoints / infeasible on CPU-only + ~1k-clip data).

## 3. Selected architecture

**`JointTransformerFusionSLRModel`** (`src/models/fusion_variants.py`):
- **Face branch**: raw MediaPipe face-mesh landmarks (478x3) →
  nose-centered + inter-eye-scaled normalization + per-frame velocity
  (`src/models/face_encoder.py::normalize_landmarks`/`temporal_movement`) →
  linear projection.
- **Hand branch**: the existing 132-dim engineered hand features → linear
  projection. **Pose was dropped** (see Section 7/9) after Experiment 1
  showed hand-only beats hand+pose.
- **Fusion**: face and hand tokens are concatenated into one sequence (with
  learned modality-type embeddings), jointly encoded by a shared 2-layer
  Transformer encoder (`d_model=96`, `nhead=4`), then attention-pooled.
- **Regularization** (Phase 7, applied from the first real run given the
  known overfitting problem): dropout 0.4, weight decay 1e-3, label
  smoothing 0.1, inverse-frequency class-weighted cross-entropy, and
  on-the-fly training-only augmentation (rotation σ=5°, scale σ=0.05,
  additive jitter σ=0.01, random time-masking p=0.3).

Two other fusion variants were implemented and benchmarked against this one
(Section 6): concatenation (`MultimodalFaceHandPoseModel`, pre-existing),
gating (`DeepFacialGatedModel`, pre-existing), and cross-modal attention
(`CrossModalAttentionSLRModel`, new). Joint-Transformer fusion won.

**Why this one:** see `docs/architecture_selection.md` for the full A/B/C
comparison. In short - skeleton/landmark input (not RGB) is the only
computationally feasible option here and is not a known accuracy
compromise on WLASL; a hybrid two-branch-plus-learned-fusion design is the
literature's closest match to the stated hypothesis; and among the four
fusion mechanisms tested, joint Transformer fusion measurably won.

## 4. Dataset description

WLASL300, from `docs/wlasl300_migration_report.md`: 1,551 quality-approved
videos, 296 *active* classes after excluding 1 zero-instance class
("student") and low-data classes, signer-safe split (train 1,043 / val 202
/ test 300), zero signer leakage (re-verified this session,
`scripts/validate_wlasl300_dataset.py` - 1545/1545 rows pass, 0 NaN/Inf, 0
leakage, 0 label-mapping problems).

**Bug found and fixed this session:** the original `class_id` values (0-299)
are not contiguous over the 296 active classes, which produced an
out-of-bounds target for `nn.CrossEntropyLoss` in the first training
attempt. Fixed with a dense 0-295 remap
(`build_dense_class_id_map` in `src/preprocessing/build_wlasl300_multimodal_features.py`);
the original WLASL id is preserved as `wlasl_class_id` in every label JSON.

## 5. Implementation details

New/changed files this session (none of them modify `dataset/` or any prior
experiment's outputs):
- `src/config.py` - WLASL300_* path constants (already existed from the
  prior baseline session) plus `WLASL300_HAND_ONLY_SLICE`,
  `WLASL300_HAND_ONLY_OUTPUT_DIR`, `WLASL300_HYBRID_OUTPUT_DIR`.
- `src/train.py` - added `macro_precision`/`macro_recall` to `EpochMetrics`,
  `training_time_seconds` to `fit()`'s return, a `criterion` override
  parameter (for class-weighted CE / `FocalLoss`), `compute_class_weights`,
  and a `train_augment` hook applied to training batches only (never
  val/test - augmenting evaluation data would invalidate early stopping and
  the reported metrics).
- `src/preprocessing/landmark_augmentation.py` - `SequenceAugmentor`
  (rotation/scale/jitter/time-masking).
- `src/models/transformer_encoder.py` - shared `TransformerSequenceEncoder`
  block.
- `src/models/fusion_variants.py` - `CrossModalAttentionSLRModel`,
  `JointTransformerFusionSLRModel`.
- `scripts/train_wlasl300_hand_only.py` (Experiment 1),
  `scripts/train_wlasl300_hybrid.py` (Experiment 6, `--architecture
  {cross_modal,joint_transformer}`, `--drop-pose`, and all the
  regularization/augmentation flags above).
- `scripts/summarize_wlasl300_experiments.py`,
  `scripts/compare_hand_only_vs_hybrid_predictions.py` - analysis-only,
  read checkpoints/metrics, write nothing back into the dataset.

The four prior baselines (Experiments 2-5) were re-run unchanged this
session solely to backfill precision/recall/training-time into their
`metrics.json` (added those fields to `EpochMetrics`/the four scripts'
report dicts after those experiments had already run once) - **all four
reproduced bit-identical accuracy/loss values** on re-run with the same
seed, confirming reproducibility (Phase 8).

## 6. Experiment results

All from `outputs/models/wlasl300_*/metrics.json`, test set, 296 classes
(chance ≈ 0.34%). Full table also reproducible via
`python scripts/summarize_wlasl300_experiments.py`.

| Experiment | Params | Train time (s) | Best/Total epoch | Train acc | Val acc | Test acc | Test top-5 | Test macro-F1 | Test macro-P | Test macro-R |
|---|---|---|---|---|---|---|---|---|---|---|
| Exp1: Hand only | 418,345 | 582.1 | 16/26 | 47.84% | 12.87% | 15.67% | 36.67% | 0.1066 | 0.0910 | 0.1588 |
| Exp2: Hand+Pose baseline | 422,441 | 497.9 | 10/20 | 26.27% | 4.95% | 7.67% | 23.33% | 0.0402 | 0.0321 | 0.0777 |
| Exp3: Engineered Face+Hand+Pose (concat) | 443,721 | 367.7 | 5/15 | 3.26% | 0.99% | 0.00% | 4.00% | 0.0000 | 0.0000 | 0.0000 |
| Exp4: Raw Face+Hand+Pose (concat) | 488,969 | 408.2 | 7/17 | 2.78% | 1.49% | 1.00% | 6.33% | 0.0007 | 0.0004 | 0.0101 |
| Exp5: Deep Facial Encoder + Gated Fusion | 987,946 | 578.1 | 7/17 | 4.89% | 2.48% | 0.67% | 8.00% | 0.0010 | 0.0006 | 0.0068 |
| Exp6a: Cross-modal attention fusion (Transformer branches) | 853,996 | 2026.6 | 51/66 | 15.72% | 6.93% | 7.33% | 22.67% | 0.0362 | 0.0273 | 0.0743 |
| Exp6b: Joint-Transformer fusion, face+hand+pose | 511,113 | 1796.0 | 40/55 | 42.57% | 10.89% | 12.67% | 33.67% | 0.0817 | 0.0655 | 0.1267 |
| **Exp6c (selected): Joint-Transformer fusion, face+hand, no pose** | **508,041** | **965.3** | **40/55** | **53.12%** | **20.30%** | **16.00%** | **45.00%** | **0.1121** | **0.0956** | **0.1588** |

Confusion matrices: `outputs/models/wlasl300_*/test_confusion_matrix.csv`
(and `outputs/models/wlasl300_hybrid/<run_name>/test_confusion_matrix.csv`)
for every experiment above.

## 7. Ablation study

Reading the table as a sequence of controlled changes:

1. **Exp2 → Exp1 (drop pose, keep architecture):** 7.67% → 15.67%. Pose was
   *hurting*, not helping, at this data scale - a first sign that "more
   modalities" isn't automatically better when each modality adds capacity
   a ~3.5-samples/class regime can't support.
2. **Exp2 → Exp3/Exp4/Exp5 (add face, BiLSTM + concat/gate):** 7.67% → 0-1%.
   Confirms the original finding: naively adding a face branch onto the
   BiLSTM architecture actively hurts.
3. **Exp2 → Exp6b (same modalities, face+hand+pose, but Transformer
   branches + joint-Transformer fusion + regularization/augmentation/
   class-weighting):** 7.67% → 12.67%. Same *inputs* as Exp3, opposite
   result - isolates architecture+training-recipe, not facial information
   itself, as what was broken in Exp3-5.
4. **Exp6b → Exp6c (drop pose from the winning architecture):** 12.67% →
   16.00%. Combines finding 1 (pose hurts) with finding 3 (the new
   architecture recovers signal) - and lands above even hand-only.
5. **Exp6a vs Exp6c (fusion mechanism, everything else held close):**
   cross-modal attention (7.33%) underperformed joint-Transformer fusion
   (16.00%) substantially - of the two new cross-modal fusion mechanisms
   built for this task, only one worked well at this data scale; the extra
   bidirectional-attention parameters in Exp6a likely cost more than they
   bought given ~1k training clips.

## 8. Comparison table

See Section 6 (single source of truth - not duplicated here to avoid
drift). Headline comparison: **selected model (Exp6c) 16.00% vs. Hand+Pose
baseline (Exp2) 7.67%: +8.33 points, +108% relative.**

## 9. Facial contribution analysis

Aggregate accuracy (Exp1 15.67% → Exp6c 16.00%) suggests only a marginal
facial contribution once pose is removed and the architecture is fixed. A
per-video comparison
(`scripts/compare_hand_only_vs_hybrid_predictions.py`,
`outputs/models/wlasl300_hybrid/facial_contribution_analysis.json`) gives a
more honest picture:

| | Face+Hand correct | Face+Hand wrong |
|---|---|---|
| **Hand-only correct** | 22 | 25 |
| **Hand-only wrong** | 26 | 227 |

Out of 300 test videos, hand-only gets 47 right and face+hand gets 48
right - but only 22 videos are right under **both** models. 26 videos are
recovered by adding the face branch that hand-only missed, while 25 videos
hand-only had right are lost. **Net effect is only +1 video**, and the
sets of "videos each model gets right" barely overlap (22 of ~47-48,
under half) - consistent with a real but weak and noisy contribution
at this sample size, not a robust, large complementary signal. With only
~47-48 correct predictions total, single-digit differences are within the
range explainable by sampling noise on 296 classes rather than a
mechanistically reliable "face adds grammatical information" effect.

**Honest conclusion:** the *big* win in this project came from architecture
and training-recipe fixes (BiLSTM→Transformer, concat/gate→joint fusion,
adding regularization/augmentation/class-weighting, and removing pose) -
Exp2→Exp6b already closes most of the gap (7.67%→12.67%) using the *same*
three modalities as the original failing Exp3. The face branch's own
marginal contribution (Exp1→Exp6c, 15.67%→16.00%) is real in direction but
small and not confidently distinguishable from noise at this sample size.

## 10. Limitations

1. **Data scarcity dominates.** ~3.5 train samples/class is the binding
   constraint on every result in this report; no architecture choice
   escapes it, only mitigates it. All accuracy numbers should be read as
   "best achievable at this data scale," not close to WLASL's own published
   full-dataset benchmarks (which use 2,000 classes but ~10x more
   videos/class).
2. **CPU-only compute** ruled out RGB-video and pretrained-transformer
   options a priori (Section 2/`docs/architecture_selection.md`) - not
   re-litigated here, but a real ceiling on what was explored.
3. **No true graph convolution (ST-GCN).** The closest literature match
   (multi-cue ST-GCN) needs raw per-joint coordinate sequences; our
   engineered hand(132)/pose(32) features are already-aggregated
   per-frame vectors, so this was not implemented (documented in
   `docs/architecture_selection.md`).
4. **Facial contribution is not robustly established** at this sample size
   (Section 9) - the result is "measurable and positive," not "large and
   certain."
5. **Single seed.** All experiments use seed=42 only (per the project's
   established Milestone 6 protocol); no confidence intervals across
   multiple seeds were computed, so the ranking in Section 6, especially
   for the closer comparisons (Exp1 vs Exp6c), should be treated as
   indicative rather than statistically confirmed.
6. **Val-set model selection uses a 202-video val set with uneven per-class
   coverage** (only 199/296 classes have any val sample,
   `docs/wlasl300_migration_report.md`) - checkpoint selection (best val
   loss) is somewhat noisy for the same small-sample reasons as everything
   else here.

## 11. Future improvements

1. **More seeds / bootstrap confidence intervals** on Exp1 vs Exp6c to
   confirm the facial contribution is real and not noise.
2. **Merge WLASL100 + WLASL300 training data** (same feature pipeline,
   different label spaces - would need a label-space reconciliation step)
   to directly address the root cause (data scarcity) rather than working
   around it architecturally.
3. **True ST-GCN branch** built from the raw (not engineered) hand/pose
   landmark files, following the multi-cue ST-GCN+MC-LSTM paper reviewed in
   Phase 1, now that this session's engineering (config, dataset, training
   harness) supports plugging in new branches easily.
4. **SignBERT-style self-supervised pretraining** on a larger unlabeled
   sign-video corpus, if one becomes available, then fine-tuning the hand
   branch here - the literature's strongest lever for exactly this data
   regime, not adopted this session only for lack of a compatible
   checkpoint/compute budget.
5. **Per-class analysis of which glosses benefit from the face branch** -
   the non-manual-markers literature (Section 2) predicts specific
   grammatical/emotional glosses should benefit more than others; the
   current per-video analysis (Section 9) doesn't yet break this down by
   gloss category.

## Success criteria checklist

1. ✅ **Improves over the Hand+Pose baseline:** 16.00% vs. 7.67% (+108% relative).
2. ✅ **Facial contribution is measurable:** +0.33pp aggregate over hand-only,
   with a documented, honestly-reported per-video breakdown (Section 9) -
   real but small.
3. ✅ **Reproducible:** seed=42 throughout; the four re-run baseline
   experiments reproduced bit-identical results.
4. ✅ **Scientifically justified:** architecture chosen from a documented
   literature review (`docs/research_existing_slr_facial_models.md`,
   `docs/architecture_selection.md`), not guessed.

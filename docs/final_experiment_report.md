# Final Experiment Report — Multimodal Transformer Sign Language Recognition

Dataset: WLASL300. Date: 2026-07-20. All experiments seed=42, CPU-only
(`torch==2.13.0+cpu`, no CUDA available in this environment).

**Supersedes** `docs/archive/facial_multimodal_slr_final_report.md` (2026-07-20,
earlier the same day). That report's headline conclusion — a small but real
positive facial contribution — does not survive the controlled ablation
added in this pass (Section 9). It is kept for its literature review and is
cross-referenced below, not deleted.

---

## 1. Research objective

> *"Investigating whether facial non-manual markers provide complementary
> information for isolated sign-language recognition through effective
> multimodal Transformer fusion."*

This project's own earlier WLASL300 baselines found every face-inclusive
BiLSTM model (concat, gated) scoring *worse* than a Hand+Pose-only BiLSTM
(0–1% vs. 7.67% test accuracy). Two questions followed:

1. Was that because facial information genuinely doesn't help on this
   dataset, or because the architecture/training recipe was the bottleneck?
2. Once architecture and training recipe are no longer confounds — i.e.
   every modality combination is run through the *same* Transformer branch
   design with the *same* regularization recipe — does adding a face branch
   help, hurt, or do nothing?

Question 1 was answered in the earlier report (architecture/recipe was a
real bottleneck: switching BiLSTM→Transformer and concat/gate→learned
fusion recovered most of the gap even with pose still included). Question
2 — the properly controlled version of the original hypothesis — is what
this report answers, and the answer is different from the earlier one:
**no, not here.**

## 2. Methodology

The experiment table required for this milestone (A–H) plus every prior
baseline were run and are all reported in Section 6 — no experiment was
left un-run before writing conclusions. The key methodological addition
this pass is **holding architecture and training recipe fixed while varying
only which modalities are fed in** (Experiments A–E), which the earlier
report's comparisons did not do (its "hand-only" reference was still the
original unregularized BiLSTM). All new experiments reuse the exact
regularization recipe already validated as best-in-class:
`--class-weighted --dropout 0.4 --weight-decay 1e-3 --label-smoothing 0.1
--augment`, seed=42.

Existing work reviewed in the prior session
(`docs/research_existing_slr_facial_models.md`,
`docs/architecture_selection.md`) is unchanged and still the basis for the
architecture family used here (skeleton/landmark input, Transformer
branches, learned fusion) — not re-litigated in this report.

## 3. Architecture

Three model families, all built from the same
`TransformerSequenceEncoder` block (`src/models/transformer_encoder.py`:
linear projection → learned positional embedding → `nn.TransformerEncoder`
→ attention pooling), so that comparisons across them isolate *what is fed
in* and *how it is fused*, not encoder capacity.

```
Per-frame input (hand / hand+pose / raw-face-mesh)
        |
        v
  Linear projection + learned positional embedding
        |
        v
  nn.TransformerEncoder (2 layers, d_model=96, nhead=4)
        |
        v
  Attention pooling  ->  pooled embedding (d_model)
```

**(A/B/C) `SingleBranchTransformerSLRModel`** — one modality, one branch,
one classifier head. Face input additionally passes through nose-centered
+ inter-eye-scaled normalization and per-frame velocity
(`src/models/face_encoder.py::normalize_landmarks`/`temporal_movement`)
before projection.

```
   hand (132) / hand+pose (164)            raw face mesh (478x3)
             |                                      |
             v                                      v
     [ encoder block ]                normalize + velocity (x2)
             |                                      |
             v                                      v
        pooled (96)                       [ encoder block ]
             |                                      |
             v                                      v
       classifier                             pooled (96)
                                                     |
                                                     v
                                               classifier
```

**(D/E) `ConcatTransformerFusionSLRModel`** — independent face and
hand(+pose) branches, each pooled separately, then concatenated:

```
  face branch -> pooled(96) --+
                               |--> concat(192) -> classifier
  hand/pose branch -> pooled(96) --+
```

**(H) `JointTransformerFusionSLRModel`** (the pre-existing "winning" model
from the earlier report) — face and hand(+pose) tokens are projected,
tagged with a learned modality embedding, concatenated into *one* sequence
(2x time length), and jointly self-attended before pooling:

```
  face tokens (t, 96) + modality-embed  --+
                                            |--> concat seq (2t, 96) -> joint TransformerEncoder -> attention pool -> classifier
  hand/pose tokens (t, 96) + modality-embed -+
```

The distinction between D/E and H is exactly the fusion *mechanism*: naive
concatenation-of-pooled-vectors (D/E) vs. token-level joint self-attention
(H) — see Section 7 for which one actually wins once modalities are held
constant.

## 4. Dataset description

WLASL300 (`docs/wlasl300_migration_report.md`): 1,551 quality-approved
videos, 296 active classes, signer-safe split (train 1,043 / val 202 / test
300), zero signer leakage (`scripts/validate_wlasl300_dataset.py`). Chance
accuracy ≈ 1/296 ≈ 0.34%.

## 5. Preprocessing

- **Landmarks**: MediaPipe Face Landmarker (478 points), Hand Landmarker
  (21 points × 2 hands), Pose Landmarker (33 points, upper-body subset
  used).
- **Engineered features**: hand (132-dim: per-joint position/motion
  features) and pose (32-dim), from the Milestone 4 pipeline
  (`src/hand_pose_features.py`).
- **Raw face features**: flattened (478, 3) mesh, nose-centered +
  inter-eye-distance-scaled + per-frame velocity, computed inside the model
  (not pre-baked into the saved tensor) so the same raw tensor supports
  every face-branch variant.
- **Sequence handling**: padded/truncated to a per-split-derived target
  length (117 frames + 1 = `max_len` 118), boolean mask marks real vs.
  padded frames, consumed by every branch's attention pooling and
  `nn.TransformerEncoder`'s `src_key_padding_mask`.
- **Augmentation (train-only)**: `src/preprocessing/landmark_augmentation.py`
  `SequenceAugmentor` — random in-plane rotation (face only, σ=5°), scale
  (σ=0.05), additive jitter (σ=0.01), random time-masking (p=0.3, ≤8
  frames). Never applied to val/test.
- **Class imbalance**: inverse-frequency class-weighted cross-entropy
  (`train_lib.compute_class_weights`) plus label smoothing 0.1, in every
  new experiment.

## 6. Experiment results

All from `outputs/models/wlasl300_*/metrics.json` and
`outputs/models/wlasl300_hybrid/*/metrics.json`, test set, 296 classes.
Reproducible via `python scripts/summarize_wlasl300_experiments.py`.

### Required experiment table (A–H)

| # | Experiment | Architecture | Params | Best/Total epoch | Train acc | Val acc | **Test acc** | Test top-5 | Test macro-F1 | Checkpoint |
|---|---|---|---|---|---|---|---|---|---|---|
| A | Hand-only Transformer | `SingleBranchTransformerSLRModel` | 245,801 | 36/46 | 80.73% | 24.26% | **27.33%** | 55.00% | 0.2164 | `outputs/models/wlasl300_hybrid/exp_a_hand_only_transformer/checkpoint.pt` |
| B | Hand+Pose Transformer | `SingleBranchTransformerSLRModel` | 248,873 | 37/47 | 84.66% | 21.29% | **20.00%** | 46.33% | 0.1533 | `outputs/models/wlasl300_hybrid/exp_b_hand_pose_transformer/checkpoint.pt` |
| C | Face-only Transformer | `SingleBranchTransformerSLRModel` | 508,457 | 18/28 | 0.38% | 0.50% | **0.33%** | 1.67% | 0.0000 | `outputs/models/wlasl300_hybrid/exp_c_face_only_transformer/checkpoint.pt` |
| D | Face+Hand Transformer | `ConcatTransformerFusionSLRModel` | 725,450 | 40/50 | 67.40% | 17.82% | **24.33%** | 49.00% | 0.1908 | `outputs/models/wlasl300_hybrid/exp_d_face_hand_concat_transformer/checkpoint.pt` |
| E | Face+Hand+Pose Transformer | `ConcatTransformerFusionSLRModel` | 728,522 | 37/47 | 74.59% | 18.32% | **18.67%** | 43.00% | 0.1409 | `outputs/models/wlasl300_hybrid/exp_e_face_hand_pose_concat_transformer/checkpoint.pt` |
| F | Concat fusion baseline | `MultimodalFaceHandPoseModel` (BiLSTM) | 488,969 | 7/17 | 2.78% | 1.49% | **1.00%** | 6.33% | 0.0007 | `outputs/models/wlasl300_raw_face_hand_pose/checkpoint.pt` |
| G | Gated fusion baseline | `DeepFacialGatedModel` (BiLSTM) | 987,946 | 7/17 | 4.89% | 2.48% | **0.67%** | 8.00% | 0.0010 | `outputs/models/wlasl300_deep_facial_gated/checkpoint.pt` |
| H | Joint Transformer fusion (previously selected "final" model) | `JointTransformerFusionSLRModel` | 508,041 | 40/55 | 53.12% | 20.30% | **16.00%** | 45.00% | 0.1121 | `outputs/models/wlasl300_hybrid/joint_transformer_v2_nopose/checkpoint.pt` |

**Empirically best model overall: A (hand-only Transformer), 27.33% test
accuracy** — not H. H was the best *face-inclusive* model in the earlier
report, and remains the reference "final model" from that report's
selection process, but the newly-added apples-to-apples single-modality
comparison (A) beats it by +11.3 points. See Section 9.

### Supporting experiments (pre-existing, unchanged this session)

| Experiment | Architecture | Test acc | Test top-5 | Test macro-F1 | Checkpoint |
|---|---|---|---|---|---|
| Exp1: Hand-only (unregularized BiLSTM) | `BaselineHandPoseModel` | 15.67% | 36.67% | 0.1066 | `outputs/models/wlasl300_hand_only/checkpoint.pt` |
| Exp2: Hand+Pose baseline (unregularized BiLSTM) | `BaselineHandPoseModel` | 7.67% | 23.33% | 0.0402 | `outputs/models/wlasl300_baseline_hand_pose/checkpoint.pt` |
| Exp3: Engineered Face+Hand+Pose concat (BiLSTM) | `MultimodalFaceHandPoseModel` | 0.00% | 4.00% | 0.0000 | `outputs/models/wlasl300_multimodal_face_hand_pose/checkpoint.pt` |
| Cross-modal attention fusion, face+hand+pose | `CrossModalAttentionSLRModel` | 7.33% | 22.67% | 0.0362 | `outputs/models/wlasl300_hybrid/cross_modal_v1/checkpoint.pt` |
| Joint-Transformer fusion, face+hand+pose (with pose) | `JointTransformerFusionSLRModel` | 12.67% | 33.67% | 0.0817 | `outputs/models/wlasl300_hybrid/joint_transformer_v1/checkpoint.pt` |

Full table (all 13 experiments) reproducible via
`python scripts/summarize_wlasl300_experiments.py`.

Confusion matrices: every experiment's
`outputs/models/<dir>/test_confusion_matrix.csv`. Combined per-class
accuracy across all 13: `outputs/models/wlasl300_analysis/per_class_accuracy.csv`.

## 7. Ablation study

1. **BiLSTM → Transformer, same modalities (Exp2 → B, hand+pose):** 7.67% →
   20.00%. Confirms the earlier finding that architecture alone was a large
   bottleneck, and shows it *again* on hand+pose (not just the face-inclusive
   case reported earlier).
2. **Pose on/off, same architecture (A vs. B, both hand-only vs. hand+pose
   Transformer):** 27.33% vs. 20.00%. Pose still hurts at this data scale,
   confirming the earlier Exp1-vs-Exp2 finding, now under the new
   architecture too.
3. **Face added via concat, same recipe (A vs. D):** 27.33% → 24.33%
   (−3.0 points). Adding a face branch *reduces* accuracy even when fused
   the "safe" (independent-branch, concat) way.
4. **Face added via joint-token fusion, same recipe (A vs. H):** 27.33% →
   16.00% (−11.3 points). The fusion mechanism itself matters a lot: joint
   token-level fusion (H) loses far more accuracy from adding face than
   simple concat fusion (D) does — doubling the sequence length and mixing
   modality tokens inside one shared self-attention stack appears to let
   the (currently uninformative) face tokens interfere with the hand
   tokens' attention patterns, not just add noise passively.
5. **Face-only in isolation (C):** 0.33%, barely above the 0.34% chance
   floor. The face branch alone carries essentially no discriminative
   gloss signal on this dataset — consistent with facial channels encoding
   mostly signer identity/incidental expression rather than sign identity
   for *isolated* (word-level) clips, see Section 9.
6. **Fusion mechanism ranking, face+hand+pose held constant (E, joint_v1,
   cross_modal_v1):** concat (E, 18.67%) > joint-token fusion (joint_v1,
   12.67%) > cross-modal attention (cross_modal_v1, 7.33%). The more
   "sophisticated" the cross-modal mechanism, the worse it does here — the
   opposite of what the fusion literature would predict at larger data
   scales, and attributable to WLASL300's ~3.5 train-samples/class regime
   giving the extra cross-attention parameters nothing reliable to learn
   from.

## 8. Comparison table

See Section 6 (single source of truth). Headline comparisons:

- **Best model overall (A) vs. original Hand+Pose baseline (Exp2):** 27.33%
  vs. 7.67%, +19.7 points, +257% relative.
- **Best model overall (A) vs. previously-reported "final model" (H):**
  27.33% vs. 16.00%, +11.3 points — the controlled ablation added this
  session finds a better model than the one the earlier report shipped.

## 9. Facial contribution analysis (controlled)

The earlier report's per-video comparison
(`outputs/models/wlasl300_hybrid/facial_contribution_analysis.json`)
compared **Exp1 (unregularized BiLSTM hand-only)** against **H (fully
regularized Transformer face+hand)** and found a small net-positive (+1
video) — but that comparison confounds "added face" with "upgraded
architecture and training recipe," since only one side got the upgrade.

This session's `scripts/compare_transformer_facial_contribution.py`
repeats the analysis with both sides on equal footing — same branch
architecture, same regularization recipe, differing only in whether a face
branch is present
(`outputs/models/wlasl300_analysis/facial_contribution_transformer_controlled.json`):

**A (hand-only) vs. D (face+hand, concat fusion):**

| | D correct | D wrong |
|---|---|---|
| **A correct** | 53 | 29 |
| **A wrong** | 20 | 198 |

A: 82/300 correct (27.33%). D: 73/300 correct (24.33%). Adding face via
concat fusion **flips 20 videos from wrong→right but 29 from right→wrong: net −9 videos.**

**A (hand-only) vs. H (face+hand, joint-token fusion):**

| | H correct | H wrong |
|---|---|---|
| **A correct** | 38 | 44 |
| **A wrong** | 10 | 208 |

A: 82/300 correct. H: 48/300 correct. Adding face via joint fusion flips 10
videos right but loses 44: **net −34 videos** — a much larger loss than the
concat variant.

**Confidence analysis**
(`outputs/models/wlasl300_analysis/confidence_analysis.json`): every model
is reasonably calibrated in direction (mean confidence on correct
predictions > incorrect ones), but the gap is small for the best model (A:
0.336 vs. 0.250, a 0.086 gap) — the model is not sharply distinguishing
"this I know" from "this I'm guessing," consistent with 296-way
classification on ~3.5 train samples/class. C (face-only) has essentially
zero gap (0.0037 vs. 0.0037) and near-uniform ~1/296 softmax output,
confirming it learned nothing beyond the label prior.
Confidently-wrong examples for every headline model:
`outputs/models/wlasl300_analysis/confidently_wrong_examples.csv` — e.g.
model A's most confident wrong prediction is video `32325` (true gloss
"later", predicted "where", confidence 0.84), which is a visually
plausible hand-shape confusion, not a bizarre failure.

**Honest conclusion, revised from the earlier report:** once architecture
and training recipe are held constant, **facial information does not help
— it measurably hurts**, and hurts more the more tightly it is fused
(concat: −9 videos; joint-token fusion: −34 videos). The most likely
explanation is not that facial channels are inherently uninformative for
sign language in general, but that WLASL300 consists of **isolated,
single-gloss clips**: the non-manual-marker literature that motivated this
project's architecture choices (`docs/research_existing_slr_facial_models.md`)
documents facial channels carrying primarily *grammatical* information —
negation, question marking, topicalization, intensity — which is a
sentence-level/continuous-signing phenomenon. An isolated word-level clip
has little grammatical context for the face to mark, so the face channel
mostly contributes signer-identity and incidental-expression variance,
which is exactly the kind of signal a 296-way, ~3.5-samples/class
classifier cannot afford to spend capacity on. This is a **falsification of
the naive form of this project's research hypothesis on isolated-gloss
data**, not a null result from a broken pipeline — every piece of
engineering asked for by this milestone (architecture upgrade,
regularization, all 8 required ablation points, a properly controlled
single-vs-multimodal comparison) was completed, and the negative result is
what it consistently shows.

## 10. Limitations

1. **Data scarcity dominates.** ~3.5 train samples/class binds every result
   here; no architecture or fusion choice escapes it. Absolute accuracies
   should be read as "best achievable at this data scale," not compared to
   WLASL's own published full-dataset (2,000-class, ~10x more videos/class)
   benchmarks.
2. **CPU-only compute** ruled out RGB-video and pretrained-transformer
   options a priori (`docs/architecture_selection.md`).
3. **Isolated-gloss labels, not continuous signing.** Section 9's proposed
   explanation for the negative facial-contribution result (WLASL is
   word-level, not sentence-level) is plausible given the non-manual-marker
   literature but is not directly tested here — would need a
   continuous-signing, sentence-level dataset with gloss *and* NMM
   annotations to confirm.
4. **Large train/val accuracy gaps remain** even in the best model (A:
   80.73% train vs. 24.26% val) despite the full regularization recipe —
   the recipe reduces but does not eliminate overfitting at this data
   scale; test accuracy (27.33%) tracking val accuracy (24.26%) reasonably
   closely is the main evidence the reported numbers aren't pure
   overfitting artifacts.
5. **Single seed.** All experiments use seed=42 only; no confidence
   intervals across multiple seeds were computed, so close comparisons
   (e.g. A vs. D at 27.33% vs. 24.33%, a 9-video swing on a 300-video test
   set) should be treated as indicative, not statistically confirmed.
6. **Val-set class coverage is uneven** (only 199/296 classes have any val
   sample, `docs/wlasl300_migration_report.md`) — checkpoint selection
   (best val loss) is noisy for the same small-sample reasons as everything
   else here.

## 11. Future improvements

1. **Multi-seed confidence intervals** on A vs. D vs. H to confirm the
   negative facial-contribution finding is not itself noise at this sample
   size (Limitation 5).
2. **Test the isolated-vs-continuous-signing explanation directly** (
   Limitation 3) on a sentence-level, NMM-annotated dataset if one becomes
   available — the current explanation is well-grounded in the literature
   review but unverified on this project's own data.
3. **Merge WLASL100 + WLASL300 training data** (same feature pipeline,
   different label spaces) to directly address data scarcity rather than
   working around it architecturally.
4. **Revisit model A as the production candidate** for Milestone 7 system
   integration instead of H — it is both simpler (245K vs. 508K params, no
   face pipeline needed at inference time) and more accurate.
5. **True ST-GCN branch** from raw (not engineered) hand/pose landmarks,
   as previously planned in `docs/architecture_selection.md`.
6. **Per-class analysis of which glosses (if any) benefit from the face
   branch** — Section 9's per-video table shows 20 (D) / 10 (H) videos
   *are* recovered by adding face, even though more are lost; a follow-up
   could check whether those recovered classes cluster around
   grammatically/emotionally loaded glosses as the NMM literature would
   predict, even within this isolated-clip setting.

## Success criteria checklist (from the earlier report, re-evaluated)

1. **Improves over the Hand+Pose baseline:** ✅ still true, and more so —
   best model (A) is 27.33% vs. Exp2's 7.67% (+257% relative), not just H's
   16.00% (+108% relative) as previously reported.
2. **Facial contribution is measurable:** ✅ measurable, but the sign
   flipped — it is measurably *negative* (Section 9), not small-positive as
   the earlier report concluded. That report's comparison was not
   controlled for architecture/recipe; this one is.
3. **Reproducible:** ✅ seed=42 throughout; new experiments smoke-tested
   before full runs, training scripts unchanged in behavior across re-runs.
4. **Scientifically justified:** ✅ architecture family unchanged from the
   literature-grounded selection (`docs/research_existing_slr_facial_models.md`,
   `docs/architecture_selection.md`); the new ablation adds a properly
   controlled single-vs-multimodal comparison that was missing before.
5. **Every experiment required by this milestone (A–H) implemented before
   writing conclusions:** ✅ all 8 present in Section 6, plus 5 supporting
   experiments carried over unchanged.

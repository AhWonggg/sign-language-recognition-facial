# Final Capstone Report — Chapters 3–7

**Transformer-based Isolated Sign Language Recognition with a Facial Non-Manual-Marker Investigation**

This document covers the methodology, results, system development, discussion,
and conclusion chapters of the capstone report. It is written exclusively from
verified repository artefacts: `README.md`, `PROJECTPLAN.md`,
`docs/final_experiment_report.md`, `docs/system_integration_report.md`,
`docs/demo_dataset_evaluation_report.md`, `docs/wlasl300_migration_report.md`,
`docs/architecture_selection.md`, `docs/research_existing_slr_facial_models.md`,
the model source (`src/models/`), the inference pipeline (`src/inference.py`,
`app.py`), and the recorded metric files under `outputs/models/` and
`results/`. No results are invented or extrapolated beyond what these sources
report.

---

# Chapter 3 — Methodology

## 3.1 Research Framework

This project investigates isolated (word-level) sign language recognition
using landmark-based sequence modelling, and asks a secondary research
question: **does fusing facial non-manual-marker information with hand
movement improve recognition accuracy once model architecture and training
recipe are held constant?**

The work proceeded in two phases. The first phase (Milestones 1–4) built a
facial-landmark feature-extraction pipeline against the How2Sign corpus, then
discovered that How2Sign provides no sign-gloss labels — only a heuristic,
keyword-derived sentence-category label (`PROJECTPLAN.md`, Milestone 3
correction). Because that label cannot support genuine sign-recognition
modelling, the project migrated to the WLASL dataset, which does provide
gloss labels (`docs/wlasl300_migration_report.md`). The second phase
(Milestones 5–7) built and evaluated Transformer-based recognition models on
WLASL300, ran a controlled ablation to isolate the effect of the facial
modality, and integrated the best-performing model into a deployable
inference pipeline, which was then sanity-checked against a small
self-recorded, real-world dataset.

The methodology therefore has two evaluation tracks that are kept
deliberately separate throughout this report:

1. **Benchmark evaluation** — WLASL300 signer-disjoint test split, used to
   select the production model and report its official accuracy.
2. **Deployment validation** — a 20-video self-recorded dataset, used only to
   sanity-check the deployed pipeline's real-world behaviour, not to
   benchmark or tune the model.

## 3.2 Dataset Description

### 3.2.1 WLASL300 (benchmark dataset)

WLASL300 is a 300-class (296 with any usable data — class 163, "student", has
zero instances in the source metadata) subset of the WLASL word-level sign
language corpus, built as a strict superset of the classes already present in
this project's earlier WLASL100 milestone (`docs/wlasl300_migration_report.md`).

| Property | Value |
|---|---|
| Target classes | 300 (296 with data) |
| Total video instances in source metadata | 5,101 |
| Videos successfully downloaded | 1,872 (36.7% — the rest are dead/removed YouTube links) |
| Quality-approved for feature extraction | 1,551 |
| Feature extraction success | 1,551 / 1,551 (100%; 36 flagged `ok_face_flagged` — face detection failed but hand/pose succeeded) |
| Signer-safe split | train 1,043 videos / 296 classes, val 202 videos / 199 classes, test 300 videos / 296 classes |
| Excluded (≤2 samples/class) | 6 videos / 3 classes (birthday, live, crazy) |
| Signer leakage | 0 rows (independently re-verified) |
| Chance accuracy | ≈ 1/296 ≈ 0.34% |

The split assigns whole signers to a single split (train, validation, or
test) so that no signer appears in more than one split, making the test set a
genuine unseen-signer evaluation. Data scarcity is severe by design of the
source corpus rather than by any choice made in this project: train samples
average roughly 3.5 videos per class (`docs/final_experiment_report.md`
Section 10), and only 199 of 296 classes have any validation example at all
(`docs/wlasl300_migration_report.md`).

### 3.2.2 Self-recorded demonstration dataset

A separate, small dataset was recorded specifically to validate deployment
behaviour, not to benchmark the model (`docs/demo_dataset_evaluation_report.md`).

| Property | Value |
|---|---|
| Videos | 20 |
| Words | 10 (eat, family, improve, like, meet, more, want, white, work, yes — all in-vocabulary for WLASL300) |
| Recordings per word | 2 (one baseline "normal" condition, one controlled variant) |
| Variant conditions | lighting, camera angle, or hand position (one changed per variant clip) |
| Format | 1280×720, 60 fps (one clip at 30 fps), 0.8–2.8 s duration |
| Storage | `data/raw/demo_dataset/<Word>/`, entirely separate from the WLASL300 file tree |

None of the 10 words' specific recordings were seen during training — they
were recorded by a different signer, camera, and room from the WLASL300
source clips. The checkpoint was loaded read-only for this evaluation; no
weights were updated and no fine-tuning occurred
(`docs/demo_dataset_evaluation_report.md` Section 2).

## 3.3 Data Preprocessing Pipeline

Every video (WLASL300 and the demonstration set) passes through the same
four-stage pipeline before reaching a model: (1) frame decoding via OpenCV,
(2) per-frame MediaPipe landmark detection, (3) engineered feature
extraction from the raw landmarks, and (4) sequence padding/truncation to a
fixed length with a boolean mask marking real vs. padded frames. Stages 1–3
are implemented once (`src/hand_pose_features.py`, `src/face_features.py`)
and reused identically by both the offline training pipeline and the live
inference pipeline (`src/inference.py`), so there is a single source of
truth for what a model expects as input (`docs/system_integration_report.md`
Section 1).

For WLASL300 specifically, sequences are padded or truncated to a
per-split-derived target length of 117 frames (the 95th percentile of clip
length), with an additional frame of margin (`max_len` 118) and a boolean
padding mask consumed by every branch's attention pooling and the
Transformer encoder's `src_key_padding_mask`
(`docs/final_experiment_report.md` Section 5).

## 3.4 Hand Landmark Extraction

Hand landmarks are extracted with MediaPipe's `HandLandmarker` task in VIDEO
mode, detecting up to two hands per frame (`src/hand_pose_features.py`).
Each detected hand yields 21 3D landmarks; MediaPipe's own handedness
classification assigns each hand to a left/right slot, zero-filling
whichever side is not detected in a given frame
(`split_hands_by_side`). This raw landmark stream is the input to the
engineered hand-feature stage below.

## 3.5 Facial Landmark Extraction (experimental modality)

Facial landmarks are extracted with MediaPipe's `FaceLandmarker` task,
returning 478 3D points (468 face-mesh points + 10 iris points) per detected
face (`src/face_features.py`). Frames with no detected face are filled with
`zeros(478, 3)` rather than dropped, so every clip keeps exactly one row per
video frame (`README.md`, Milestone 2). Two facial representations were
produced and used in different experiments:

- **19 engineered, interpretable features** (`FEATURE_COLUMNS` in
  `src/face_features.py`) covering eyebrows, eyes, mouth, and head pose,
  normalised by interocular distance for camera/face-size invariance, plus a
  detection-flag column (20-dim as `CLEAN_FEATURE_COLUMNS`) — used in the
  earlier BiLSTM-era multimodal baselines.
- **Raw 478×3 face-mesh landmarks**, nose-centred and inter-eye-scaled, with
  per-frame velocity computed inside the model
  (`src/models/face_encoder.py::normalize_landmarks`/`temporal_movement`) —
  used by every Transformer-era face-inclusive experiment (C, D, E, H), so
  that the same raw tensor supports every face-branch variant.

This modality is described as "experimental" throughout this report because,
as Chapter 4 shows, the controlled ablation found it does not improve
isolated-gloss recognition and it is not part of the deployed production
model.

## 3.6 Pose Feature Extraction

Upper-body pose landmarks are extracted with MediaPipe's `PoseLandmarker`
task (33 points with visibility, upper-body subset used), engineered into a
32-dimensional feature vector: shoulder-midpoint-relative, shoulder-width-
scaled coordinates for the upper-body point set, plus wrist velocities,
shoulder tilt, and a whole-upper-body movement summary
(`src/hand_pose_features.py::BodyFeatureExtractor._pose_features`). Pose was
included in several ablation experiments (B, E) to test whether it adds
signal beyond hand shape alone; Chapter 4 reports that it consistently did
not at this data scale.

## 3.7 Feature Normalisation

All engineered features are normalised to be invariant to signer scale and
camera distance before being handed to a model:

- **Hand**: wrist-relative, hand-size-scaled (wrist-to-middle-finger-MCP
  distance) 3D coordinates for all 21 landmarks × 2 hands (126 dims), plus
  wrist velocity, hand openness (mean normalised fingertip-to-wrist
  distance), and a detected-flag per hand (6 dims) — **132 dimensions
  total**, the input to the production model
  (`src/hand_pose_features.py`, `HAND_FEATURE_COLUMNS`).
- **Pose**: shoulder-midpoint-relative, shoulder-width-scaled coordinates,
  analogous to the hand normalisation.
- **Face (engineered)**: interocular-distance-normalised eyebrow/eye/mouth
  measurements and head-pose angles.
- **Face (raw, Transformer branch)**: nose-centred, inter-eye-distance-scaled
  landmark positions plus per-frame velocity, computed as a differentiable
  operation inside the model rather than pre-baked into the saved tensor
  (`src/models/face_encoder.py`).

Missing-detection frames are represented as all-zero feature rows rather than
by dividing by a zero-length scale reference, so a missing detection never
produces `NaN`/`Inf` values.

## 3.8 Transformer Model Architecture

All architectures in the final (Milestone 5–6) research phase are built from
one shared block, `TransformerSequenceEncoder`
(`src/models/transformer_encoder.py`): a linear projection of per-frame
features, a learned positional embedding, a 2-layer `nn.TransformerEncoder`
(`d_model=96`, `nhead=4`, `dim_feedforward=256`, dropout configurable), and
an attention-pooling layer that reduces the encoded sequence to a single
embedding, respecting the padding mask throughout.

```
Per-frame input (hand-only 132-dim, or hand+pose 164-dim, or raw face mesh 1,434-dim)
        |
        v
  Linear projection + learned positional embedding
        |
        v
  nn.TransformerEncoder (2 layers, d_model=96, nhead=4)
        |
        v
  Attention pooling -> pooled embedding (96-dim)
        |
        v
  Linear -> ReLU -> Dropout -> Linear classifier (-> 296 classes)
```

Four model families were built on this shared block, differing only in what
is fed in and how multiple modalities (when present) are fused
(`src/models/fusion_variants.py`):

- **`SingleBranchTransformerSLRModel`** — one modality, one branch, one
  classifier head (Experiments A, B, C). This is the architecture of the
  selected production model (Experiment A, hand-only).
- **`ConcatTransformerFusionSLRModel`** — independent face and hand(+pose)
  branches, each pooled separately, then concatenated before the classifier
  (Experiments D, E).
- **`CrossModalAttentionSLRModel`** — face and hand+pose token sequences
  cross-attend to each other via `nn.MultiheadAttention` before pooling.
- **`JointTransformerFusionSLRModel`** — face and hand(+pose) tokens are
  projected, tagged with a learned modality embedding, concatenated into one
  sequence of twice the time length, and jointly self-attended before
  pooling (Experiment H — the model previously selected as "final" before
  the controlled ablation in this report).

The **production model** (Experiment A) is `SingleBranchTransformerSLRModel`
with `input_dim=132` (hand-only, no `input_slice`, no face normalisation),
`d_model=96`, `nhead=4`, `num_layers=2`, `dropout=0.4`, `num_classes=296`,
totalling **245,801 parameters** (`docs/final_experiment_report.md` Section
6, Experiment A row).

## 3.9 Training Configuration

All experiments were trained with `scripts/train_wlasl300_single_modality.py`
(single-modality experiments) or the corresponding fusion-variant training
scripts, with the following configuration (defaults from the training
script's argument parser, and the specific flags used for the selected model,
Experiment A):

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam (implied by `--lr`/`--weight-decay` args; `train_lib`) |
| Learning rate | 1e-3 (default) |
| Batch size | 16 (default) |
| Max epochs | 100 (default), early-stopped by patience |
| Early-stopping patience | 10 epochs (on validation loss) |
| `d_model` / `nhead` / layers | 96 / 4 / 2 |
| Dropout | 0.4 (Experiment A) |
| Weight decay | 1e-3 (Experiment A) |
| Label smoothing | 0.1 (Experiment A) |
| Class weighting | Inverse-frequency class-weighted cross-entropy (`--class-weighted`) |
| Augmentation | `--augment` (train-only, see below) |
| Random seed | 42 (all experiments) |
| Compute | CPU-only (`torch==2.13.0+cpu`, no CUDA available) |

Experiment A's exact training invocation, reproduced in
`docs/system_integration_report.md` Section 6, was:

```
python scripts/train_wlasl300_single_modality.py --mode hand \
  --run-name exp_a_hand_only_transformer --class-weighted --dropout 0.4 \
  --weight-decay 1e-3 --label-smoothing 0.1 --augment
```

which converged at epoch 36 of 46 run (best validation loss checkpoint),
taking approximately 450 seconds on CPU.

**Augmentation** (`src/preprocessing/landmark_augmentation.py`,
`SequenceAugmentor`), applied only to the training split: random in-plane
rotation (face inputs only, σ=5°), scale jitter (σ=0.05), additive coordinate
jitter (σ=0.01), and random time-masking (probability 0.3, up to 8 frames
masked). Validation and test sequences are never augmented.

## 3.10 Evaluation Metrics

Every experiment is evaluated on the same held-out WLASL300 test split (300
signer-disjoint videos, 296 classes) and reports:

- **Top-1 accuracy** — fraction of test videos where the highest-confidence
  prediction matches the true gloss.
- **Top-5 accuracy** — fraction where the true gloss appears anywhere in the
  five highest-confidence predictions.
- **Macro-F1 / macro-precision / macro-recall** — class-averaged, so rare
  classes are not swamped by common ones.
- **Confusion matrices** (`outputs/models/<experiment>/test_confusion_matrix.csv`)
  and **per-class accuracy** across all 13 experiments
  (`outputs/models/wlasl300_analysis/per_class_accuracy.csv`).
- **Confidence analysis** — mean softmax confidence on correct vs. incorrect
  predictions, and the gap between them, as a calibration signal
  (`outputs/models/wlasl300_analysis/confidence_analysis.json`).

All metrics are reproducible via `python scripts/summarize_wlasl300_experiments.py`.

## 3.11 Real-world Validation Methodology

Deployment validation used two complementary evaluations, kept explicitly
distinct in this report:

1. **Automated unseen-signer pipeline validation**
   (`scripts/validate_inference_pipeline.py`): every one of the 300 WLASL300
   test-split videos was run through the complete deployed pipeline (raw
   `.mp4` → MediaPipe → feature engineering → model), rather than the
   precomputed training-time feature tensors. Because the split is
   signer-disjoint, this doubles as a genuine unseen-signer evaluation and as
   a correctness check that the deployed feature-engineering/padding code is
   faithful to the training pipeline.
2. **Self-recorded demonstration dataset evaluation**
   (`scripts/evaluate_demo_dataset.py`): the 20-video dataset described in
   §3.2.2 was run through the same production pipeline
   (`src/inference.py::SignPredictor`) used by the Flask app and webcam demo.
   Per-video results (true/predicted label, full top-5 with confidences,
   correctness, hand-detection rate, processing time) were logged to
   `results/demo_dataset_predictions.csv`. This evaluation is explicitly
   **not** a benchmark of model accuracy — it is a small, deliberately
   varied-condition sanity check of practical deployment behaviour, discussed
   separately in §4.5.

---

# Chapter 4 — Results and Analysis

## 4.1 Baseline Results

Before the Transformer-based architecture was adopted, four BiLSTM-era
baselines were trained on WLASL300 (`docs/final_experiment_report.md`
Section 6, "Supporting experiments"):

| Experiment | Architecture | Test acc | Test top-5 | Test macro-F1 |
|---|---|---|---|---|
| Exp1: Hand-only (unregularised BiLSTM) | `BaselineHandPoseModel` | 15.67% | 36.67% | 0.1066 |
| Exp2: Hand+Pose baseline (unregularised BiLSTM) | `BaselineHandPoseModel` | 7.67% | 23.33% | 0.0402 |
| Exp3: Engineered Face+Hand+Pose concat (BiLSTM) | `MultimodalFaceHandPoseModel` | 0.00% | 4.00% | 0.0000 |
| Concat fusion baseline (raw face, BiLSTM) | `MultimodalFaceHandPoseModel` | 1.00% | 6.33% | 0.0007 |
| Gated fusion baseline (BiLSTM) | `DeepFacialGatedModel` | 0.67% | 8.00% | 0.0010 |

Every face-inclusive BiLSTM baseline (concat, gated) scored *worse* than a
Hand+Pose-only BiLSTM (0–1% vs. 7.67% test accuracy). This raised the
question addressed by the ablation in §4.2–4.3: was the negative result
caused by the facial signal itself, or by the BiLSTM/naive-fusion recipe
being the bottleneck?

## 4.2 Transformer Ablation Study

The required experiment table (Experiments A–H) held architecture and
training recipe fixed while varying only which modalities are fed in and how
they are fused (`docs/final_experiment_report.md` Section 6):

| # | Experiment | Architecture | Params | Train acc | Val acc | **Test acc** | Test top-5 | Test macro-F1 |
|---|---|---|---|---|---|---|---|---|
| A | **Hand-only Transformer** | `SingleBranchTransformerSLRModel` | 245,801 | 80.73% | 24.26% | **27.33%** | 55.00% | 0.2164 |
| B | Hand+Pose Transformer | `SingleBranchTransformerSLRModel` | 248,873 | 84.66% | 21.29% | **20.00%** | 46.33% | 0.1533 |
| C | Face-only Transformer | `SingleBranchTransformerSLRModel` | 508,457 | 0.38% | 0.50% | **0.33%** | 1.67% | 0.0000 |
| D | Face+Hand Transformer (concat) | `ConcatTransformerFusionSLRModel` | 725,450 | 67.40% | 17.82% | **24.33%** | 49.00% | 0.1908 |
| E | Face+Hand+Pose Transformer (concat) | `ConcatTransformerFusionSLRModel` | 728,522 | 74.59% | 18.32% | **18.67%** | 43.00% | 0.1409 |
| F | Concat fusion baseline (BiLSTM) | `MultimodalFaceHandPoseModel` | 488,969 | 2.78% | 1.49% | **1.00%** | 6.33% | 0.0007 |
| G | Gated fusion baseline (BiLSTM) | `DeepFacialGatedModel` | 987,946 | 4.89% | 2.48% | **0.67%** | 8.00% | 0.0010 |
| H | Joint Transformer fusion (previously "final" model) | `JointTransformerFusionSLRModel` | 508,041 | 53.12% | 20.30% | **16.00%** | 45.00% | 0.1121 |

**Experiment A (hand-only Transformer) is the best-performing model
overall, at 27.33% test accuracy / 55.00% top-5** — outperforming every
face-inclusive variant, including Experiment H, which had previously been
selected as the "final" model before this controlled comparison was run.

Two supporting fusion-mechanism comparisons, with face+hand+pose held
constant, are also reported: concat fusion (Experiment E, 18.67%) scored
higher than joint-token fusion (`joint_transformer_v1`, 12.67%), which
scored higher than cross-modal attention fusion
(`CrossModalAttentionSLRModel`, 7.33%) — the more elaborate the cross-modal
mechanism, the worse it performed at this data scale
(`docs/final_experiment_report.md` Section 7, point 6).

## 4.3 Facial Contribution Analysis

**Controlled comparison.** The key methodological addition of the final
ablation pass was holding architecture and training recipe fixed while
varying only the input modalities (Experiments A–E), which the earlier
BiLSTM comparisons and the earlier report's facial-contribution analysis had
not done. Reading the ablation as controlled single-factor changes
(`docs/final_experiment_report.md` Section 7):

1. **Architecture upgrade alone (BiLSTM → Transformer, same modalities,
   Exp2 → B, hand+pose):** 7.67% → 20.00%. Architecture was a large
   bottleneck in the earlier baselines.
2. **Pose on/off, same architecture (A vs. B):** 27.33% vs. 20.00%. Pose
   reduces accuracy at this data scale.
3. **Face added via concat, same recipe (A vs. D):** 27.33% → 24.33%
   (−3.0 points).
4. **Face added via joint-token fusion, same recipe (A vs. H):** 27.33% →
   16.00% (−11.3 points). The tighter the fusion mechanism, the larger the
   loss from adding the face branch.
5. **Face-only in isolation (C):** 0.33%, barely above the 0.34% chance
   floor — the face branch alone carries essentially no discriminative gloss
   signal on this dataset.

**Why the earlier, uncontrolled result was misleading.** An earlier pass
(`docs/archive/facial_multimodal_slr_final_report.md`, superseded) compared an
*unregularised BiLSTM hand-only* model (Exp1) against a *fully regularised
Transformer face+hand* model (H) and found a small net-positive difference
(+1 video). That comparison confounds "added a face branch" with "upgraded
architecture and training recipe" simultaneously, since only one side of the
comparison received the upgrade. The controlled comparison in this report
(`scripts/compare_transformer_facial_contribution.py`) repeats the analysis
with both sides on equal footing — same branch architecture, same
regularisation recipe, differing only in the presence of a face branch
(`outputs/models/wlasl300_analysis/facial_contribution_transformer_controlled.json`):

**A (hand-only) vs. D (face+hand, concat fusion):**

| | D correct | D wrong |
|---|---|---|
| **A correct** | 53 | 29 |
| **A wrong** | 20 | 198 |

A: 82/300 correct (27.33%). D: 73/300 correct (24.33%). Adding face via
concat fusion flips 20 videos from wrong→right but 29 from right→wrong: a
**net −9 videos**.

**A (hand-only) vs. H (face+hand, joint-token fusion):**

| | H correct | H wrong |
|---|---|---|
| **A correct** | 38 | 44 |
| **A wrong** | 10 | 208 |

A: 82/300 correct. H: 48/300 correct. Adding face via joint fusion flips 10
videos right but loses 44: a **net −34 videos**.

**Confidence calibration.** Every model is directionally calibrated (mean
confidence on correct predictions exceeds incorrect predictions), but the
gap is modest for the best model — A: 0.336 (correct) vs. 0.250 (incorrect),
a 0.086 gap. Experiment C (face-only) has an essentially zero gap (0.0037 vs.
0.0037) with near-uniform ~1/296 softmax output, confirming it learned
nothing beyond the label prior (`outputs/models/wlasl300_analysis/confidence_analysis.json`).

**Why facial information did not improve isolated recognition.** Once
architecture and training recipe are held constant, facial information does
not help — it measurably hurts, and hurts more the more tightly it is fused
(concat: −9 videos; joint-token fusion: −34 videos). The most plausible
explanation, grounded in the non-manual-marker literature reviewed in
`docs/research_existing_slr_facial_models.md`, is that facial channels
primarily carry *grammatical* information (negation, question marking,
topicalisation, intensity) that is a sentence-level, continuous-signing
phenomenon. WLASL300's clips are isolated single-gloss words with little
grammatical context for the face to mark, so the face channel mostly
contributes signer-identity and incidental-expression variance — exactly the
kind of signal a 296-way, ~3.5-samples/class classifier cannot afford to
spend model capacity on. This is treated in this report as a **falsification
of the naive form of the project's research hypothesis on isolated-gloss
data**, not as evidence that facial channels are inherently uninformative
for sign language in general (`docs/final_experiment_report.md` Section 9).
This explanation is plausible and literature-grounded but **not directly
tested** on a continuous/sentence-level dataset within this project — see
Chapter 7.

## 4.4 Error Analysis

**Confusion patterns.** Per-class accuracy across all 13 experiments
(`outputs/models/wlasl300_analysis/per_class_accuracy.csv`) shows a wide
spread: some classes (e.g. "argue") are correctly recognised by 6 of 13
experiments, while many classes ("accident", "africa", "again", "always",
"apple", "approve", "arrive", "baby", "back", "backpack", "bad", "bar",
"because", "bed", "before") are never correctly recognised by any experiment
— consistent with the ~3.5-samples/class data scarcity documented in
`docs/final_experiment_report.md` Section 10 rather than a fixable modelling
error.

**Confidence of errors.** The confidently-wrong examples file
(`outputs/models/wlasl300_analysis/confidently_wrong_examples.csv`) lists
each headline model's highest-confidence *incorrect* prediction. For the
production model (Experiment A), the single most confident wrong prediction
is video `32325` — true gloss "later", predicted "where", confidence 0.84 —
a visually plausible hand-shape confusion rather than a semantically bizarre
failure. Other high-confidence Experiment A errors follow the same pattern:
"because"→"hearing" (0.64), "time"→"russia" (0.60), "with"→"small" (0.58).

**Difficult classes.** Confusions cluster around classes with visually
similar hand shapes and motion trajectories rather than unrelated glosses,
which is the expected failure mode for a hand-shape/motion-only model with
no lexical or grammatical disambiguation signal available.

## 4.5 Real-world Demonstration Dataset Evaluation

**Dataset design and testing conditions.** See §3.2.2/§3.11: 20 videos, 10
in-vocabulary words, one baseline and one controlled-variant (lighting,
camera angle, or hand-position change) recording per word, run through the
unmodified production pipeline with the checkpoint frozen.

**Results.**

| Metric | Value |
|---|---|
| Videos evaluated | 20 |
| Top-1 accuracy | 50.0% (10/20) |
| Top-5 accuracy | 70.0% (14/20) |
| Average confidence, correct | 0.293 |
| Average confidence, incorrect | 0.229 |
| Average hand-detection rate | 81.0% |

This is noticeably higher than the WLASL300 benchmark's 27.33% top-1 /
55.00% top-5. **This should not be interpreted as the model performing
better than its benchmark accuracy** — the demonstration set has 10
selected, common, high-frequency classes rather than a 296-way held-out
vocabulary, recordings were deliberately clean apart from one controlled
variable, and the sample size (n=20, n=2 per word) is too small to draw a
statistically meaningful accuracy estimate
(`docs/demo_dataset_evaluation_report.md` Section 3).

**Viewpoint generalisation issue — the clearest signal in this dataset.**

| Camera angle | n | Top-1 acc | Top-5 acc | Avg hand-detection |
|---|---|---|---|---|
| Front | 16 | 62.5% | 87.5% | 80.8% |
| Left | 1 | 0% | 0% | 100% |
| Right | 3 | 0% | 0% | 75.7% |

All 4 non-front-facing recordings (3 right, 1 left) failed both top-1 and
top-5, while front-facing recordings scored 62.5%/87.5%. Hand-detection rate
stayed reasonable in the off-axis clips (in fact higher than average for the
single `left` clip), which indicates the failures are a genuine
**viewpoint-generalisation gap** rather than a MediaPipe hand-detection
failure: the model was trained overwhelmingly on front-facing WLASL clips
and does not generalise a gloss's spatial trajectory to a rotated camera
(`docs/demo_dataset_evaluation_report.md` Section 4).

Two of the ten baseline (front/normal/normal) recordings also failed,
confusing visually or semantically similar signs (want↔what, white↔shirt,
work↔headache, improve↔fault) — indicating some errors are ordinary
296-way-classification confusion unrelated to recording conditions, not
purely a robustness artefact.

**Limitations of this evaluation** (`docs/demo_dataset_evaluation_report.md`
Section 5), stated explicitly and not glossed over:

- Sample size per condition is extremely small (1 Dim, 1 Bright, 1 left, 3
  right, 2 Close, 1 Occlusion) — the 100%/0% swings reported for single-cell
  conditions are consistent with, but not statistical proof of, a real
  effect; a single misread frame flips an n=1 cell between 0% and 100%.
- No statistical significance is claimed anywhere in this evaluation.
- Lighting-variation and hand-position-variation samples are insufficient
  (1 sample each in several cells) to support a general conclusion about
  those conditions specifically — only the camera-angle pattern is treated
  as suggestive, because it recurred consistently across all 4 non-front
  clips.
- One filename (`Eat_normal_front_Bright.mp4`) is flagged `AMBIGUOUS` in the
  manifest (a mismatched condition label) and excluded from the
  hand-position breakdown to avoid polluting it.
- This evaluation is not a substitute for the WLASL300 signer-disjoint test
  split; it complements it by testing a different signer/camera/room under
  deliberately varied conditions, on a much smaller and easier 10-class
  subset.

---

# Chapter 5 — System Development

## 5.1 Final System Architecture

The deployed production system uses the Hand-only Transformer (Milestone 6
Experiment A) exclusively — no facial or pose landmark extraction is loaded
or run at inference time, since the controlled ablation (Chapter 4) found
that modality did not help (`docs/system_integration_report.md` Section 1):

```
Video input (file upload or webcam recording)
        |
        v
OpenCV frame decode (BGR, native frame rate)
        |
        v
MediaPipe HandLandmarker (VIDEO mode, 2 hands, per-frame)
        |
        v
132-dimensional engineered hand feature extraction
(wrist-relative, hand-size-scaled coords x21 landmarks x2 hands,
 + wrist velocity x2 + openness x2 + detected-flag x2)
        |
        v
Pad/truncate to 117 frames, boolean padding mask
        |
        v
Hand-only Transformer
(linear projection + positional embedding -> 2-layer
 nn.TransformerEncoder, d_model=96, nhead=4 -> attention pooling
 -> linear classifier, 296 classes)
        |
        v
Prediction interface: top-5 (gloss, confidence) + processing FPS
```

`src/inference.py::SignPredictor` is the single entry point shared by both
demo surfaces, reusing the exact training-time feature-engineering functions
(`src.hand_pose_features.BodyFeatureExtractor`, `HAND_FEATURE_COLUMNS`) and
model class, so there is one source of truth for what the model expects as
input. The automated pipeline validation in §3.11/§4.5 confirmed this: the
live pipeline's accuracy matched the offline-reported accuracy to four
significant figures (27.33%/55.00% both ways).

## 5.2 Flask Web Application

`app.py` (templates in `templates/index.html`) provides a browser-based
demo:

- **Video upload**: `POST /predict` accepts a video file
  (`.mp4/.mov/.avi/.mkv/.webm`, capped at 100 MB), saved to
  `outputs/uploads/`, run through `SignPredictor.predict_video`, then
  deleted.
- **Prediction output**: top-5 gloss predictions rendered with confidence
  bars, plus frame count, processing FPS, and hand-detection rate.
- **Confidence score**: each of the top-5 predictions is shown with its
  softmax confidence.
- **Top-5 predictions**: all five are displayed, not just the top-1, so a
  user can see near-miss candidates.
- **Prediction history**: an in-memory, most-recent-first session history
  (capped at 20 entries, clearable via a button) — per-process, not a
  database, and not shared across concurrent users
  (`docs/system_integration_report.md` Section 5, Limitation 6).
- **Error handling**: bad file type, corrupt/unreadable video, or an
  inference exception are caught and shown as a banner rather than a raw
  500 error page; if the checkpoint fails to load at startup, the app still
  starts and shows an explanatory error rather than crashing.

The model is loaded once at process start (`SignPredictor()` at import time
in `app.py`), not reloaded per request.

## 5.3 Webcam Demonstration

`scripts/run_webcam_demo.py` is an OpenCV capture loop supporting a
**record-then-predict** workflow, not continuous streaming recognition:

- `r` starts buffering frames from the live camera feed.
- `s` stops buffering and runs `predict_frames` on the buffered clip
  (auto-stops at `--max-record-seconds`, default 8 s, so a forgotten
  recording does not run indefinitely).
- `c` clears the on-screen result; `q` quits.
- Predictions are overlaid on the live feed and appended to a persistent
  JSON log (`outputs/webcam_prediction_history.json`) across runs.

This design mirrors the model's training assumption — it was trained on
complete, pre-segmented single-sign clips, and has no notion of where a sign
starts or ends within a continuous stream
(`docs/system_integration_report.md` Section 5, Limitation 1).

## 5.4 Deployment Requirements

| Requirement | Detail |
|---|---|
| Python | 3.11 |
| Dependencies | `requirements.txt` — this milestone added `flask`; `torch`, `opencv-python`, `mediapipe`, `numpy`, `pandas` were already required for training |
| Model files | `models/hand_landmarker.task` (MediaPipe), and the trained checkpoint `outputs/models/wlasl300_hybrid/exp_a_hand_only_transformer/checkpoint.pt` |
| Metadata | `dataset/metadata/wlasl300_id_to_label.json`, `wlasl300_sequence_length_stats.json` |
| Hardware | CPU-only sufficient (all experiments and integration built/run without CUDA); a webcam is required only for the webcam demo, not the Flask file-upload app |
| OS | Developed/tested on Windows 11; OpenCV/MediaPipe/Flask are cross-platform, but the webcam demo's camera-index handling may need adjustment on Linux/macOS |
| Network | No internet access required at runtime — no external CDN dependencies, all models loaded from local files |

## 5.5 Real-world Validation Setup

The self-recorded 20-video dataset (§3.2.2) was kept in a completely separate
file tree (`data/raw/demo_dataset/`, distinct from `dataset/videos/` for
WLASL300) and was **never used for training or fine-tuning** — the model
checkpoint was loaded read-only for this evaluation. This separation is
deliberate: the purpose of this dataset is to verify the complete inference
pipeline and demonstrate practical, real-world deployment behaviour
(including its limitations), **not** to benchmark or report a comparable
accuracy figure to the WLASL300 test split. The two evaluations use the same
underlying model and code path but answer different questions — WLASL300
answers "how accurate is this model on a large, standard, unseen-signer
benchmark," and the demonstration dataset answers "what does this look like
when a new signer records a clip on a phone or webcam under imperfect
conditions."

---

# Chapter 6 — Discussion

**Why the hand-only Transformer performed best.** Every controlled
comparison in Chapter 4 points the same direction: adding more modalities
(pose, face) or more sophisticated fusion mechanisms (concat → joint-token →
cross-attention) monotonically *reduced* test accuracy at this data scale.
The hand-only model has the fewest parameters (245,801, versus up to 987,946
for the gated-fusion BiLSTM) and the simplest input (132 dims/frame, versus
1,434+ for any face-inclusive variant). With roughly 3.5 training samples per
class, a smaller, more constrained model has less capacity to overfit to
noise in extra input dimensions, and hand shape/motion is the single most
lexically discriminative channel for a manually-produced sign — pose and face
add comparatively little class-discriminative signal for isolated single
words while adding substantial extra parameters and input variance for the
model to fit.

**Why facial information failed in isolated recognition.** Experiment C
(face-only) scored 0.33% — barely above the 0.34% chance floor — showing the
face branch alone carries essentially no discriminative gloss signal here.
This is not attributed to a flawed feature design: the engineered facial
features (eyebrow raise, eye-aspect-ratio, mouth opening/width, head pose)
match the feature categories that the facial-features-importance literature
identifies as informative (`docs/research_existing_slr_facial_models.md`
§2). The more likely explanation is a mismatch between what facial channels
encode and what an isolated single-gloss clip has to offer them to encode.

**Isolated recognition vs. continuous sign translation.** The non-manual-
marker literature reviewed for this project (`docs/research_existing_slr_facial_models.md`
§2) documents facial channels — eyebrow raise/lower, head tilt, mouth
shape — carrying primarily *grammatical* functions in sign languages:
negation, yes/no and wh-question marking, topicalisation, and intensity
modification. These are properties of a clause or sentence, not of an
isolated word. A WLASL300 clip is a single gloss produced in isolation, with
no clause structure for the face to mark. This project's finding — that
facial fusion measurably hurts on WLASL300 — is therefore read as evidence
about *this task* (isolated, word-level recognition), not as a general claim
that facial information is unhelpful for sign language recognition as a
field. The two-stream literature this project's architecture was modelled on
(`docs/research_existing_slr_facial_models.md` §1, the *Scientific Reports*
2025 manual/non-manual fusion paper) reports strong gains from facial fusion
on datasets and tasks closer to continuous/sentence-level signing — a
different regime from WLASL300.

**Why additional modalities can introduce noise.** Beyond the
grammatical/lexical mismatch above, each additional modality also adds
parameters and input dimensionality without a proportional increase in
training data. The raw face-mesh branch alone (1,434-dim input, 508,457
total model parameters for Experiment C) is roughly double the size of the
hand-only model, trained on the same ~1,043 training videos. The ablation's
clearest illustration of this is the fusion-mechanism ranking with
face+hand+pose held constant: concat fusion (18.67%) beat joint-token fusion
(12.67%), which beat cross-modal attention (7.33%) — the opposite ordering
from what the fusion literature predicts at larger data scales, and
attributable to the extra cross-attention parameters in the more
sophisticated mechanisms having nothing reliable to learn from at
~3.5 samples/class.

**Viewpoint generalisation limitation discovered during real-world
testing.** The demonstration dataset evaluation (§4.5) surfaced a limitation
that the WLASL300 benchmark, being drawn overwhelmingly from front-facing
web video, could not surface: all four non-front-facing demonstration clips
failed completely, while hand-detection rate stayed normal. This indicates
the model has learned front-facing-viewpoint-dependent motion trajectories
for each gloss rather than a viewpoint-invariant representation of hand
shape and motion. This is a property of the training data's camera-angle
distribution, not of the landmark features themselves (which are already
scale- and translation-normalised, but not viewpoint-normalised).

**Research implications.** Taken together, the WLASL300 ablation and the
demonstration-dataset evaluation point at two distinct, non-overlapping
directions for improving this system: (1) architecture/data changes for the
*isolated-recognition* task itself (more training data per class, or a
stronger single-modality hand encoder), which do not need facial input; and
(2) a *different task framing* — continuous or sentence-level sign
translation — where the literature suggests facial non-manual markers are
more likely to contribute, but which this project's WLASL300 experiments do
not test and cannot confirm.

---

# Chapter 7 — Conclusion and Future Work

## Conclusion

This project built and evaluated a complete isolated sign language
recognition system on the WLASL300 dataset, investigating along the way
whether facial non-manual-marker information improves recognition accuracy
when properly fused with hand-motion modelling.

**Completed recognition system.** A four-stage pipeline (MediaPipe
landmark extraction → engineered feature normalisation → sequence
padding/masking → Transformer classification) was implemented for hand,
face, and pose modalities, and eight required Transformer architectures
(single-modality and four fusion mechanisms) were trained and evaluated on
the signer-disjoint WLASL300 test split, alongside five earlier supporting
baselines — thirteen experiments in total, all reproducible from
`outputs/models/wlasl300_*/metrics.json`.

**Final model selection.** The **Hand-only Transformer** (Experiment A,
`SingleBranchTransformerSLRModel`, 245,801 parameters) is the selected
production model, achieving **27.33% top-1 / 55.00% top-5 test accuracy**
on WLASL300's 296-class, signer-disjoint test split — the best result of
every experiment run, including every face-inclusive variant.

**Research answer.** The project's stated research question —
*"whether facial non-manual markers improve isolated sign-language
recognition when integrated with hand-based Transformer modelling"* — is
answered **no, not on this dataset and task**, once architecture and
training recipe are properly controlled for. Facial fusion measurably
reduced accuracy (concat fusion: −3.0 points / −9 net videos; joint-token
fusion: −11.3 points / −34 net videos), and a face-only model performed at
chance level. This is documented as a falsification of the project's naive
fusion hypothesis specifically for **isolated, word-level** recognition, not
as a general claim that facial channels are linguistically unimportant in
sign language — the literature and this project's own reasoning (Chapter 6)
suggest facial non-manual markers are more likely to matter for
continuous/sentence-level signing, a claim this project did not test
directly.

**Deployment validation findings.** The selected model was integrated into
a Flask web demo and a webcam demo sharing one inference pipeline
(`src/inference.py`), validated automatically against the full WLASL300 test
split with an exact accuracy match to the offline evaluation (0/300 errors,
0/300 low-detection warnings), and sanity-checked against a small,
separately-recorded 20-video demonstration dataset (50.0% top-1 / 70.0%
top-5 on 10 in-vocabulary words). The demonstration dataset's higher
accuracy is explicitly **not** claimed as evidence of better real-world
performance than the WLASL300 benchmark — it reflects a smaller, easier,
10-class sample. Its most important finding is a **viewpoint-generalisation
gap**: all four non-front-facing demonstration clips failed completely,
despite normal hand-detection rates, indicating the model has learned
front-facing-viewpoint-dependent motion patterns from predominantly
front-facing training data. Manual real-time testing across a wider range of
lighting, angle, and hand-position conditions with a live human tester
remains an open item (`docs/system_integration_report.md` Section 4),
alongside visual/screenshot verification of the running demos.

## Future Work

- **Larger, more balanced user-recorded validation dataset.** The current
  20-video, 10-word demonstration set is too small for statistical
  confidence in any condition-specific finding beyond the camera-angle
  pattern; a larger set with multiple samples per condition per class is
  needed to confirm the viewpoint-generalisation and lighting/hand-position
  observations.
- **Viewpoint augmentation.** Since the viewpoint-generalisation gap appears
  to stem from a predominantly front-facing training distribution, adding
  synthetic or recorded off-axis training samples (or explicit
  viewpoint-normalisation in the feature pipeline) is a direct, targeted
  next step.
- **Continuous sign datasets (How2Sign, PHOENIX).** Testing the isolated-
  vs-continuous-signing explanation for the facial-contribution finding
  directly requires a sentence-level, non-manual-marker-annotated dataset —
  How2Sign (this project's original data source, later found to lack gloss
  labels) or RWTH-PHOENIX-Weather are natural candidates, since they provide
  the clause-level grammatical context this project's own reasoning
  identifies as the regime where facial marking should matter.
- **Facial modelling for grammar recognition, sentence-level translation,
  and non-manual markers.** Rather than treating the face as a per-word
  classification feature, future work should treat it as a signal for
  grammatical structure (negation, question type, topicalisation) in a
  continuous-signing setting — the task the reviewed literature suggests it
  is actually suited to.
- **Pretrained approaches (SignBERT, stronger video Transformers).**
  SignBERT/SignBERT+ and video Transformer architectures (ViViT,
  TimeSformer, Video Swin) were reviewed and explicitly ruled out for this
  project on feasibility grounds — no GPU access, and self-supervised
  pretraining/fine-tuning at the scale those methods require is not
  practical in a CPU-only, single-session environment
  (`docs/research_existing_slr_facial_models.md` §1,
  `docs/architecture_selection.md` Option B). With GPU access and either a
  pretrained checkpoint or a substantially larger training corpus, these
  remain the most promising avenues for improving beyond the ~3.5-samples/
  class ceiling that bounds every result in this report.

# Project Documentation — Multimodal Sign Language Interpretation Using Hand Gestures and Facial Expressions

**Status of this document:** single source of truth for the project's technical and research documentation.
Consolidated on 6 November 2026 from the repository's earlier reports, checked against the code and the saved
outputs on that date (test suite: 140 passed, 0 failed, 0 skipped).

**How to read it.** Every number is copied from a file produced by a script in this repository; the file is named
next to the number. Four dated evidence documents stay in `docs/` as appendices and hold the complete tables:

| Appendix | Content |
|---|---|
| [`capstone2_evaluation_report.md`](capstone2_evaluation_report.md) | Full evaluation: dataset, split checks, modality comparison, statistics, CNN vs Transformer, latency, prototype, self-test |
| [`fer2013_results.md`](fer2013_results.md) | FER-2013 facial-expression pilot: data audit, method, results, prototype integration |
| [`cnn_finetune_protocol.md`](cnn_finetune_protocol.md) | Fine-tuned CNN protocol, approved 31 Oct 2026 **before** any fine-tuned result existed |
| [`facial_tasks_feasibility.md`](facial_tasks_feasibility.md) | Feasibility study for facial affect vs question marking; candidate datasets; ethics |

Earlier documents (How2Sign, WLASL100/WLASL300, the July report draft, working notes and progress reviews) were
archived outside the repository on 6 Nov 2026 (`D:\School\SLR Interpret\Extra\Repo_Docs_Archive_2026-11-06\`)
and remain in git history. What they record is summarised in §12.1 as research history only.

Status labels: ✅ completed and measured · 🟡 partially done · ⏳ planned / not done · ❌ not implemented.

---

## 1. Project Overview

The project recognises **ten isolated American Sign Language (ASL) signs** — *Sorry, What, Really, Okay, Fine,
Wow, No, Stop, Come, Go* — from a short video, and reports the signer's **facial expression** next to the
recognised sign. It answers three research questions under one controlled protocol:

1. Does adding facial (and pose) landmarks improve sign recognition over a hand-only model?
2. How does an ImageNet-pretrained CNN on video frames compare with a landmark-based Transformer?
3. Can a local web prototype return a usable result quickly enough, safely and reproducibly?

Deliverables in this repository:

| Deliverable | Status | Location |
|---|---|---|
| Ten-sign dataset built from WLASL + ASL Citizen, signer-disjoint split, leakage audit | ✅ | `scripts/build_custom10_dataset.py`, `scripts/audit_custom10_dataset.py`, `outputs/custom10/dataset_audit.*` |
| Landmark Transformer, 5 input modes × 5 seeds, paired statistics | ✅ | `src/models/`, `scripts/run_custom10_seeds.py`, `outputs/custom10/analysis/` |
| ImageNet CNN (MobileNetV3-Small), frozen and fully fine-tuned, 5 seeds each | ✅ | `src/models/cnn_baseline.py`, `outputs/models/custom10/cnn/` |
| FER-2013 facial-expression classifier (5 classes, ResNet-18) | ✅ evaluated on FER-2013 only | `src/fer_affect.py`, `outputs/fer2013/` |
| Multimodal website: hand-only sign model + separate facial-expression model, plainly paired | ✅ implemented and tested; 🟡 browser-camera tests open | `app.py`, `templates/index.html`, `dashboard/` |
| Latency, memory, CPU vs GPU training and inference measurements | ✅ | `outputs/custom10/latency*/`, `outputs/custom10/analysis/device_comparison.md` |
| Question-marker (yes/no, wh-question) recognition | ❌ not implemented (no labelled data) | `docs/facial_tasks_feasibility.md` |

**Headline findings** (test split: 126 clips from 13 unseen signers, seeds 42–46):

- **Hand-only Transformer: 87.8% ± 1.1 top-1**, macro-F1 0.876. It is the baseline and the website's sign model.
- **Face + hand: 90.5% ± 2.4**, +2.7 points, 95% signer-cluster CI [−0.0, +5.7], Holm p = 0.18: **not a
  significant improvement**. Trained on a GPU the same recipe scores 86.3%, below hand-only. Face-only is at
  chance (10.3%), because face landmarks mostly encode *who* is signing (signer-ID probe 79%).
- **Fine-tuned CNN: 40.5% ± 5.0; frozen CNN: 20.8% ± 6.4**, both far below the landmark Transformer (−47 and
  −67 points, Holm p < 0.001), but both are **5.4× faster** end to end (259 vs 1,395 ms per clip).
- **Website:** same outputs as the offline pipeline on 126/126 test clips; 2.57 s mean per request; rejects
  10 low-score clips at 0.55 and is 92.2% correct on the 116 it accepts.
- **Facial expression:** test macro-F1 0.754 ± 0.006 on FER-2013 itself; **not validated on signing faces**
  (developer self-test: 22/43 = 51.2% agreement with the intended expression).

---

## 2. Research Background and Objectives

### 2.1 Problem

Sign languages use the hands and also the face: facial expressions carry emotion and grammar (for example,
question marking). Most recognition systems model the hands only, and published systems that include facial
landmarks embed them in one large feature vector without a matched hand-only baseline, so the face's
contribution is not measured. Pixel-based CNNs and landmark-based sequence models are also usually reported on
different datasets and protocols, so they cannot be compared. The report's Chapter 1–2 (outside this repository,
`Capstone Project_Doc.docx`) develops this with literature.

### 2.2 Research questions (as evaluated)

| RQ | Question | Answered in |
|---|---|---|
| RQ1 | To what extent does adding facial and pose information improve isolated-sign classification compared with hand-only modelling? | §10.2–§10.5 |
| RQ2 | How do ImageNet-pretrained CNN models compare with landmark-based Transformer models in predictive performance and computational efficiency with little training data? | §10.6–§10.8 |
| RQ3 | Can a web prototype process a recorded sign and return a result quickly enough for practical use, while meeting security, privacy, usability and accessibility requirements? | §10.9, §11 |

Objectives (from the report draft, restated to match what was done):

1. Develop controlled hand-only, face-inclusive and pixel-based recognition models (landmark Transformer and
   ImageNet-pretrained CNN) on one dataset.
2. Compare them with top-1/top-5 accuracy, macro precision/recall/F1, confusion analysis, paired statistical
   tests over 5 seeds, model size and computational cost.
3. Implement and evaluate a local record-then-predict web prototype that reports the sign together with the
   facial expression, against criteria for latency, robustness, security, privacy, accessibility and
   reproducibility.

### 2.3 Scope

- **In scope:** ten isolated ASL signs in citation form; open datasets only for training and evaluation (WLASL,
  ASL Citizen, FER-2013); five facial-expression labels (happy, angry, sad, surprise, neutral); a local
  record-then-predict website; CPU deployment.
- **Out of scope:** continuous signing, sentence translation, sign segmentation; question-marker recognition;
  fear and disgust; contextual "sign × emotion" meanings (e.g. REALLY + sad → "doubtful"); participant or user
  studies (decided 5 Nov 2026); training on self-recorded data.

### 2.4 Project timeline

| Period | Work |
|---|---|
| May–Jul 2026 (Capstone 1) | Literature review and proposal. Technical exploration on How2Sign, then WLASL100 and WLASL300 (296 classes). July report draft and methodology for a 10-word WLASL plan (§12.2) |
| 7–10 Oct 2026 | Pivot to the current ten signs; WLASL + ASL Citizen dataset; single-seed baselines (hand 86.5%, face + hand 88.9%) |
| 9 Oct 2026 | Supervisor meeting: reconsider the facial-expression component (feasibility) |
| 22–23 Oct 2026 | 5 modes × 5 seeds, paired statistics, frozen CNN, latency, face-only diagnosis, code audit |
| 29 Oct 2026 | FER-2013 facial-expression pilot |
| 31 Oct – 2 Nov 2026 | Fine-tuned CNN (pre-registered protocol), CPU vs GPU training, latency re-measurement |
| 4–5 Nov 2026 | Developer self-test recordings (150 attempts); decisions on the multimodal website; website consistency check |
| 6 Nov 2026 | CPU vs GPU inference timing; documentation consolidation |
| 14 Nov 2026 | Submission deadline |

---

## 3. Current System Architecture

```mermaid
flowchart TD
    A[Browser: record with webcam<br/>or upload a video] --> B[Flask app.py<br/>validate extension, size, emptiness<br/>save to a fresh OS temp dir]
    B --> C[OpenCV decode<br/>reject undecodable or > 450 frames]
    C --> D[MediaPipe HandLandmarker, VIDEO mode<br/>+ FaceLandmarker for detection reporting]
    D --> E[Hand features 132-d per frame<br/>zero-fill missing frames<br/>pad/truncate to 134 + mask]
    E --> F[Hand-only Transformer<br/>attention pooling → 10 scores]
    F --> G[Top-5 ranked signs<br/>top-1 below 0.55 → 'no sign result']
    C --> I[Facial-expression stage, independent:<br/>16 sampled frames → face crop → 48×48 grey<br/>FER-2013 ResNet-18 → 5 labels, averaged]
    G & I --> P["Plain pairing (src/interpretation.py)<br/>e.g. REALLY · Facial expression: Surprise"]
    D --> H[Detection rates + low-detection warnings]
    P & H --> J[Result page / JSON with per-stage timings<br/>question marker: 'not available']
    J --> K[Temp dir deleted]
```

**Model roles** (decided 5 Nov 2026):

| Role | Model | Why |
|---|---|---|
| Sign recognition (website) | Hand-only Transformer, `outputs/models/custom10/hand_only_transformer/` | Baseline; face + hand gain not significant. This checkpoint is byte-identical to the seed-42 run (`seeds/hand/seed42`): **86.5% test top-1**. The 87.8% figure is the 5-seed mean |
| Facial expression (website) | FER-2013 ResNet-18, seed 44 (`outputs/fer2013/runs/resnet18/seed44/best.pt`, SHA-256 checked at load) | Best validation seed of the selected recipe |
| Face-inclusive sign models | face, face + hand, face + hand + pose Transformers | Answer RQ1; **experimental comparison only**, never shown as an emotion |
| CNNs | Frozen and fine-tuned MobileNetV3-Small | Answer RQ2; not deployed |

"Multimodal" in this project therefore means **hand-based sign + separate facial-expression output**. The face
landmarks inside the sign classifier are a separate research question (RQ1).

**Key modules**

| Module | Responsibility |
|---|---|
| `src/vocabulary.py` | The ten signs, fixed class order, source-annotation mapping and exclusions |
| `src/custom10.py`, `src/config.py` | Sample table, paths, feature-layout slices, feature flags |
| `src/face_features.py`, `src/hand_pose_features.py` | MediaPipe wrappers, hand/pose feature engineering |
| `src/preprocessing/build_custom10_multimodal_features.py` | Fuses face/hand/pose into (134, 1598) tensors + masks |
| `src/dataset.py`, `src/train.py`, `src/tuning.py` | PyTorch dataset, training loop, early stopping, tuning grid |
| `src/models/model_factory.py`, `fusion_variants.py`, `transformer_encoder.py` | Transformer variants per input mode |
| `src/models/cnn_baseline.py` | MobileNetV3-Small frame encoder (frozen / fine-tuned) + Transformer head |
| `src/fer_affect.py`, `src/fer2013_data.py`, `src/fer_labels.py` | FER-2013 models, de-duplication, label set |
| `src/inference.py` | `SignPredictor`: video → landmarks → features → model → ranked signs, timings, detection rates |
| `src/facial_affect.py`, `src/facial_analysis.py`, `src/interpretation.py` | Expression stage on sign clips; status of facial tasks; plain pairing |
| `src/stats.py` | Exact McNemar, signer-cluster bootstrap, Holm, Wilcoxon, Mann-Whitney, Wilson |
| `app.py`, `templates/index.html`, `dashboard/` | Website, JSON API, static dashboard |

---

## 4. Dataset Sources and Composition

### 4.1 Sources and licences

| Source | Role | Content used | Licence / terms |
|---|---|---|---|
| **WLASL** (Li et al., WACV 2020) | Sign clips | 47 clips of the ten glosses; web dictionary/tutorial videos, 320×240–1920×1080, 25–30 fps | C-UDA, computational research use, no redistribution |
| **ASL Citizen** (with ASL-LEX glosses/codes) | Sign clips (main source) | 316 crowd-recorded webcam clips, mostly 640×480 at 30 fps (some 960×540, some 15/25 fps) | Microsoft Research licence: non-commercial research only; no redistribution of the data or modifications; no substantial portion in publications |
| **FER-2013** (Goodfellow et al., 2013, Kaggle) | Facial expression | 48×48 greyscale faces, 5 of 7 classes | Kaggle competition terms; redistribution unclear, so nothing derived from the pixels is committed. **Download page and date still to be recorded** |
| Developer self-recordings | Website self-test only | 150 attempts of the ten signs (4 Nov 2026) | Not a dataset; not used for training or quantitative evaluation; not distributed |

"ASL-Lex" in the original brief is ASL Citizen: ASL-LEX 2.0 is a lexical database without training video; ASL
Citizen is the video corpus labelled with ASL-LEX glosses and codes. Neither WLASL nor ASL Citizen supplies
landmarks or any facial-expression/non-manual annotation; all landmarks are computed in this project.

Videos and every derived array (landmarks, CNN embeddings, FER image arrays) are git-ignored. Clips are expected
at `dataset/videos/<video_id>.mp4`; ASL Citizen is located through the external annotation paths in
`src/config.py`.

### 4.2 Vocabulary mapping and exclusions

`src/vocabulary.py` maps each clip's own source annotation to one of the ten classes. Class order is fixed and is
the same in the sample table, label files, model output layer and predictor.

| id | Display | Class label | WLASL accepted | ASL Citizen accepted (ASL-LEX code) | Included (WLASL + ASL Citizen) | train / val / test |
|---|---|---|---|---|---|---|
| 0 | Sorry | `sorry` | `sorry`, variation 0 | `SORRY` (C_01_020) | 33 (3 + 30) | 18 / 3 / 12 |
| 1 | What | `what` | `what`, variation 0 only | `WHAT1` (D_02_094) | 34 (2 + 32) | 17 / 3 / 14 |
| 2 | Really | `really` | `really`, variation 0 | `REALLY` (B_02_021) | 34 (3 + 31) | 16 / 5 / 13 |
| 3 | Okay | `ok` | `ok`, variation 0 | `OK` (F_03_080) | 35 (4 + 31) | 19 / 6 / 10 |
| 4 | Fine | `fine` | `fine`, variation 0 only | `FINE1` (C_01_043) | 43 (4 + 39) | 22 / 5 / 16 |
| 5 | Wow | `wow` | `wow`, variation 0 | `WOW` (F_01_002) | 37 (6 + 31) | 21 / 4 / 12 |
| 6 | No | `no` | `no`, variation 0 | `NO` (C_03_041) | 36 (6 + 30) | 20 / 5 / 11 |
| 7 | Stop | `stop` | `stop`, variation 0 | `STOP` (D_01_010) | 34 (3 + 31) | 19 / 3 / 12 |
| 8 | Come | `come` | `come`, variation 0 | `COME` (C_03_074) | 34 (4 + 30) | 16 / 5 / 13 |
| 9 | Go | `go` | `go`, variation 0 | `GO` (C_03_056) | 37 (6 + 31) | 17 / 7 / 13 |
| | **Total** | | | | **357 (41 + 316)** | **185 / 46 / 126** |

**Exclusions (6, all WLASL), so that each class holds one sign:**
- *What*: 5 clips of WLASL variation 1 (both palms up, shaken; = ASL Citizen `WHAT2`, a different sign):
  `62964, 62965, 62968, 62970, 69531`. The kept sign is index finger drawn across the open palm (`WHAT1`).
- *Fine*: 1 clip of WLASL variation 1 (a two-handed sign): `21874`.

**Other mapping decisions:** "Okay" is the fingerspelled O-K (`ok` / `OK`), displayed as "Okay"; `ALRIGHT` is not
mapped. Related but different glosses are deliberately not mapped (`COMEHERE`, `COMEOUT`, `GOAHEAD`, `GOTHROUGH`,
`WILLGO`, `LETGO`, `WHATFOR1–3`, `WHATEVER`, `REALLYINTO`, `TRUE`, `SURE`, `NOT`, `NONE`, `NOBIGDEAL`,
`STOPWATCH`; WLASL `come here`, `true`, `real`), recorded in `vocabulary.NOT_MAPPED`. *Come* may be produced
differently across sources (two-handed circling in WLASL, one-handed in some ASL Citizen clips); nothing was
excluded and this is unverified. 10 WLASL clips come from spreadthesign.com (multi-language); WLASL collected them
as ASL, not independently verified.

**Limit:** the variant decisions rest on the annotations plus frame-sheet comparison by a **non-signer**. They need
confirming by an ASL-fluent person; `scripts/make_custom10_review_sheets.py` regenerates the sheets, and a change
is one line in `src/vocabulary.py` followed by re-running the pipeline.

### 4.3 Final composition and signer-disjoint split

Recomputed from `dataset/metadata/custom10_split.csv` on 6 Nov 2026:

| | Train | Val | Test | Total |
|---|---|---|---|---|
| Clips | 185 | 46 | 126 | 357 (+ 6 excluded = 363) |
| Signers (key `source:signer_id`) | 33 | 11 | 13 | 57 |
| WLASL / ASL Citizen clips | 26 / 159 | 11 / 35 | 4 / 122 | 41 / 316 |

- **No signer appears in more than one split** (0, re-checked independently by the audit and on 6 Nov). ASL Citizen
  keeps its own participant-level split; the split is read and verified, never re-drawn.
- **Test signers:** ASL Citizen P6, P9, P15, P17, P18, P22, P35, P42, P47, P48, P49; WLASL signers 39 and 115.
- **Duplicates:** 0 shared SHA-1 hashes. Near-duplicate check with a 512-bit perceptual signature (8×8 average hash
  of 8 frames): 37,616 cross-split pairs, median distance 213 bits; the 21 pairs ≤ 48 bits were reviewed (19 pair
  different words; the 2 same-word pairs show different people in different rooms). No duplicate recording
  crosses a split.
- **Cross-source identity:** WLASL and ASL Citizen use separate ID schemes, so a person in both could not be
  detected (judged low risk, not excluded).
- Classes are roughly balanced (33–43 clips); sources are not (88.5% ASL Citizen). Validation has only 3 clips for
  four of the words. Reported test accuracy is essentially ASL Citizen accuracy (122 of 126 clips).
- **The split is in the repository:** the tracked `dataset/manifest.csv` (363 rows: video ID, signer/participant ID,
  source, URL, split) carries the split for every clip; it agrees with the derived
  `dataset/metadata/custom10_split.csv` on all 357 included clips (checked 6 Nov 2026). `dataset/metadata/` itself is
  git-ignored and is regenerated by `scripts/build_custom10_dataset.py` (§16).

### 4.4 Detection coverage (MediaPipe, frame level)

| Subset | Clips | Hand frames % | Face frames % | Pose frames % | Clips with hands in ≥ 50% of frames | Clips with hands in < 20% |
|---|---|---|---|---|---|---|
| All included | 357 | 43.8 | 99.9 | 100.0 | 31.7% | 9 |
| Train | 185 | 43.9 | 99.8 | 99.9 | 29.2% | 4 |
| Val | 46 | 44.0 | 99.9 | 99.9 | 41.3% | 1 |
| Test | 126 | 43.8 | 99.9 | 100.0 | 31.7% | 4 |
| ASL Citizen | 316 | 41.8 | 99.95 | 99.99 | 25.6% | 9 |
| WLASL | 41 | 60.5 | 99.2 | 99.7 | 78.0% | 0 |

Hands are missing mostly because ASL Citizen clips include rest periods; between the first and last hand
detection, hands are found in 92.4% of frames (`outputs/custom10/detection_summary.json`). *Come*, *Really* and
*Okay* have the lowest coverage. "Hands detected in all 363 clips" means at least one frame per clip.

### 4.5 FER-2013 data (facial-expression pilot)

Local copy: 28,709 / 3,589 / 3,589 images (train/val/test), exactly the sizes of the original Training /
PublicTest / PrivateTest splits ("consistent with", not proven image by image without the original CSV).
Audit (`scripts/audit_fer2013.py`): 35,887 readable 48×48 greyscale images; 1,516 groups of pixel-identical images
(3,369 images; 557 groups span splits, 57 have conflicting classes); 13 blank images.
De-duplication policy: test never changed; copies of test images removed from train/val, copies of val removed
from train; within-split copies kept once if same class, all removed if classes disagree.
**Kept (5 classes): train 22,765, val 2,977, test 3,006.**

| Kept | angry | happy | neutral | sad | surprise |
|---|---|---|---|---|---|
| train | 3,776 | 7,030 | 4,822 | 4,677 | 2,460 |
| val | 458 | 889 | 599 | 649 | 382 |
| test | 491 | 879 | 626 | 594 | 416 |

Fear and Disgust are excluded by decision (Disgust: 436 train / 55 test images; Fear: relevance to signing).
Neutral and surprise are added; surprise carries the known risk that a yes/no-question brow raise resembles it.

### 4.6 Developer self-test recordings

150 attempts by the developer (one non-fluent signer, posed): normal set-up N (50), 45° side angle SA (30), dim
light DL (30), busy background BB (30), final re-check R (10); 43 of the N attempts were performed with an intended
expression. Used only to check that the website behaves sensibly (§10.9). The workbook is kept outside the
repository (`D:\School\Capstone\SelfRecord-Test\Claude outputs\`). Clips are variable frame rate (~24/17 fps).

---

## 5. Data Preprocessing

### 5.1 Landmark track

- **Extraction:** MediaPipe Tasks HandLandmarker (2 hands), FaceLandmarker (1 face, blendshapes off) and
  PoseLandmarker, VIDEO mode, every frame (`scripts/run_custom10_extraction.py`, resume-safe; 363 clips took about
  45–60 min on the laptop CPU). Models: `models/{hand,face,pose}_landmarker.task`.
- **Hand features (132 per frame)** (`src/hand_pose_features.py::HAND_FEATURE_COLUMNS`): for each hand, the 21
  landmarks made wrist-relative and divided by hand size (wrist → middle-finger MCP distance) = 2 × 63 = 126, plus
  per hand wrist velocity, openness (mean wrist-to-fingertip distance / hand size) and a detected flag = 6; left/right
  from MediaPipe handedness.
- **Pose features (32 per frame)** (`POSE_FEATURE_COLUMNS`): 9 upper-body points × 3 = 27, plus left/right wrist
  velocity, shoulder tilt, overall movement and a detected flag.
- **Face:** raw 478 × 3 mesh = 1,434 values. Face modes normalise the mesh (nose-centred, inter-ocular scaled) and
  add frame-to-frame velocity inside the model input path.
- **Fused tensor:** (134, 1598) = face mesh [0:1434] + hand [1434:1566] + pose [1566:1598]; each mode takes its
  slice. Missing detections are **zero-filled, never interpolated**.
- **Length:** padded or truncated to **134 frames** (95th percentile of *train* clip lengths) with a boolean mask.
  18 clips exceed 134 frames (10 train, 3 val, 5 test); only 3 training clips lose any hand frames (5.6% of their
  hand frames); no test clip does.
- **Integrity (verified):** all 357 (features, mask, label) triples open, have shape (134, 1598), are finite, the
  mask marks exactly the first min(frames, 134) frames, padding is exactly zero, and labels agree with the split
  table and vocabulary (`src/custom10.py::check_fused_tensors`, `tests/test_data_integrity.py`).
- **Train/inference parity:** the production extractor reproduces a stored training tensor within 1e-4 (face, hand,
  pose); end-to-end predictions equal offline predictions on 126/126 test clips.
- **Training-time augmentation** (landmark models): Gaussian jitter σ 0.01 per feature and frame, global scale
  N(1, 0.05) per clip, random time masking p 0.3 of 1–8 consecutive steps (attention mask unchanged), ±5° rotation
  of the face mesh for face modes only; no horizontal flip (it would change the signing hand).

### 5.2 CNN track

- 32 frames sampled uniformly per clip; whole frame (no crop) resized to 224 × 224; ImageNet normalisation
  (`src/models/cnn_baseline.py`). Decoding and resizing: 0.10 s per clip.
- **Frozen CNN:** frame embeddings (576-d) cached once (`train_custom10_cnn.py --extract`), so no training-time
  augmentation.
- **Fine-tuned CNN:** clip-consistent augmentation (one random draw per clip, applied to all 32 frames): square crop
  of side U(0.90, 1.00) × frame at a random position, resized back; brightness × U(0.9, 1.1) then contrast ×
  U(0.9, 1.1); temporal cutout p 0.3 of 1–2 of the 32 steps; no rotation, no flip. Measured cutout strength is about
  1.4× the Transformer's (1.41% vs 1.01% of a clip per epoch; protocol §5).

### 5.3 Facial-expression track (FER-2013)

48×48 greyscale scaled to [0, 1]. Small CNN: (x − 0.5)/0.5. ResNet-18: bilinear upsampling to 112×112, grey copied
into 3 channels, ImageNet normalisation. Training augmentation per image: horizontal flip p 0.5, rotation ±10°,
scale 0.9–1.1, brightness and contrast × 0.8–1.2.

**On sign clips** (`src/facial_affect.py`): up to 16 frames sampled uniformly; FaceLandmarker in IMAGE mode; square
crop around the face-mesh box at 1.2× the larger side (set by eye, not tuned); greyscale 48×48; probabilities
averaged over frames with a face.

---

## 6. Model Architectures

### 6.1 Landmark Transformer

`TransformerSequenceEncoder` (`src/models/transformer_encoder.py`): linear projection of the per-frame features →
learned positional embedding → `nn.TransformerEncoder` (**d_model 96, 4 heads, 2 layers, feed-forward 256,
dropout 0.4**) → mask-aware attention pooling → linear classifier (10 classes). Default hyper-parameters:
`model_factory.DEFAULT_HPARAMS`.

| Mode | Model class | Input | Parameters |
|---|---|---|---|
| `hand` | `SingleBranchTransformerSLRModel` | hand 132 | 219,691 |
| `hand_pose` | `SingleBranchTransformerSLRModel` | hand + pose 164 | 222,763 |
| `face` | `SingleBranchTransformerSLRModel` | normalised face mesh + velocity | 482,347 |
| `face_hand` | `JointTransformerFusionSLRModel` | face tokens + hand tokens | 483,563 |
| `face_hand_pose` | `JointTransformerFusionSLRModel` | face tokens + hand/pose tokens | 486,635 |

**Joint fusion:** face and hand(+pose) frames are projected separately, given learned modality-type embeddings,
concatenated into one sequence of 2 × time tokens with positional embeddings, encoded by one shared Transformer
and attention-pooled over all tokens (`src/models/fusion_variants.py`).

### 6.2 ImageNet CNN (pixel track)

torchvision **MobileNetV3-Small** with `IMAGENET1K_V1` weights as a per-frame encoder (576-d embedding), followed by
the **same Transformer head and hyper-parameters** as the landmark models (`max_len` 33).

| Variant | Backbone training | Parameters (trainable) |
|---|---|---|
| Frozen | All backbone weights frozen, eval mode | 1,179,531 (252,523) |
| Fine-tuned | **Every weight trainable**; BatchNorm running statistics frozen at ImageNet values (affine parameters trained); backbone learning rate 0.1 × head | 1,179,531 (1,179,531) |

Weights 4.6 MB. ResNet-18 and EfficientNet-B0 backbones, hand/face crops and a two-branch CNN, planned in the July
methodology, were **not implemented** (§12.2).

### 6.3 Facial-expression models (FER-2013)

| Recipe | Architecture | Parameters | Checkpoint |
|---|---|---|---|
| Small CNN @48×48, from scratch | Four VGG-style blocks (32/64/128/256 channels), global average pooling, dropout 0.3 | 1,173,925 | 4.7 MB |
| **ResNet-18 @112×112 (selected)** | torchvision ImageNet ResNet-18 (`resnet18-f37072fd.pth`), all layers fine-tuned, new 5-way head | 11,179,077 | 44.8 MB |

The two recipes differ in input size **and** pretraining, so this is a comparison of two practical recipes, not
an ablation of pretraining.

---

## 7. Training Configuration

### 7.1 Landmark Transformers (`scripts/train_custom10.py`, `src/train.py`)

| Setting | Value |
|---|---|
| Optimiser | Adam, lr 1e-3, weight decay 1e-3 (L2) |
| Batch | 16 clips |
| Loss | Inverse-frequency class-weighted cross-entropy, label smoothing 0.1 |
| Epochs | ≤ 100; early stopping on validation loss, patience 15; best checkpoint restored |
| Augmentation | §5.1 |
| Seeds | 42, 43, 44, 45, 46 |
| Device | Laptop CPU (primary runs); training is deterministic on this CPU (seed-42 reruns reproduce the original runs exactly) |
| GPU numerics (device comparison) | fp32, cuDNN deterministic, `benchmark=False`, TF32 off |

### 7.2 CNNs

| Setting | Frozen CNN | Fine-tuned CNN |
|---|---|---|
| Head | Same Transformer head (d_model 96, 4 heads, 2 layers, dropout 0.4) | Same |
| Optimiser / loss / batch | Adam; class-weighted CE + label smoothing 0.1; 16 clips | Same; micro-batches with exact gradient accumulation (whole batch on GPU, 2 clips on CPU) |
| Learning rate, weight decay | 1e-3, 1e-3 | **3e-4, 1e-3** (selected on validation, §8.3); backbone 0.1 × head |
| Stopping | Val loss, patience 15, cap 100 | Same |
| Seeds | 42–46 | 42–46 |
| Hardware | Laptop CPU (head only, cached embeddings: 6–15 s per run) | NVIDIA L4 GPU (primary), and laptop CPU (device comparison); test always scored on CPU |

### 7.3 FER-2013 (`scripts/train_fer2013.py`)

Cross-entropy with inverse-frequency class weights from train (angry 1.21, happy 0.65, neutral 0.94, sad 0.97,
surprise 1.85); AdamW, lr 1e-3 (small CNN) / 3e-4 (ResNet-18), weight decay 0.01; batch 128; cosine decay over
≤ 40 epochs; early stopping on validation macro-F1, patience 8; seeds 42, 43, 44; cuDNN deterministic. NVIDIA L4
(24 GB), torch 2.14.1 / CUDA 12.9, Jupyter-only host; 1.0–1.8 min per small-CNN run, 5.1–5.5 min per ResNet-18 run.
Nothing was tuned.

---

## 8. Experimental Design

All sign experiments share the **same 126-clip test set from 13 unseen signers**, the same split file, labels,
seeds (42–46), stopping rule and metrics. `tests/test_reported_metrics.py` fails if any run's saved predictions
cover a different set of clips.

| # | Experiment | Design | Script → output |
|---|---|---|---|
| E1 | Baseline reproduction | Rerun the original single-seed models with seed 42 | `run_custom10_seeds.py` |
| E2 | Input-modality comparison (RQ1) | 5 modes × 5 seeds, identical recipe | `run_custom10_seeds.py` → `outputs/models/custom10/seeds/` |
| E3 | Face-only failure diagnosis | Curves, input checks, linear probes (sign and signer ID), standardised-input retraining (3 seeds) | `diagnose_face_only.py` → `outputs/custom10/face_only_diagnosis.json` |
| E4 | Missing-hand robustness | Remove 25/50/75% of hand-detected frames (fixed RNG, paired across models) and blank the face; no retraining | `analyze_missing_data.py` → `outputs/custom10/robustness/` |
| E5 | Frozen CNN vs Transformer (RQ2) | 5 seeds; post-hoc patience-30 sensitivity check | `train_custom10_cnn.py` |
| E6 | Fine-tuned CNN vs Transformer (RQ2) | Pre-registered protocol; matched tuning grid; 5 seeds; GPU-trained, CPU-scored | `train_custom10_cnn_finetune.py`, `evaluate_custom10_cnn_finetune.py` |
| E7 | Training device | Hand, face + hand and fine-tuned CNN each trained 5× on CPU and 5× on GPU | `run_custom10_grid.py`, `analyze_custom10_devices.py` |
| E8 | Computational cost | Latency, throughput, memory per pipeline; CPU vs GPU inference | `benchmark_latency.py`, `summarize_latency_device.py` |
| E9 | FER-2013 pilot | 2 recipes × 3 seeds; selection on validation, saved before one test pass | `train_fer2013.py`, `evaluate_fer2013.py` |
| E10 | Expression stage isolation | 126 test clips with the stage off and on | `check_facial_affect_isolation.py` |
| E11 | Website consistency | 126 test clips uploaded to the running website vs the offline pipeline | `check_web_parity.py` → `outputs/custom10/web_parity/` |
| E12 | Website self-test | 150 developer recordings through the website (exploratory) | workbook outside the repo |

### 8.1 Tuning budget (identical for both RQ2 families, `src/tuning.py`)

Learning rate {3e-4, 1e-3} × weight decay {1e-4, 1e-3}, 5 seeds each, trained with `--skip-test`. Rule fixed in
advance: highest mean validation macro-F1; the default (1e-3, 1e-3) is kept unless beaten by more than 0.01.
`scripts/select_custom10_configs.py` refuses to run if any grid run has test results and writes
`outputs/custom10/cnn_finetune/selection.json` once; only the selected configuration is scored on test, once.

| Configuration (lr, wd) | Hand Transformer mean val F1 | Fine-tuned CNN mean val F1 |
|---|---|---|
| 1e-3, 1e-3 (default) | **0.966** (selected) | 0.546 |
| 1e-3, 1e-4 | 0.971 (within 0.01 of default) | 0.332 |
| 3e-4, 1e-3 | 0.949 | **0.562** (selected) |
| 3e-4, 1e-4 | 0.955 | 0.520 |

Validation scores are optimistically biased: the same 46 clips (11 signers) serve early stopping and selection.

### 8.2 What remains different between the CNN and the Transformer

(a) 32 sampled frames vs up to 134; (b) the CNN sees the whole frame (signer, clothing, room), the Transformer only
hand geometry; (c) the fine-tuned CNN's temporal cutout is about 1.4× stronger. The comparison is between two
pipelines, not two encodings of the same information.

### 8.3 Leakage safeguards

Signer-disjoint split; test clips never uploaded to the GPU host (GPU bundles contain train and val only, and the
training scripts refuse data containing test); selection files written before any test result; FER-2013 test split
never modified, never uploaded, evaluated once; only ImageNet weights, never a FER-pretrained checkpoint.

---

## 9. Evaluation Methodology

### 9.1 Metrics

Top-1 and top-5 accuracy; macro precision, recall and F1 (each class weighted equally; scikit-learn conventions,
zero when undefined); per-class F1; confusion matrices (counts, per seed and summed over seeds); parameters and
checkpoint size; latency (mean, median, p95), clips/s, peak RSS. Top-5 saturates with 10 classes (≥ 98% for every
working model), so conclusions rest on top-1 and macro-F1. FER-2013: macro-F1 (primary), accuracy with Wilson 95% CI,
per-class recall, confusion matrix.

### 9.2 Statistical tests (`src/stats.py`, all on the same 126 test clips)

1. **Primary: signer-cluster paired bootstrap** (10,000 resamples of the 13 test signers with all their clips) of
   the seed-averaged accuracy difference. A 95% CI excluding 0 counts as evidence. **Holm correction** across the 6
   comparisons against hand-only.
2. **Exact McNemar per seed** (seed k vs seed k): consistency check (assumes independent clips).
3. **Wilcoxon signed-rank on the 5 per-seed accuracies:** with n = 5 the smallest two-sided p is 0.0625, so it
   cannot reach 0.05; reported only to show that.
4. **Mann-Whitney U, 5 vs 5 seeds** for the device effect across training runs (smallest attainable p 0.008), Holm
   over 3 models.
5. **Wilson 95% intervals** for proportions (self-test, FER accuracy).

SciPy implements the tests; statsmodels is not used.

### 9.3 Computational measurements

`scripts/benchmark_latency.py`: each pipeline in its own process, raw video → prediction; 30 clips after 2 warm-up
clips; decode / features / model / end-to-end times per clip; whole-system load logged. Laptop: AMD Ryzen 7 5800H
(8 cores / 16 logical), 16 GB RAM (15.4 GB usable), Windows 11, 8 torch threads, mains power. Cloud: gpu-2c-l4-1g
(4-core AMD EPYC 7R13, NVIDIA L4, Linux).

### 9.4 Website evaluation

Consistency (E11): configuration hashes (`/api/health` vs files on disk) and every response field compared with the
offline pipeline; repeat requests. Functional: automated route tests (`tests/test_app.py`). Self-test (E12):
exploratory, single signer, Wilson intervals; not a measure of model accuracy.

---

## 10. Experimental Results

### 10.1 Baseline reproduction

Seed-42 reruns reproduced the original single-seed models exactly: hand 86.51% / macro-F1 0.8640, best epoch 50;
hand + pose 86.51%; face 10.32%; face + hand 88.89% / F1 0.8814.

### 10.2 Input-modality comparison (RQ1), mean ± SD over 5 seeds

Source: `outputs/custom10/analysis/summary.md` (generated by `scripts/analyze_custom10_seeds.py`).

| Mode | Top-1 | Top-5 | Macro-P | Macro-R | Macro-F1 | Params | Train time (s) |
|---|---|---|---|---|---|---|---|
| hand (baseline) | 0.878 ± 0.011 | 0.994 ± 0.009 | 0.883 ± 0.011 | 0.879 ± 0.011 | 0.876 ± 0.011 | 219,691 | 91 |
| hand + pose | 0.868 ± 0.016 | 0.990 ± 0.010 | 0.871 ± 0.019 | 0.869 ± 0.017 | 0.864 ± 0.017 | 222,763 | 115 |
| face | 0.103 ± 0.017 | 0.517 ± 0.024 | 0.010 ± 0.002 | 0.100 ± 0.000 | 0.019 ± 0.003 | 482,347 | 37 |
| face + hand | **0.905 ± 0.024** | 0.990 ± 0.010 | 0.907 ± 0.027 | 0.904 ± 0.026 | **0.901 ± 0.027** | 483,563 | 301 |
| face + hand + pose | 0.856 ± 0.018 | 0.984 ± 0.006 | 0.859 ± 0.017 | 0.852 ± 0.017 | 0.850 ± 0.018 | 486,635 | 297 |

Per seed (test top-1, seeds 42/43/44/45/46): hand .865/.889/.889/.873/.873 · hand + pose .865/.881/.889/.857/.849 ·
face .103/.103/.103/.079/.127 · face + hand .889/.873/.929/.905/.929 · face + hand + pose .873/.865/.857/.857/.825
(`outputs/custom10/analysis/seed_runs.csv`).

### 10.3 Paired comparisons against hand-only

| Comparison (other − hand) | Mean diff | 95% signer-cluster CI | Bootstrap p | Holm p | McNemar p per seed (other-only / hand-only correct) |
|---|---|---|---|---|---|
| face + hand | +0.027 | [−0.000, +0.057] | 0.060 | 0.181 | 0.55 (7/4), 0.77 (5/7), 0.18 (7/2), 0.42 (9/5), 0.065 (9/2) |
| hand + pose | −0.010 | [−0.040, +0.020] | 0.553 | 0.553 | all ≥ 0.58 |
| face + hand + pose | −0.022 | [−0.059, +0.013] | 0.242 | 0.484 | all ≥ 0.24 |
| face only | −0.775 | [−0.823, −0.721] | < 0.001 | < 0.001 | all < 0.001 |
| Frozen CNN | −0.670 | [−0.744, −0.592] | < 0.001 | < 0.001 | all < 0.001 |
| Fine-tuned CNN | −0.473 | [−0.548, −0.391] | < 0.001 | < 0.001 | all < 0.001 |

**Reading:** face + hand has the best mean and wins in 4 of 5 seeds, but no test shows a difference from hand-only
at α = 0.05; adding pose does not help. With 126 clips from 13 signers, a 2–3 point effect is near the detection
limit. This agrees with the earlier WLASL300 study (296 classes), where adding face *lowered* accuracy (§12.1).

### 10.4 Per-class F1 (mean over 5 seeds) and confusions

| Mode | Sorry | What | Really | Okay | Fine | Wow | No | Stop | Come | Go |
|---|---|---|---|---|---|---|---|---|---|---|
| hand | .947 | **.731** | .909 | .887 | .958 | .887 | .902 | **.768** | .812 | .956 |
| face + hand | .985 | **.764** | .950 | .855 | .952 | .878 | .855 | .889 | .883 | 1.000 |
| hand + pose | .976 | **.703** | .881 | .857 | .936 | .903 | .759 | .810 | .829 | .985 |
| face + hand + pose | .977 | .753 | .877 | .806 | .962 | .821 | .797 | **.706** | .834 | .971 |

*What* is the weakest sign in every mode. Most frequent confusions summed over seeds (630 test predictions):
hand-only What→Stop (8), No→Okay (7), Stop→What (7), Really→Go (6); face + hand What→Fine (7), What→Come (6),
No→Okay (6). Matrices: `outputs/custom10/analysis/confusion_<group>.csv`; per seed
`outputs/models/custom10/seeds/<mode>/seed<k>/test_confusion_matrix.csv`; SDs in `per_class_f1.csv`.
**No figure files exist yet;** they can be drawn from these CSVs without retraining.

### 10.5 Missing-hand robustness and face-only diagnosis

Stress test (top-1, mean ± SD over 5 seeds; `outputs/custom10/robustness/stress_test.csv`):

| Model | 0% dropped | 25% | 50% | 75% | Face removed |
|---|---|---|---|---|---|
| hand | 0.878 ± 0.011 | 0.871 ± 0.015 | 0.810 ± 0.035 | 0.567 ± 0.065 | — |
| hand + pose | 0.868 ± 0.016 | 0.865 ± 0.027 | 0.852 ± 0.027 | 0.735 ± 0.045 | — |
| face + hand | 0.905 ± 0.024 | 0.898 ± 0.020 | 0.883 ± 0.029 | 0.832 ± 0.039 | 0.729 ± 0.053 |
| face + hand + pose | 0.856 ± 0.018 | 0.844 ± 0.012 | 0.844 ± 0.012 | 0.741 ± 0.025 | 0.846 ± 0.015 |

Extra modalities add **robustness, not clean accuracy**: at 75% loss hand-only falls 31 points, face + hand 7,
hand + pose 13. Drops are random frames; contiguous misses were not simulated. Observational subgroups
(`accuracy_by_subgroup.csv`): short clips (≤ 60 frames, 59 clips, 8 signers) are less accurate (hand 0.807);
the 4 WLASL test clips are too few for any claim (hand 0.500).

Face-only diagnosis (`face_only_diagnosis.json`): the face-only Transformer cannot fit the training set (max train
accuracy 11–16%); clip-to-clip differences in the normalised mesh are tiny (within-clip SD 0.030, between-clip SD of
the clip mean 0.062, overall SD ≈ 0.46). Linear probes: sign from face mesh 23.8% test (30/126 vs chance 10%,
binomial p ≈ 6 × 10⁻⁶), from 19 engineered face features 24.6%, from hand 85.7%; **signer ID** (5-fold CV, 29
signers) from face mesh **79.0%**, engineered face 67.5%, hand 7.9%, chance 3.4%. Train-standardised input raises
face-only train accuracy to 53–56% but test only to 13.5% / 17.5% / 15.9%. Conclusion: an optimisation problem
specific to the raw mesh plus, more fundamentally, little sign-specific facial information beyond identity in
citation-form signs.

### 10.6 CNN vs Transformer (RQ2)

| Model | Top-1 | Top-5 | Macro-F1 | Train acc (best ckpt) | Δ top-1 vs hand Transformer [95% CI] |
|---|---|---|---|---|---|
| Landmark Transformer (hand) | 0.878 ± 0.011 | 0.994 ± 0.009 | 0.876 ± 0.011 | 1.00 (all seeds) | — |
| **Fine-tuned** MobileNetV3-Small + Transformer head | 0.405 ± 0.050 | 0.879 ± 0.009 | 0.391 ± 0.054 | 0.995–1.00 | −0.473 [−0.548, −0.391], Holm p < 0.001 |
| Frozen MobileNetV3-Small + Transformer head | 0.208 ± 0.064 | 0.714 ± 0.126 | 0.176 ± 0.091 | 0.78–0.84 (seed 45: 0.09) | −0.670 [−0.744, −0.592], Holm p < 0.001 |

- McNemar is significant on every seed for both CNNs: the fine-tuned CNN gets 3–5 clips right that the Transformer
  misses; the Transformer gets 54–70 right that it misses.
- Fine-tuning vs freezing (secondary): +0.197 [+0.148, +0.245], bootstrap p < 0.001.
- **Fine-tuned per seed:** test top-1 .341/.381/.421/.405/.476, macro-F1 .313/.374/.404/.398/.464; best epoch
  41/37/48/56/68; validation 0.48–0.65. It memorises the 185 training clips and transfers only partly to unseen
  signers. Per-class F1 0.10 (*Come*) to 0.57 (*Go*, *Wow*). A 100-epoch diagnostic run's validation loss was still
  falling at epoch 93, so patience 15 may cut the CNN short (a protocol limitation, not tuned after test).
- **Frozen per seed:** .262/.254/.198/.103/.222. Seed 45 collapsed (validation loss sat at ≈ ln 10 and early
  stopping picked epoch 2); without it the mean is 0.234. Post-hoc patience-30 check (decided from validation
  behaviour): .262/.254/.262/.278/.222 = 0.256 ± 0.021, macro-F1 0.237 ± 0.027; still ~62 points below.
- CPU/GPU inference parity of the fine-tuned CNN: 0 of 46 validation predictions differ per seed; max probability
  difference ≤ 4.2 × 10⁻⁶.

### 10.7 Training device (CPU-trained vs GPU-trained)

| Model (selected configuration) | CPU-trained top-1 | GPU-trained top-1 | GPU − CPU [95% CI] | Mann-Whitney p (Holm over 3) |
|---|---|---|---|---|
| Hand Transformer (1e-3, 1e-3) | 0.878 ± 0.011 | 0.881 ± 0.027 | +0.003 [−0.014, +0.022] | 1.00 (1.00) |
| Face + hand Transformer | 0.905 ± 0.024 | 0.863 ± 0.020 | −0.041 [−0.065, −0.020] | 0.036 (0.107) |
| Fine-tuned CNN (3e-4, 1e-3) | 0.417 ± 0.061 | 0.405 ± 0.050 | −0.013 [−0.039, +0.017] | 0.67 (1.00) |

The RQ2 gap is the same on either device. Face + hand's GPU runs are 4.1 points lower: across training runs this is
weak evidence (p 0.107 after Holm), but the swing is larger than face + hand's +2.7-point advantage, and on GPU face +
hand (0.863) is *below* hand-only (0.881). The CPU-trained Transformer reruns reproduce the original runs exactly
(same best epoch, 0 of 126 predictions differ). Source: `outputs/custom10/analysis/device_comparison.md`.

### 10.8 Computational cost

**Per pipeline, laptop CPU, 1 Nov 2026, 30 test clips (mean 72 frames), ms per clip, mean (p95)**
(`outputs/custom10/latency/summary.md`):

| Pipeline | Detectors | Params (trainable) | Weights MB | Decode | Features | Model | **End-to-end** | Clips/s | Peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| hand (production model) | hand | 219,691 (219,691) | 0.9 | 71 (122) | 1,321 (2,349) | 3 (3) | **1,395 (2,430)** | 0.72 | 995 |
| hand, as the app runs it | hand + face (reported only) | 219,691 | 0.9 | 71 (123) | 2,032 (3,572) | 2 (3) | 2,106 (3,658) | 0.47 | 1,049 |
| face + hand | face, hand | 483,563 | 1.9 | 69 (120) | 2,005 (3,305) | 4 (4) | 2,078 (3,385) | 0.48 | 1,008 |
| face + hand + pose | face, hand, pose | 486,635 | 1.9 | 69 (116) | 2,853 (4,768) | 4 (4) | 2,926 (4,846) | 0.34 | 1,098 |
| Frozen CNN | none | 1,179,531 (252,523) | 4.6 | 69 (110) | 187 (252) | 2 (2) | **257 (366)** | 3.89 | 1,161 |
| Fine-tuned CNN | none | 1,179,531 (1,179,531) | 4.6 | 68 (111) | 189 (263) | 2 (2) | **259 (376)** | 3.86 | 1,153 |

More than 94% of landmark-pipeline time is MediaPipe; the Transformer takes 2–4 ms. Each extra detector adds about
0.7 s (face) or 0.9 s (pose). Landmarker start-up after the first: ~24 ms (hand), ~20 ms (face), ~85 ms (pose).
Absolute CPU times vary ~10% between sessions (22 Oct session: hand 1,267 ms, frozen CNN 234 ms); the 5.4× ratio is
stable.

**Training cost** (`device_comparison.md`):

| Model | CPU s/epoch | CPU s/run, mean (epochs) | GPU s/epoch | GPU s/run, mean (epochs) | GPU speed-up per epoch |
|---|---|---|---|---|---|
| Hand Transformer | 1.80 | 91 (40–65) | 0.39 | 22 (39–84) | 4.7× |
| Face + hand Transformer | 4.51 | 337 (57–100) | 0.60 | 35 (46–75) | 7.6× |
| Fine-tuned CNN | 110.9 | 8,384 = 2.3 h (54–100) | 5.41 | 352 = 5.9 min (52–83) | 20.5× |
| Frozen CNN (head only) | — | 6–15 s | — | — | — |

GPU CNN grid: 20 runs, 1.71 h of compute (≈ RM8.6 at RM5.04/h). MediaPipe extraction of 363 clips: about 45–60 min.

**CPU vs GPU inference, website pipeline (sign + expression), 6 Nov 2026, 30 validation clips**
(`outputs/custom10/latency_device/summary.md`), ms per clip, mean (p95):

| Stage | Laptop CPU | Cloud CPU | Cloud GPU: models | Cloud GPU: models + MediaPipe |
|---|---|---|---|---|
| Video decoding | 77 (162) | 78 (154) | 80 (144) | 79 (145) |
| Hand + face landmarks (MediaPipe) | 2,535 (3,941) | 2,788 (4,461) | 2,789 (4,483) | 1,401 (1,894) |
| Sign model | 2 (3) | 2 (3) | 4 (6) | 3 (3) |
| Expression: face detection + crop | 182 (213) | 190 (213) | 182 (195) | 104 (166) |
| Expression: ResNet-18 | 67 (78) | 104 (118) | 4 (4) | 4 (4) |
| **End-to-end** | **2,864 (4,277)** | **3,162 (4,891)** | **3,058 (4,796)** | **1,591 (2,191)** |
| Speed-up vs cloud CPU (median per-clip ratio) | — | 1 | 1.03× | 2.05× |

Moving only the neural networks to the GPU saves ~3% because MediaPipe dominates; MediaPipe's GPU delegate (Linux
only) halves the time. GPU-MediaPipe landmarks were **timed only; their equivalence with CPU outputs was not checked**.
Other pipelines on the same clips: hand-only sign 1,727 / 1,897 / 1,881 / 791 ms; fine-tuned CNN 260 / 225 / 170 ms.

**FER-2013 models on CPU:** one face crop, batch 1, median / p95: small CNN 2.4 / 3.0 ms, ResNet-18 9.9 / 10.8 ms.

### 10.9 Facial expression (FER-2013 pilot) and prototype results

| Recipe | Val macro-F1 | **Test macro-F1** | Test accuracy |
|---|---|---|---|
| Small CNN @48 | 0.720 ± 0.018 | 0.737 ± 0.016 | 0.745 ± 0.015 |
| **ResNet-18 @112 (selected)** | **0.747 ± 0.001** | **0.754 ± 0.006** | **0.763 ± 0.006** |

Deployed seed 44: test macro-F1 0.761, accuracy 0.769 (Wilson 0.754–0.784, n = 3,006). Per-class recall
(ResNet-18): angry 0.689, happy 0.884, neutral 0.731, sad 0.608, surprise 0.863; sad is the weakest (22% of sad faces
called neutral). Not comparable with published FER-2013 results (7 classes, no de-duplication). Closed set: Disgust
images are called angry 69%; Fear is spread over sad 35%, angry 24%, surprise 22%. CPU re-evaluation matches GPU
validation (macro-F1 within 0.0004). Full tables: `fer2013_results.md`.

**On sign-test clips (no ground truth):** labels neutral 57%, angry 25%, sad 14%, happy 4%, surprise 0%; 79% of clips
get their signer's usual label (vs 57% if all were "neutral") — the output follows the **person**, not the sign.
With the stage on, the full ranked sign output is identical on 126/126 clips; it adds a median 0.24 s per clip.

**Website consistency (5 Nov, 126 test clips):** configuration 8/8 match; top-1, ranked labels, frames, detection
rates, accept/reject, expression and interpretation identical on 126/126; score differences 0.0; repeat requests 5/5
identical. Website: 86.5% raw top-1, 10 rejected at 0.55, **92.2% correct on the 116 accepted**; request time 2.565 s
mean / 2.413 s median / 3.92 s p95, of which the expression stage 0.27 s (`outputs/custom10/web_parity/summary.json`).

**Rejection threshold 0.55** (rescored from saved predictions): hand-only rejects 10 (8 wrong, 2 correct), accuracy
on accepted 86.5% → 92.2%; face + hand rejects 5 (3 wrong, 2 correct), 88.9% → 90.9%. Confident errors are not caught.

**Developer self-test (exploratory, one signer, posed):**

| Condition | n | Sign raw top-1 (Wilson 95%) | Accepted correct / wrong / rejected |
|---|---|---|---|
| N | 50 | 78.0% (64.8–87.2) | 34 / 8 / 8 |
| SA (45°) | 30 | 53.3% (36.1–69.8) | 16 / 9 / 5 |
| DL (dim) | 30 | 63.3% (45.5–78.1) | 19 / 9 / 2 |
| BB (busy background) | 30 | 66.7% (48.8–80.8) | 18 / 8 / 4 |
| R | 10 | 60.0% (31.3–83.2) | 6 / 3 / 1 |

Face + hand on the same clips (offline): 78.0 / 53.3 / 80.0 / 73.3 / 60.0% — not evidence that the face helps.
Expression (N, 43 attempts with an intended expression): **22/43 = 51.2% (Wilson 36.8–65.4%)**; happy 8/10,
neutral 10/11, angry 4/9, sad 0/6, surprise 0/7. Dim light → "sad" on 29/30 clips; busy background "sad" 17/30;
normal light "sad" 0/50: the output appears biased by lighting.

**Latency against the July proposal's pre-set thresholds** (median ≤ 2.0 s, p95 ≤ 3.0 s, ≥ 15 frames/s, ≥ 95%
valid clips processed). Computed on 6 Nov 2026 from the saved per-clip timings; no new runs:

| Pipeline (data) | Median | p95 | Frames/s (median; min) | Thresholds met |
|---|---|---|---|---|
| Hand-only sign model (1 Nov, 30 test clips) | 1.261 s | 2.430 s | 44.4; 25.9 | all |
| Hand model as the app runs it, with face reporting (1 Nov) | 1.978 s | 3.658 s | 29.2; 17.6 | median, fps; **p95 not met** |
| Website request, sign + expression (5 Nov, 126 test clips, machine not idle) | 2.413 s | 3.922 s | — | **median and p95 not met** |
| Website pipeline, laptop idle (6 Nov, 30 val clips) | 2.735 s | 4.277 s | 24.9; 18.5 | fps only |
| Fine-tuned CNN (1 Nov) | 0.237 s | 0.376 s | 234; 60 | all |

All 126 website test clips were processed without error (100%), and the automated suite has 0 failures.

---

## 11. Web Prototype Implementation

| Aspect | Implementation | Evidence |
|---|---|---|
| Routes | `GET /`, `POST /predict` (form), `POST /api/predict` (JSON, used by the recorder), `POST /clear-history`, `GET /api/health` (model status + configuration: checkpoint SHA-256s, mode, label order, sequence length 134, threshold, top-k, max frames, git commit), `GET /dashboard/` | `app.py` |
| Input | Browser recording (MediaRecorder, WebM) or upload; extensions .mp4/.mov/.avi/.mkv/.webm; non-empty; ≤ 100 MB; decodable; ≤ 450 frames | `app.py`, `tests/test_app.py` |
| Output | Interpretation line first ("REALLY · Facial expression: Surprise"); top-5 ranked signs with "model score" (noted as uncalibrated; an out-of-vocabulary sign still gets ten scores); hand/face detection rates and warnings; per-stage timing; facial panel (expression scores; question marker "not available") | `templates/index.html`, `src/interpretation.py` |
| Threshold | `MIN_CONFIDENCE = 0.55`: below it "no sign result", asking to record again; the expression stays in the facial panel | `app.py` |
| No face | "Facial expression: no face detected"; expression model off → "not available" | `src/interpretation.py` |
| Missing hands | A video with no hands returns a prediction plus a "Hand detected in only 0% of frames" warning, not an error | `tests/test_app.py` |
| Errors | missing file 400, wrong type 415, empty 400, too large 413, undecodable or over-long 422, inference failure 500, model missing 503 | `tests/test_app.py` |
| Concurrency | Predictions serialised by a lock (Flask's dev server is threaded; the predictor is not thread-safe); the test fails without the lock | `test_concurrent_requests_are_serialized` |
| Privacy | Each upload in a fresh OS temp directory, deleted on success and every failure path; history in memory only; no video or result sent anywhere by the app; host 127.0.0.1. 🟡 MediaPipe itself logged failed attempts to send usage telemetry ("clearcut uploader") — content and opt-out **not yet checked** | `tests/test_app.py` |
| Security | No user-supplied paths; Jinja autoescaping; `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`; `debug=False`. **Not implemented:** authentication, CSRF protection, request-rate limiting, content-based (magic-byte) file-type checking (`filetype` is installed but unused) | `app.py` |
| Accessibility | Labelled controls, ARIA live status, `role=alert` errors, focus outlines, keyboard operation, dark mode, reduced motion. 🟡 not checked with a screen reader or by users | `templates/index.html` |
| Dashboard | Static single-page app at `/dashboard/`: "Learn With Me!" (sign videos; `dashboard/assets/videos/` is git-ignored), "Test Yourself" (webcam/upload via `/api/predict`), "Findings" (model comparison, how the model works, CPU vs GPU), data in `dashboard/js/data/` | `dashboard/` |
| Feature flags | `SLR_FACIAL_AFFECT=0` website sign-only; `SLR_REPORT_FACE=0` skip face detection for reporting (~0.55 s saved); `SLR_INFERENCE_PROFILE=wlasl300` archived model; `SLR_MEDIAPIPE_DELEGATE` | `src/config.py` |
| Not implemented | Continuous real-time interpretation (by design: record-then-predict); question marker; contextual sign × emotion meanings | — |
| Open | 🟡 browser-camera functional tests on the final website; face-free screenshots of the result cards (crop out the webcam preview; no ASL Citizen frames, by licence) | — |

---

## 12. Technical Decisions and Rationale

### 12.1 Research history (how the project reached its current design)

| Stage | What was done | Outcome / why it changed |
|---|---|---|
| How2Sign (Milestones 1–4, Jul 2026) | Facial landmark extraction (478-point mesh, 19–20 engineered features), hand/pose pipeline, (frames, 184) fusion | How2Sign has no gloss labels in this repository; only a keyword-derived sentence category. Abandoned for a corpus with gloss labels |
| WLASL100 → WLASL300 (Milestones 5–7, Jul 2026) | 5,101 metadata instances, 1,872 downloaded (36.7%; most YouTube links dead), 1,551 extracted; 296 classes; signer-safe split 1,043 / 202 / 300; BiLSTM baselines, then Transformer ablation A–H; Flask + webcam demo | Hand-only Transformer 27.33% top-1 / 55.00% top-5 beat every face-inclusive variant (best face model 24.33%; joint fusion 16.00%). An earlier positive facial result came from comparing an unregularised BiLSTM against a regularised Transformer and did not survive a controlled ablation. ~3.5 training clips per class was too little |
| 20-clip demo set (21 Jul) | Self-recorded clips of 10 WLASL300 words | 50% top-1 / 70% top-5; viewpoint gap (front 62.5%, side 0/4) |
| July methodology (Capstone 1 report) | Planned a 10-word WLASL subset (eat, family, …), three CNN backbones, two Transformers, single seed | Superseded by the ten-sign WLASL + ASL Citizen design (§12.2) |
| Ten-sign dataset (7–10 Oct) | WLASL + ASL Citizen, 357 clips | ~19 training clips per class; signer-disjoint test with 13 signers |
| Facial expression (9–29 Oct) | Supervisor asked to reconsider facial expression; feasibility study; then FER-2013 pilot | Affect is feasible as a separate classifier; question marking stays unimplemented (no labelled signer data) |
| Multimodal website (5 Nov) | Hand-only sign + separate expression, plain pairing, threshold 0.55; no participant testing; own recordings for self-test only | Decisions by the author, 5 Nov 2026 |

The WLASL300 artefacts remain in `outputs/models/wlasl300_*`; the WLASL300 videos and metadata are no longer present,
so the archived model loads only after that metadata is restored (`SLR_INFERENCE_PROFILE=wlasl300`). Its 27.3% is a
different task and must not be compared directly with the ten-sign results.

### 12.2 July methodology (report draft) vs what was implemented

The Capstone 1 report (`Capstone Project_Doc.docx`, Chapters 1–3) still describes the July plan. Differences:

| Item | July methodology | Implemented |
|---|---|---|
| Vocabulary | eat, family, improve, like, meet, more, want, white, work, yes | Sorry, What, Really, Okay, Fine, Wow, No, Stop, Come, Go |
| Data | WLASL only; 75 candidates → 62 clips, 27 signers; split 31 / 18 / 13 | WLASL + ASL Citizen; 363 → 357 clips, 57 signers; split 185 / 46 / 126 (33 / 11 / 13 signers) |
| CNN | MobileNetV3-Small, ResNet18, EfficientNet-B0; 16 hand/face-cropped frames; attention-pooling head; frozen then last 2 blocks unfrozen; batch 4; patience 6 | MobileNetV3-Small only; 32 whole frames; same Transformer head as the landmark models; frozen **and** fully fine-tuned (BN stats frozen, backbone 0.1× lr); batch 16; tuned grid; patience 15 |
| CNN face variants M1/M2 | Two-branch gesture + face CNN, face-only CNN | Not implemented; facial contribution tested with landmarks (5 modes) |
| Transformer | d_model 64; 117 steps; ≤ 60 epochs; batch 4; patience 10; L1 hand vs L2 face+hand+pose | d_model 96, ff 256; 134 steps; ≤ 100 epochs; batch 16; patience 15; 5 modes |
| Seeds and statistics | Seed 42 only; exact McNemar on 13 test clips | Seeds 42–46; signer-cluster bootstrap (primary), Holm, McNemar per seed, Wilcoxon, Mann-Whitney |
| Hardware | CPU only, no GPU | Laptop CPU for deployment and most training; cloud NVIDIA L4 for the fine-tuned CNN, FER-2013 and device comparisons |
| Facial expression | Not classified (face only as an input modality) | FER-2013 classifier, shown next to the sign in the website |
| Upload security | `filetype` content check, rate limiting | Extension + decode + size/frame limits; no content sniffing, no rate limiting |
| Statistics software | SciPy and statsmodels | SciPy only |
| Self-recorded data | 20 videos for deployment validation | 150 developer attempts, website self-test only |

### 12.3 Key design decisions

| Decision | Rationale |
|---|---|
| Landmarks over pixels for the sign | Hand landmarks discard signer, clothing and room; with 185 training clips from 33 signers the pixel model learns those instead (CNN train ≈ 100%, test 40.5%) |
| Small Transformer (d_model 96, 2 layers) | Few training clips; attention pooling over a masked sequence handles variable length and zero-filled frames |
| Zero-fill missing detections, no interpolation | Keeps training and inference identical and avoids inventing hand positions; the mask and the stress test cover its effect |
| Signer-disjoint split, ASL Citizen's own participant split | Test must measure unseen signers; face features identify signers at 79% |
| 5 seeds and signer-cluster bootstrap | Single runs differ by up to 6 points; clip-level tests ignore within-signer correlation |
| Hand-only model in the website | Face + hand gain not significant and smaller than the device swing; simpler explanation: hands → sign, face → expression |
| Plain pairing, no contextual meaning | No validated sign × emotion table exists |
| Threshold 0.55 | Rescored on saved predictions: rejects 8 wrong and 2 correct of 126 |
| Landmarkers created per request | VIDEO-mode tracking state would leak between uploads and diverge from the offline pipeline; start-up is only 2–5% of the time |
| Question excluded from the affect label set | A question is grammatical, not an emotion; mixing them makes angry/question confusions uninterpretable |
| Fear and Disgust excluded; neutral and surprise added | Disgust has too few images; fear judged less relevant; most signer faces are neutral |
| GPU used only off-line, test never uploaded | Leakage control; deployment stays on CPU |

### 12.4 Problems found by the 23 Oct code audit, and fixes

| # | Finding | Resolution |
|---|---|---|
| R1 | Training tensors were never opened by any check | `check_fused_tensors` + tests; 0 problems |
| R2 | No guard against train/inference feature skew | Feature-parity regression test |
| R3 | Report numbers not mechanically traceable | `tests/test_reported_metrics.py` (re-derives every metric from saved predictions) + `experiment_summary.json` |
| R4 | Robustness to 43.8% hand coverage unknown | Missing-hand stress test (§10.5) |
| R5 | Frozen-CNN seed 45 collapsed | Investigated; post-hoc patience-30 check reported separately |
| R6 | Threaded Flask server, non-thread-safe predictor | Request-level lock; mutation-checked test |
| R7 | UI called softmax outputs "confidence" | Renamed "model score" with an uncalibrated note |
| R8 | MediaPipe start-up per request | Measured (~20–90 ms); not reused by design; start-up warm-up saves 0.06–0.19 s on the first request |
| R9 | 21 near-duplicate pairs | Reviewed; none are duplicates |
| R10 | 134-frame truncation | Measured; left unchanged |
| R11 | Face detection for reporting costs ~0.55 s per clip | `SLR_REPORT_FACE=0`; default unchanged |
| — | Dense class-id bug (WLASL300 era) | Fixed before the ten-sign work |

---

## 13. Known Limitations

- **Small test set:** 126 clips from 13 signers, 122 from ASL Citizen; effects of 2–3 points cannot be resolved; the
  4 WLASL test clips support no claim about WLASL.
- **Noisy validation:** 46 clips (3 for some words), used for early stopping and selection; caused the collapsed CNN
  seed; validation scores are optimistic.
- **Labels by a non-signer:** the variant mapping and 6 exclusions are not confirmed by an ASL-fluent person.
- **Domain:** citation-form isolated signs; no affect, questions or sentences in the sign data.
- **Hand coverage:** hands in only 43.8% of frames; zero-filled frames are part of every sequence.
- **Seeds measure training variation, not data variation;** training-device effects reach 4 points for face + hand.
- **CNN fairness:** whole frame at 32 frames; a hand-cropped CNN, denser sampling or other backbones were not tested;
  patience 15 may stop the CNN early.
- **Facial expression:** FER-2013 is posed/web photos of non-signers at 48×48; not validated on signing; output follows
  signer identity and lighting; ASL grammar moves the face (wh-furrow ≈ anger, yes/no raise ≈ surprise); closed set of
  5; crop margin not tuned; label noise; FER-2013 source page and date not yet recorded.
- **Prototype:** record-then-predict, not continuous; the multimodal website misses the July median/p95 latency
  thresholds (§10.9); testing limited to the developer's self-test; no usability study; accessibility not user-tested;
  no authentication, CSRF protection, rate limiting or content-based file checks; MediaPipe telemetry unchecked;
  GPU-MediaPipe output equivalence unchecked.
- **Robustness test** uses random, not contiguous, frame drops.
- **Reproducibility from a fresh clone:** videos, extracted landmarks, multi-seed/CNN/FER checkpoints and FER image
  arrays are git-ignored (licensing and size); several provenance commit hashes refer to the pre-rewrite history (§16.4).

## 14. Future Work

- Confirm the variant mapping and exclusions with an ASL-fluent reviewer (review sheets exist).
- More test signers to resolve effects of 2–3 points; contiguous-gap stress test; capacity-matched and
  shuffled-face controls for RQ1.
- Hand-cropped CNN, denser frame sampling, other backbones, longer patience for the CNN (protocol §10).
- Facial expression on signing faces: labelled signer data (e.g. ASL corpora with non-manual annotation, verified
  licence), per-signer neutral baselines, blendshapes, hand-over-face occlusion flags, lighting robustness; the
  feasibility study (`facial_tasks_feasibility.md`) and its phase plan list the steps and completion criteria.
- Question-marker recognition as a separate head (yes/no, wh, none), annotated by fluent signers.
- Contextual sign × emotion interpretation only after a validated table exists.
- Faster deployment: MediaPipe GPU delegate (with output-equivalence check), skipping face detection when not needed,
  continuous recognition with sign segmentation.
- Security hardening for any non-local deployment (authentication, CSRF, rate limiting, content sniffing); check and
  disable MediaPipe telemetry; screen-reader and user testing.

---

## 15. Repository Structure

| Path | Content |
|---|---|
| `app.py`, `templates/index.html` | Flask website and page |
| `dashboard/` | Static dashboard served at `/dashboard/` |
| `src/` | Library code (§3); `src/models/`, `src/preprocessing/` |
| `scripts/` | Dataset build/audit, extraction, training, seeds, CNN, FER, analysis, latency, parity. Scripts with `wlasl300`, `multimodal`, `train_baseline`, `train_face_only`, `train_raw_face`, `demo_dataset` in the name belong to the archived WLASL300/How2Sign work and still reproduce its outputs |
| `notebooks/` | GPU notebooks: `custom10_gpu.ipynb` (CNN grid, GPU Transformer runs), `fer2013_gpu.ipynb`, `latency_gpu.ipynb` |
| `models/` | MediaPipe `hand/face/pose_landmarker.task` |
| `outputs/models/custom10/` | Ten-sign runs: `hand_only_transformer/` (deployed, checkpoint tracked), `seeds/`, `cnn/`, `grid/`, `device_runs/`, `sensitivity/`; metrics, configs, histories, per-clip predictions (multi-seed checkpoints git-ignored) |
| `outputs/custom10/` | Dataset audit, detection report, `analysis/`, `robustness/`, `latency/`, `latency_device/`, `web_parity/`, `cnn_finetune/` |
| `outputs/fer2013/` | FER-2013 manifest, audit, selection, parity, test summary, isolation check, runs (checkpoints git-ignored) |
| `outputs/models/wlasl300_*`, `face_only`, `multimodal_face_hand_pose`, `raw_face_multimodal`, `baseline_hand_pose` | Archived WLASL300/How2Sign-era results |
| `data/metadata/demo_dataset_*.csv`, `results/demo_dataset_predictions.csv` | Archived 20-clip demo set (WLASL300 era) |
| `dataset/manifest.csv`, `dataset/coverage.csv` | Clip manifest and coverage (videos and `dataset/metadata/` are git-ignored) |
| `tests/` | 10 test modules (140 tests) + `smoke_test.py` (manual webcam check, no test functions) |
| `docs/` | This document and the four appendices |
| `requirements.txt`, `requirements-lock.txt` | Dependencies (exact versions in the lock file) |

---

## 16. Reproducibility Instructions

### 16.1 Environment

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows; source .venv/bin/activate elsewhere
pip install -r requirements-lock.txt  # exact versions; requirements.txt is unpinned
```

Python 3.11.9, torch 2.13.0 (CPU build), torchvision 0.28.0, mediapipe 0.10.35, opencv-python 5.0.0.93, Flask
3.1.3, NumPy 2.4.6, pandas 3.0.3, scikit-learn 1.9.0, SciPy 1.17.1. torchvision downloads the ImageNet weights into
the torch hub cache on first use. Install a CPU wheel of torch if pip selects a CUDA build.

### 16.2 What a fresh clone contains

| Present | Not present (git-ignored) and how to obtain |
|---|---|
| Code, MediaPipe models, deployed sign checkpoint, all metrics/predictions/configs, analysis tables, `dataset/manifest.csv` (clip list with split) | Videos: WLASL (official instructions) and ASL Citizen (Microsoft Research licence) → `dataset/videos/` |
| | Sample table, split file, label maps (`dataset/metadata/`) → `scripts/build_custom10_dataset.py` from the manifest + source annotations |
| | Landmarks and fused tensors → extraction + feature build (below) |
| | Multi-seed, CNN and grid checkpoints → retrain (seeds are deterministic on CPU) |
| | FER-2013 checkpoints → retrain on a GPU, or unpack `fer2013_runs.zip` (author's copy: `D:\School\SLR Interpret\Extra\Part1_FER2013\`) into `outputs/fer2013/`; without it the website runs sign-only and says why |

### 16.3 Commands

```bash
# Dataset and features
python scripts/build_custom10_dataset.py --wlasl-index <WLASL_v0.3.json> --asl-citizen-root <ASL_Citizen>
python scripts/build_custom10_dataset.py --check
python scripts/run_custom10_extraction.py                 # MediaPipe, resume-safe (~45-60 min)
python -m src.preprocessing.build_custom10_multimodal_features
python scripts/audit_custom10_dataset.py                   # leakage, duplicates, coverage

# RQ1 and robustness
python scripts/run_custom10_seeds.py                       # 5 modes x 5 seeds (~1 h CPU)
python scripts/diagnose_face_only.py --retrain-standardized 42 43 44
python scripts/analyze_missing_data.py

# RQ2: frozen CNN, fine-tuned CNN, training device (full sequence: cnn_finetune_protocol.md §11)
python scripts/train_custom10_cnn.py --extract && python scripts/train_custom10_cnn.py
python scripts/train_custom10_cnn.py --patience 30 --output-root outputs/models/custom10/sensitivity/cnn_mobilenet_v3_small_patience30
python scripts/train_custom10_cnn_finetune.py --device cpu --lrs 3e-4 --wds 1e-3   # ~12 h on the laptop
python scripts/evaluate_custom10_cnn_finetune.py --source cpu
python scripts/run_custom10_grid.py --modes hand face_hand --lrs 1e-3 --wds 1e-3 --root outputs/models/custom10/device_runs/cpu
python scripts/analyze_custom10_seeds.py                   # tables, paired tests, experiment_summary.json
python scripts/analyze_custom10_devices.py                 # device_comparison.md

# Latency (idle machine)
python scripts/benchmark_latency.py
python scripts/benchmark_latency.py --pipelines app hand cnn_finetuned --split val --out-dir outputs/custom10/latency_device/laptop_cpu
python scripts/prepare_latency_gpu_bundle.py && python scripts/summarize_latency_device.py

# FER-2013 (set FER2013_ROOT first)
python scripts/audit_fer2013.py && python scripts/prepare_fer2013.py
#   train on a GPU host with notebooks/fer2013_gpu.ipynb, unpack fer2013_runs.zip into outputs/fer2013/
python scripts/evaluate_fer2013.py val && python scripts/evaluate_fer2013.py select && python scripts/evaluate_fer2013.py test
python scripts/check_facial_affect_isolation.py

# Prototype
python app.py                                              # http://127.0.0.1:5000 ; SLR_FACIAL_AFFECT=0 for sign only
python scripts/check_web_parity.py                         # with the website running
python scripts/evaluate_custom10.py                        # production predictor on raw test videos

# Tests (data-dependent tests skip on a checkout without the data)
python -m pytest tests/test_custom10_vocabulary.py tests/test_custom10_pipeline.py tests/test_frame_preprocessing.py tests/test_stats.py tests/test_cnn_baseline.py tests/test_cnn_finetune.py tests/test_fer2013.py tests/test_app.py tests/test_data_integrity.py tests/test_reported_metrics.py
```

Do not run a bare `pytest tests/` from older checkouts: archived suites in them may write to data folders.

### 16.4 Provenance note

`main` was rewritten on 5 Nov 2026. Commit hashes quoted in the appendices and output files — `1dcefbd`
(audit base), `36c99f5` and `24309de` (FER-2013 GPU bundle), `1320568` (web parity run) — exist only on the local
branches `backup-pre-rewrite-2026-11-05` / `backup-before-claude-cleanup` (and `backup-before-history-cleanup` for
`36c99f5`, `1dcefbd`). Keep these branches (or push them) so the references stay verifiable. The FER-2013 bundle's
code files are also recorded by SHA-256 in `outputs/fer2013/gpu/bundle.json`.

---

## 17. Research References and Sources

### 17.1 Datasets and tools used (cite in the report)

- D. Li, C. R. Opazo, X. Yu and H. Li, "Word-level Deep Sign Language Recognition from Video: A New Large-scale
  Dataset and Methods Comparison," WACV 2020, pp. 1448–1458, doi: 10.1109/WACV45572.2020.9093512. Code:
  https://github.com/dxli94/WLASL
- ASL Citizen dataset (Microsoft Research) — community-sourced isolated ASL signs; **not yet in the report's reference
  list; take the citation from the dataset's own page.**
- ASL-LEX 2.0 lexical database (glosses and codes used by ASL Citizen) — citation record `zpha4-datacite.json` in the
  ASL Citizen folder; **not yet in the report's reference list.**
- FER-2013, ICML 2013 workshop "Challenges in Representation Learning: Facial Expression Recognition Challenge"
  (Goodfellow et al., 2013), Kaggle — **not yet in the report's reference list; record the download page and date.**
- C. Lugaresi et al., "MediaPipe: A Framework for Building Perception Pipelines," 2019, doi: 10.48550/arXiv.1906.08172;
  Google, MediaPipe Hand/Face/Pose Landmarker tasks.
- A. Howard et al., "Searching for MobileNetV3," ICCV 2019, pp. 1314–1324, doi: 10.1109/ICCV.2019.00140.
- K. He, X. Zhang, S. Ren and J. Sun, "Deep Residual Learning for Image Recognition," CVPR 2016, pp. 770–778,
  doi: 10.1109/CVPR.2016.90 (ResNet-18 for FER-2013).
- A. Paszke et al., "PyTorch," NeurIPS 2019; torchvision; G. Bradski, "The OpenCV Library," 2000; C. R. Harris et al.,
  "Array programming with NumPy," Nature 585, 2020; F. Pedregosa et al., "Scikit-learn," JMLR 12, 2011; A. Ronacher,
  Flask; D. P. Kingma and J. Ba, "Adam," arXiv:1412.6980.
- Statistics: T. G. Dietterich, "Approximate Statistical Tests for Comparing Supervised Classification Learning
  Algorithms," Neural Computation 10(7), 1998 (McNemar); S. Raschka, "Model Evaluation, Model Selection, and Algorithm
  Selection in Machine Learning," arXiv:1811.12808, 2018.
- Usability/accessibility: J. Nielsen, "10 Usability Heuristics"; W3C WCAG (the report text says 2.2 but cites 2.1 —
  make them match).

### 17.2 Literature consulted during the WLASL300 architecture work (web research, 20 Jul 2026)

- Official WLASL code and I3D / Pose-TGCN baselines — https://github.com/dxli94/WLASL
- WLASL paper (WACV 2020, PDF) — https://openaccess.thecvf.com/content_WACV_2020/papers/Li_Word-level_Deep_Sign_Language_Recognition_from_Video_A_New_Large-scale_WACV_2020_paper.pdf
- Multi-cue temporal modeling for skeleton-based sign language recognition — https://pmc.ncbi.nlm.nih.gov/articles/PMC10113557/
- SignBERT (ICCV 2021) — https://arxiv.org/pdf/2110.05382 ; SignBERT+ (TPAMI 2023) — https://arxiv.org/pdf/2305.04868 ; unofficial code — https://github.com/joshuasv/signbert_unofficial
- A deep learning-based method combines manual and non-manual features for sign language recognition (Sci. Reports 2025) — https://www.nature.com/articles/s41598-025-32768-3
- The Importance of Facial Features in Vision-based SLR: Eyes, Mouth or Full Face? — https://arxiv.org/html/2507.20884v1
- Non-manual grammatical marker recognition (Image and Vision Computing) — https://www.sciencedirect.com/science/article/abs/pii/S0262885614000468
- Skeleton data augmentation studies (MDPI) — https://www.mdpi.com/2079-9292/13/4/747 ; https://www.mdpi.com/2076-3417/11/23/11481
- TACFN: Transformer-based Adaptive Cross-modal Fusion Network — https://arxiv.org/pdf/2505.06536
- Husformer: A Multi-Modal Transformer for Multi-Modal Human State Recognition — https://arxiv.org/pdf/2209.15182
- Transformer-based motion-visual integrated fusion for isolated SLR — https://www.sciencedirect.com/science/article/abs/pii/S0045790625008456

The report's full literature review (references [1]–[67], IEEE style) is maintained in `Capstone Project_Doc.docx`;
PDFs and `.bib` files are in `D:\School\Capstone\Reference Doc\`.

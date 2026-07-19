# SLRT Integration Assessment: Adding Facial Features to FangyunWei/SLRT

**Status:** Architecture assessment only. No code changes made, per task scope.
**Baseline selected:** `FangyunWei/SLRT` → `Online/` (*"Towards Online Continuous
Sign Language Recognition and Translation"*, EMNLP 2024), which itself builds
on `TwoStreamNetwork` (*"Two-Stream Network for Sign Language Recognition and
Translation"*, NeurIPS 2022 / CVPR 2022) in the same repository.

---

## 1. SLRT (Online) architecture, as it actually exists

Source: repo structure, `Online/CSLR/README.md`, and the EMNLP 2024 paper
(arXiv:2401.05336).

### 1.1 Input format

SLRT-Online is **not** a feature-vector model — it consumes two pixel/heatmap
streams per clip, not precomputed scalar features:

| Stream | Representation | Resolution |
|---|---|---|
| RGB | Raw video frames, 16-frame sliding window (`W=16`, stride `S=1`) | 224×224 |
| Keypoint | Heatmaps rendered from 63 keypoints (11 upper-body + 42 hand + 10 mouth), extracted by **HRNet pretrained on COCO-WholeBody** | 112×112 |

Note the keypoint stream already includes **10 mouth points** — SLRT has a
sliver of non-manual signal built in, but nothing for eyebrows, eyes, or head
pose. This matters for Section 3.

### 1.2 Feature extractor

Both streams are encoded by **separate S3D networks** (Separable 3D-CNN,
Kinetics-400 pretrained), each producing `T/8 × 1024` spatiotemporal
features. The two S3D streams are coupled during training via **bidirectional
lateral connections** into a joint head (this is the "Two-Stream" part of
TwoStream-SLR that Online reuses unmodified).

### 1.3 Encoder

There is **no transformer encoder** in the CSLR/recognition path — encoding
is purely convolutional (S3D + temporal pooling, downsample factor `α=8`).
A transformer only appears later, in the SLT (translation) side.

### 1.4 Decoder

Two separate decoding stages:
- **Gloss decoding (CSLR):** CTC decoding over the joint S3D head's output.
- **Gloss→text (SLT extension):** a small "gloss-to-text network" using a
  **wait-k policy** (k=2) so text generation can start after only 2 glosses
  are observed — this is what makes the *translation* side "online" too.

### 1.5 Loss functions

- Instance-level cross-entropy + gloss-level cross-entropy (`L_ce^I`,
  `L_ce^G`) — trains the *isolated* sign classifier on the constructed sign
  dictionary (see 1.6).
- Instance/gloss-level **saliency losses** (`L_s^I`, `L_s^G`) — force the
  model to attend to the foreground sign, not background frames.
- **CTC loss** — used twice: once by the *offline* TwoStream-SLR model to
  produce forced-alignment segmentations (bootstrapping step, see 1.6), and
  again in the `CTC_fusion` stage that fine-tunes fused features against full
  sentence-level gloss sequences.

### 1.6 Sign dictionary construction (the part that matters most here)

This is the crux of "Online" SLRT, and it is a **three-stage bootstrap that
starts from a working offline gloss recognizer**, not a from-scratch online
model:

1. A **pretrained offline TwoStream-SLR CSLR model** — itself trained with
   full sentence-level gloss sequences via CTC — segments continuous training
   video into isolated sign spans using CTC forced alignment (reported 93.4%
   segmentation accuracy vs. 14.4% for naive equal partitioning).
2. Each detected span is cropped/augmented into 16-frame windows to build an
   "isolated sign dictionary."
3. *That* dictionary is what trains the instance/gloss-level classifier
   described in 1.5, which then runs as a sliding-window online recognizer.

**Consequence: you cannot get to "Online" without first having a working
offline gloss-CTC model, and you cannot have that without sentence-level
gloss annotation.** There is no path through this architecture that avoids
needing gloss labels — the online recognizer is trained on labels derived
from an offline recognizer, which was trained on your ground-truth gloss.

### 1.7 Dataset requirements (as SLRT actually expects them)

| Dataset (public checkpoints) | Language | Train/Dev/Test | Gloss vocab | Annotation |
|---|---|---|---|---|
| Phoenix-2014 | DGS (German SL) | 5,672/540/629 | 1,081 | Gloss sequence per sentence |
| Phoenix-2014T | DGS | 7,096/519/642 | 1,066 | Gloss sequence + German text |
| CSL-Daily | CSL (Chinese SL) | 18,401/1,077/1,176 | 2,000 | Gloss sequence + Chinese text |

All three require **sentence-level gloss token sequences aligned to video**,
not sentence-category or free text. None of SLRT's public checkpoints are
for ASL.

---

## 2. Where this project actually stands (from repo state, not assumption)

This is the load-bearing fact for everything below, already established by
your own [Milestone 4 feasibility assessment](milestone4_feasibility_assessment.md)
and its 2026-07-19 re-audit:

- **No gloss, sign-ID, or ELAN annotation exists anywhere in this repo or in
  the official How2Sign download.** How2Sign's paper describes a
  gloss-annotated subset produced by ASL linguists, but it was never released
  publicly (confirmed via file-listing check + an unanswered GitHub issue on
  How2Sign's own repo).
- What you have: sentence-level English text + timing
  (`how2sign_realigned_train.csv`, train split only) and a **heuristic**
  sentence-category label (`QUESTION`/`NEGATIVE`/`POSITIVE`/`NEUTRAL`)
  derived by keyword-matching your own code wrote — not a gloss, not
  How2Sign-provided.
- Current feature pipeline: `(frames, 184)` = 20 face (MediaPipe
  FaceLandmarker, hand-engineered: eyebrow/eye/mouth/head) + 164 body
  (MediaPipe HandLandmarker + PoseLandmarker, 132 hand + 32 pose,
  near-raw-landmark, translation/scale-normalized).
- 870 accepted clips, train-split only (no official dev/test), no signer-ID
  field.

**This means the baseline you specified — "Hand/body → SLRT → Gloss" — is
not trainable on this project's own data today, independent of any facial
fusion question.** SLRT needs gloss labels to train even its *hand-only*
path; your dataset has none. This has to be resolved before Section 3's
fusion design is anything more than a paper exercise.

---

## 3. Fusion approach comparison

Evaluated against SLRT's *actual* architecture (Section 1), not a generic
transformer assumption.

### A. Early fusion (facial features into the input tensors)

Concatenate facial signal as extra heatmap channels alongside the existing
63-channel keypoint stream, or tile the 20-dim vector across the RGB/keypoint
spatial grid before the S3D convolution.

- **Fit:** Poor. S3D's first conv layer has a fixed input-channel count;
  changing it invalidates the Kinetics-400 pretrained weights for that layer,
  losing most of the benefit of using S3D at all. Your facial features are
  compact engineered scalars (eyebrow raise, EAR, mouth opening) — spatially
  broadcasting a 1D vector into a 2D heatmap grid discards the "where in the
  image" structure S3D's convolutions are built to exploit, which is a
  representational mismatch, not just an engineering inconvenience.
- **Verdict:** Not recommended.

### B. Late fusion (facial stream fused at the feature/head level) — recommended

Encode the `(frames, 20)` facial sequence with a lightweight temporal encoder
(BiLSTM/TCN — matching the encoder you already planned for Milestone 5),
temporally downsample it to align with S3D's `α=8` factor, and concatenate
it into the joint head alongside the existing RGB/keypoint lateral
connections — i.e., make it a third lateral stream feeding the same fusion
point the two-stream architecture already has, rather than inventing a new
mechanism.

- **Fit:** Good. SLRT's joint head is *already* a fusion point for two
  streams of different underlying architecture (RGB-S3D and
  keypoint-heatmap-S3D) — adding a third, differently-shaped stream there is
  consistent with the existing design, not a deviation from it.
- **Fit for your specific features:** Your facial features are already
  hand-engineered/high-level (unlike S3D's raw-pixel streams), so encoding
  them with a small sequence model before fusion — rather than forcing them
  through another S3D — respects that they're a different level of
  abstraction.
- **Risk:** Scale/gradient imbalance between a deep CNN stream and a shallow
  engineered-feature stream; needs feature normalization and probably a
  learned projection (not raw concatenation) into the joint head's dimension.
- **Verdict:** Recommended starting point.

### C. Cross-modal attention

Insert a transformer cross-attention block after the S3D backbones' feature
maps (before temporal pooling), letting facial-stream tokens attend to
hand/pose tokens per timestep (e.g. to learn that eyebrow raise co-occurs
with wh-question hand shapes).

- **Fit:** Architecturally invasive — the CSLR path has no transformer
  encoder today (Section 1.3); this would be new machinery, not an extension
  of an existing mechanism. Higher expressive power, but higher complexity
  and higher risk of instability on a small, non-manual-marker-sparse
  dataset.
- **Verdict:** Plausible **phase-2** upgrade after a late-fusion baseline
  proves facial signal is useful — not a sensible starting point given
  current dataset size (870 clips, no gloss labels yet).

---

## 4. Proposed architecture

```
Baseline (SLRT, unmodified):
  RGB frames ──► S3D ──┐
                        ├─► lateral connections ─► joint head ─► CTC ─► Gloss
  Keypoint heatmaps ► S3D ──┘

Proposed (late-fusion facial branch):
  RGB frames ──────────► S3D ─────────────┐
  Keypoint heatmaps ───► S3D ─────────────┤
  Facial features (20/frame, MediaPipe) ─► BiLSTM/TCN ─► temporal downsample (α=8) ─┤
                                                                                      ├─► joint head (3-way) ─► CTC ─► Gloss
```

The hand/pose path is untouched; only the joint head's input dimension and
the dataloader change to admit a third stream.

---

## 5. Required code changes (identified, not implemented)

All within `Online/CSLR/` and the shared `TwoStreamNetwork/` modules it
imports:

1. **Model definition** — add a third encoder branch (BiLSTM/TCN over the
   20-dim facial sequence) and widen the joint head's input projection to
   accept its output alongside the existing two S3D streams' lateral
   connections.
2. **Config** — new YAML fields (facial feature dim, encoder hidden size,
   path to facial `.npy` features, a flag to disable the branch for
   ablation).
3. **Dataloader** — load `data/features/facial_clean/<clip_id>.npy`
   alongside the existing video/keypoint loading, resample it to the
   16-frame/stride-1 sliding window SLRT already uses so all three streams
   see temporally aligned windows.
4. **Sign-dictionary construction pipeline (Section 1.6)** — once glosses
   exist and spans are segmented, the per-span facial features need to be
   sliced out alongside the video/keypoint crops so the isolated-sign
   dictionary carries all three modalities, not just two.
5. **Training loop** — loss composition (Section 1.5) is unaffected in kind;
   only the joint head's forward pass changes shape.

None of this is large in isolation, but step 4 depends entirely on Section
1.6's offline-model bootstrap existing first, which depends on gloss labels
existing — so this list is meaningfully blocked, not just "future work."

---

## 6. Risks

1. **Gloss-annotation gap (blocking, not a fusion-design risk).** SLRT
   requires sentence-level gloss sequences to train *anything*, including
   the hand-only baseline. This repo has none, and the official How2Sign
   release does not provide them (Section 2). This blocks the entire
   pipeline described in Section 1.6 before facial fusion is even relevant.
2. **Language/domain mismatch.** SLRT's public checkpoints are DGS
   (Phoenix) and CSL (CSL-Daily) — none are ASL. This project's video is
   How2Sign (ASL). A pretrained SLRT checkpoint cannot recognize ASL signs
   out of the box; using it as "the baseline" either means (a) sourcing
   ASL gloss data and training from scratch/fine-tuning, or (b) accepting
   SLRT only as an architectural reference, not a usable pretrained model,
   for this project's videos.
3. **Representational mismatch.** SLRT's streams are S3D-learned embeddings
   from pixels/heatmaps; the facial branch is 20 hand-engineered scalars.
   Naive concatenation risks the model ignoring the low-dimensional facial
   signal in favor of the higher-capacity CNN streams, or the reverse if
   not scale-normalized — needs deliberate encoder design (Section 3B), not
   assumed to work by default.
4. **Data scale.** Phoenix-2014T has 7,096 training sentences; this
   project has 870 clips (train-split only, no dev/test). Even after
   sourcing gloss labels, 870 clips is very small for fine-tuning a
   multi-stream CNN model — heavy reliance on transfer learning from
   Phoenix/CSL-Daily pretrained weights would be necessary, which reintroduces
   the domain-mismatch risk in #2.
5. **Keypoint pipeline divergence.** SLRT's own keypoint stream uses HRNet
   on COCO-WholeBody topology; this project's hand/pose pipeline uses
   MediaPipe (different landmark indices/topology, documented in
   `config.py`). The facial late-fusion branch proposed here reuses your
   MediaPipe facial pipeline as-is and doesn't touch SLRT's keypoint stream,
   so this risk only applies if you later also wanted to replace SLRT's
   native keypoint stream with MediaPipe output — a separate, larger task
   than facial fusion.
6. **Compute.** TwoStream-SLR's published training recipe uses 8 GPUs.
   Confirm available compute against even fine-tuning-scale requirements
   before committing to this path.

---

## 7. Required preparation steps (before any implementation)

1. **Resolve the gloss-annotation gap first** — this blocks everything else.
   Per the Milestone 4 assessment's Section 8.4, the options are: source
   PHOENIX-14T/CSL-Daily (different language, usable only as a pretrained/
   transfer baseline, not this project's own videos), source an ASL gloss
   corpus (WLASL/MS-ASL — isolated-sign, different domain from continuous
   How2Sign), or commission new gloss annotation on a subset of the 870
   clips (~40–60 min/clip per the How2Sign paper's reported annotation
   rate).
2. **Decide the scope of "using SLRT"** — frozen pretrained baseline
   (Phoenix/CSL-Daily, not applicable to this project's ASL video) vs.
   retrained/fine-tuned on newly sourced ASL gloss data (unblocks fusion
   work, but is a substantial data-acquisition project on its own,
   independent of facial fusion).
3. **Stand up SLRT unmodified first** — get `Online/CSLR` running on its own
   published Phoenix-14T checkpoint and reproduce reported WER, to validate
   the environment and codebase before any architecture change.
4. **Validate the facial branch in isolation** — since the sentence-category
   weak label (Milestone 3) is the only supervision currently available,
   sanity-check that the facial BiLSTM/TCN encoder learns *something* from
   it before wiring it into SLRT, to avoid debugging two unknowns
   (new encoder + new fusion point) simultaneously.
5. **Align preprocessing conventions** — frame rate, crop/resolution, and
   window/stride sampling between this project's How2Sign clip processing
   and SLRT's expected S3D input pipeline.

---

## 8. Implementation roadmap

| Phase | Work | Depends on |
|---|---|---|
| 0 | Resolve gloss-data sourcing decision (Section 7.1–7.2) | — (blocking) |
| 1 | Stand up SLRT unmodified, reproduce published Phoenix-14T WER | Phase 0 (or run independently as environment validation only) |
| 2 | Build + validate facial temporal encoder in isolation against existing sentence-category label | Existing Milestone 3/4 outputs (already done) |
| 3 | Implement late-fusion joint head (Section 5, items 1–3) on whichever gloss-labeled dataset was sourced in Phase 0 | Phases 0–2 |
| 4 | Extend sign-dictionary construction (Section 5, item 4) to carry facial features through segmentation | Phase 3 |
| 5 | Ablation: hand/pose-only vs. +facial late fusion, WER/BLEU comparison | Phase 4 |
| 6 (stretch) | Cross-modal attention upgrade (Option C) if Phase 5 shows facial signal is useful but underweighted | Phase 5 |

**No implementation performed in this assessment**, per task scope.

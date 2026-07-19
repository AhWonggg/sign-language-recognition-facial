# Milestone 4 Feasibility Assessment: Multimodal Sign-Language Recognition

**Status:** Assessment + dataset architecture only. No model has been trained.
**Scope:** Extends the Milestone 2/3 facial-only pipeline (870 accepted clips,
`(frames, 20)` facial features) toward the multimodal target:

```
Video input -> Facial + Hand + Pose features -> Multimodal sequence model -> Sign recognition -> English translation
```

This document covers: (1) what annotation data actually exists in this
repository, (2) the multimodal dataset architecture built to prepare for
Milestone 4, (3) why MediaPipe Holistic was not used, (4) an honest
label-sufficiency evaluation, and (5) which of the three candidate next
milestones is realistically achievable now.

---

## 1. Repository findings: does gloss-level annotation exist?

A repository-wide search was run for `gloss`, `sign_id`, `ELAN`/`.eaf`, and
sentence-to-video mapping files. Result: **no gloss, sign-ID, or ELAN
annotation exists anywhere in this repository or its source data.**

### What actually exists

| File | Columns | What it is |
|---|---|---|
| `data/annotations/how2sign_realigned_train.csv` | `VIDEO_ID, VIDEO_NAME, SENTENCE_ID, SENTENCE_NAME, START_REALIGNED, END_REALIGNED, SENTENCE` | How2Sign's **sentence-level, forced-realigned** English translation + timing for each clip. One row per sentence, not per sign. |
| `data/metadata/clip_manifest.csv` | `clip_path, VIDEO_ID, START_TIME, END_TIME, SENTENCE, CATEGORY` | Milestone 1 output. `CATEGORY` is **derived in this repo**, not sourced from How2Sign. |
| `src/preprocessing/filter_how2sign.py` | — | Assigns `CATEGORY` (`QUESTION`/`NEGATIVE`/`POSITIVE`/`NEUTRAL`) via **keyword matching on the English `SENTENCE` text** (e.g. sentence starts with a wh-word -> `QUESTION`; contains "hate"/"bad" -> `NEGATIVE`). This is a heuristic sentence-type classifier, confirmed identical to the finding already documented in `Milestone_3_Facial_Feature_Dataset_Preparation_Report.md`. |

### What does not exist

- No gloss transcription (no ASL gloss tokens aligned to frame ranges).
- No sign-ID or sign-boundary annotation within a sentence.
- No ELAN (`.eaf`) files or any other linguist-annotated tier.
- No signer-identity field (`VIDEO_ID` is a source-recording grouping key
  only, not a verified signer ID — same caveat already documented in
  `build_facial_dataset.py`).
- No facial non-manual-marker ground truth.

**Conclusion:** How2Sign as vendored in this repository ships continuous
sign-language video paired with **sentence-level English text and timing**
(useful for translation-style alignment) and nothing at the sign/gloss level.
The How2Sign project does separately publish gloss-adjacent resources (e.g.
category/gloss subsets in later releases and companion papers), but **none
of that is present in this repository's `data/annotations/` or
`data/raw/`** — only `how2sign_realigned_train.csv` was vendored. Any
gloss-level work would require deliberately sourcing and vendoring a
different/additional annotation file; it cannot be derived from what is
already here.

---

## 2. Multimodal dataset pipeline design

The existing facial pipeline (`face_features.py` ->
`extract_facial_landmarks.py` -> `extract_facial_features.py` ->
`clean_facial_features.py`) is unchanged. A parallel hand+pose pipeline was
added, then a fusion stage joins the two:

```
data/processed/clips/*.mp4
        |
        +--> [face]  extract_facial_landmarks.py --> facial_landmarks/*.npy  (frames, 478, 3)
        |            extract_facial_features.py  --> facial/*.npy           (frames, 19)
        |            clean_facial_features.py    --> facial_clean/*.npy     (frames, 20)   [unchanged]
        |
        +--> [hand+pose] extract_hand_pose_landmarks.py
        |                  --> hand_landmarks/*.npy  (frames, 2, 21, 3)   [0=left, 1=right]
        |                  --> pose_landmarks/*.npy  (frames, 33, 4)      [x, y, z, visibility]
        |                extract_hand_pose_features.py
        |                  --> body/*.npy            (frames, 164)        [132 hand + 32 pose]
        |
        +--> [fusion] build_multimodal_dataset.py
                         --> multimodal/*.npy         (frames, 184)        [20 face + 164 body]
                         --> validate_multimodal_dataset.py checks shape/NaN/Inf/frame-count integrity
```

### New files added

| File | Purpose |
|---|---|
| `models/hand_landmarker.task`, `models/pose_landmarker.task` | MediaPipe Tasks models (downloaded from `storage.googleapis.com/mediapipe-models/`, same source as the existing `face_landmarker.task`) |
| `src/hand_pose_features.py` | `HandLandmarkerModel`, `PoseLandmarkerModel` wrappers; `BodyFeatureExtractor` engineered-feature logic |
| `src/preprocessing/extract_hand_pose_landmarks.py` | Stage 1: raw landmark extraction (mirrors `extract_facial_landmarks.py`) |
| `src/preprocessing/extract_hand_pose_features.py` | Stage 2: movement-feature engineering (mirrors `extract_facial_features.py`) |
| `src/preprocessing/build_multimodal_dataset.py` | Stage 3: face+body feature-axis fusion |
| `src/preprocessing/validate_multimodal_dataset.py` | Stage 4: shape/NaN/Inf/frame-count integrity checks |
| `src/config.py` | New path constants + `POSE_UPPER_BODY_POINTS`, `NUM_HAND_LANDMARKS`, etc. (appended, nothing existing changed) |

All four new preprocessing scripts follow the existing repo convention:
`--video`/`--clip-id` for one sample, `--limit N` for a small batch, `--all`
for the full dataset (never runs the full dataset with no explicit flag),
resumable (skips existing `.npy` unless `--overwrite`), writes a CSV
manifest + a summary report.

**Smoke-tested** on 2 sample clips end-to-end (landmarks -> features ->
fusion -> validation): both produced `(frames, 184)` arrays with no NaN/Inf
and matching face/body frame counts. **Not run on the full 870-clip
dataset** — that is Milestone 4's batch-processing phase, intentionally left
undone per "do not train / do not run the full pipeline yet."

### Why MediaPipe Holistic was not used

The task suggested "MediaPipe Holistic if appropriate." The installed
MediaPipe version (0.10.35) **does not ship the legacy `mp.solutions`
API** at all (`ModuleNotFoundError: No module named 'mediapipe.solutions'`),
which is where `Holistic` lived. The modern MediaPipe Tasks API — already
used by this project for `FaceLandmarker` — has no unified "Holistic" task;
it offers `HandLandmarker` and `PoseLandmarker` as separate tasks instead.
Using two separate task objects per frame (implemented here) is the correct
like-for-like replacement and keeps the new code consistent with the
project's existing task-based, `.task`-model-file convention, rather than
mixing in a legacy API this MediaPipe version doesn't even provide.

One consequence: hand and pose detection now run as two independent models
per frame (plus face as a third), so per-clip processing time is roughly
3x a face-only pass. This is fine for `--limit`-sized batches but should be
budgeted for before a full-dataset `--all` run.

### Why hand/pose detection uses the full frame, not the face crop

Face detection uses `frame_preprocessing.py`'s upper-center crop
(`FACE_CROP_*`) because How2Sign clips are 1280x720 with the signer framed
from the waist up, and the face is too small in the raw frame for reliable
detection. That same crop would clip off the hands whenever they move away
from the face — exactly the motion that matters for manual features. Hand
and pose detection therefore run on the **full, uncropped frame**
(`config.HAND_POSE_CROP_ENABLED = False`).

---

## 3. Feature fusion design

```
Face   (20):  eyebrows, eyes, mouth, head pose + face_detected flag           [unchanged from Milestone 2/3]
Hands (132):  left_hand:  21 landmarks x (x,y,z) wrist-relative, hand-size-scaled (63)
                          + wrist_velocity + openness + hand_detected flag     (3)   = 66
              right_hand: same                                                       = 66
Pose   (32):  9 upper-body points x (x,y,z) shoulder-relative, shoulder-width-scaled (27)
                          + left/right wrist velocity + shoulder tilt + overall movement
                          + pose_detected flag                                        (5)
─────────────────────────────────────────────────────────────────────────────
Total: (frames, 184)   [20 face + 66 left hand + 66 right hand + 32 pose]
```

Design choices, and why they differ from the face pipeline's small
hand-crafted feature set:

- **Hands are near-raw, not reduced.** Face features are 19 hand-picked
  geometric measurements because facial expression has a small, well
  understood set of relevant signals (brow raise, eye closure, mouth
  shape). Handshape in sign language is high-dimensional and not reducible
  to a handful of named measurements without losing information a
  classifier needs — so hand features keep all 21 landmarks (normalized for
  translation/scale), plus velocity and an openness summary, matching how
  most SLR literature represents manual features.
- **Every coordinate block is translation- and scale-normalized** using the
  same pattern as the face pipeline's interocular-distance scaling: hands
  are wrist-relative / hand-size-scaled, pose is shoulder-midpoint-relative
  / shoulder-width-scaled. This keeps features comparable across signers,
  camera distances, and framing.
- **A `_detected` flag per modality-block** (`face_detected`,
  `left_hand_detected`, `right_hand_detected`, `pose_detected`) lets a
  downstream model distinguish "this body part wasn't visible this frame"
  from "it was visible and genuinely at rest," mirroring the existing
  `face_detected` column's purpose.
- **Fixed concatenation order** (`MULTIMODAL_FEATURE_COLUMNS` in
  `build_multimodal_dataset.py`, also saved to
  `data/metadata/multimodal_feature_order.json`) so any downstream consumer
  can index by name instead of trusting column position alone.

---

## 4. Label sufficiency evaluation

| | Available in this repository | Required for the stated goal |
|---|---|---|
| Sentence-level English text + timing | Yes — `how2sign_realigned_train.csv` | — |
| Sentence-category label (Q/NEG/POS/NEUTRAL) | Yes — heuristic, keyword-derived, **not gloss** | — |
| **Sign gloss labels** | **No** | Required for "sign recognition" in the stated pipeline |
| **Sign-ID / sign-boundary annotation** | **No** | Required to train a classifier over discrete sign classes |
| Manually annotated facial non-manual markers | No | Would strengthen facial-feature modelling but isn't strictly required for gloss recognition |
| Signer identity | No (only a source-recording grouping key) | Needed to control for signer-level leakage in any split |

Do not fabricate labels: this assessment does not propose deriving pseudo-
gloss labels from the sentence text (e.g. via a gloss lexicon lookup) or from
clustering, because a fabricated label would be presented to the model as
ground truth it is not. If gloss-level work becomes a priority, the correct
path is to source a genuine gloss-annotated corpus (see Section 5).

The multimodal *feature* pipeline built in Section 2 is label-agnostic — it
produces `(frames, 184)` sequences regardless of what labels end up attached
to them. That decouples "can we extract the right input representation"
(yes, now) from "do we have the right target labels" (no, for gloss/sign
recognition).

---

## 5. Recommended next milestone

| Option | Achievable now? | Why |
|---|---|---|
| **A. Hand + face dataset preparation** | **Yes — this is what Section 2/3 already built.** | Uses only data this repository already has: How2Sign video + MediaPipe. No new annotation source needed. Directly extends Milestone 3's facial-only weak-supervision setup (sentence-category classification) to a multimodal input, which is a legitimate, honestly-scoped next step. |
| B. Gloss recognition dataset preparation | **No, not without new data.** | Requires a gloss-annotated corpus (e.g. WLASL, MS-ASL, or a How2Sign gloss subset if separately obtained) that does not exist in this repository. This is a data-acquisition task, not a preprocessing task — it cannot be "prepared" from what's already here. |
| C. Video-to-text translation preparation | **Partially, but not realistically as the *next* step.** | The sentence-aligned text in `how2sign_realigned_train.csv` *could* support a seq2seq/translation setup in principle (video segment -> English sentence), but this needs substantially more infrastructure than a dataset-prep milestone: a text tokenizer/vocabulary, encoder-decoder or transformer architecture, sequence-to-sequence training loop, and BLEU-style evaluation — none of which exists yet, and it's a much bigger scope jump than A. |

**Recommendation: Option A.** It is the only option achievable purely
through dataset/pipeline work with what's already in the repository, it
keeps the same weakly-supervised framing already established and audited in
Milestone 3 (sentence-category classification — now on multimodal, not just
facial, input), and it doesn't require sourcing new external data before
work can start.

B should be revisited **only if** a gloss-annotated corpus is deliberately
acquired — at that point the fusion pipeline built here (Section 2) already
produces the right input representation for it. C is a reasonable
longer-term direction given the sentence-aligned text already exists, but
should follow, not replace, A: getting the multimodal *input* representation
validated at scale is a prerequisite for either B or C.

---

## 6. Implementation roadmap (dataset-preparation scope only)

Completed in this assessment:
- [x] Repository search for gloss/sign-ID/ELAN annotation (none found)
- [x] Hand + pose landmark extraction pipeline (`extract_hand_pose_landmarks.py`)
- [x] Hand + pose feature engineering (`extract_hand_pose_features.py`)
- [x] Face + hand + pose fusion (`build_multimodal_dataset.py`)
- [x] Multimodal dataset validation script (`validate_multimodal_dataset.py`)
- [x] Smoke-tested on 2 sample clips end-to-end

Not done here (deliberately, per "do not train the model"):
- [ ] Full-dataset batch run (`--all`) of the hand/pose/fusion pipeline over
      all 870 accepted clips
- [ ] A Milestone-3-style master manifest joining the multimodal fusion
      manifest with `facial_dataset_manifest.csv`'s label/quality columns
- [ ] Missing-frame interpolation/cleaning for hand+pose (mirroring
      `clean_facial_features.py`) — currently a missing detection is a
      zero-filled row, same as face's pre-cleaning stage, but no
      interpolation pass exists yet for hand/pose
- [ ] Feature scaling/normalization fit on a train split (mirroring
      `clean_facial_features.py`'s Phase 9) for the 184-dim multimodal array
- [ ] Sequence-length normalization + train/val/test split for the
      multimodal dataset (mirroring `preprocess_facial_sequences.py` /
      `split_facial_dataset.py`)
- [ ] Any model architecture or training code

---

## 7. Limitations

- **Label ceiling.** Whatever gets trained on this multimodal dataset next
  is still bounded by the same label ceiling documented in Milestone 3: only
  the heuristic sentence-category label is available. Adding hand/pose input
  does not change what can be *predicted* — only what can be *learned from*.
- **Handedness re-verification.** `split_hands_by_side()` trusts MediaPipe's
  own Left/Right handedness classification. Per the same caveat already
  documented for face landmark indices in `config.py`, this should be
  visually re-verified (e.g. via a debug overlay, similar to
  `visualize_face_crop_debug.py`) before being trusted at scale — it was not
  visually cross-checked in this assessment, only confirmed to produce
  non-zero output on 2 clips.
- **No missing-data interpolation yet for hand/pose.** Unlike the face
  pipeline's `clean_facial_features.py` (which interpolates short gaps in
  `face_detected`), hand/pose currently leaves missing-detection frames as
  zero rows. Hands are frequently briefly occluded or move out of frame
  during signing, so this gap matters more here than for face and should be
  addressed before any modelling work.
- **~3x processing cost.** Running three separate MediaPipe Tasks models
  per frame (face + hands + pose) roughly triples per-clip processing time
  versus the face-only pipeline. A full 870-clip `--all` run should be
  budgeted accordingly (untested at that scale here).
- **Signer-level leakage remains unresolved.** No signer-ID field exists in
  How2Sign as vendored here; the existing `video_group_id` split safeguard
  (Milestone 3) prevents same-source-video leakage but not same-signer
  leakage across different videos. This applies identically to the
  multimodal dataset and was not newly solved here.

---

## 8. Addendum: re-audit for gloss annotations outside the filtered CSV (2026-07-19)

A second audit was requested specifically to check whether gloss annotation
exists *outside* `data/annotations/how2sign_realigned_train.csv` — either
elsewhere on disk or in the official How2Sign release this repo's data was
sourced from. This section documents that audit and supersedes nothing in
Sections 1–7 (the conclusion is the same, now with an external source).

### 8.1 Local filesystem search

Searched, beyond the repository itself, the original raw-download directory
the project's extraction scripts point to (`extract_and_crop_how2sign.py`
and `extract_selected_from_zip.py` both hard-code
`D:\School\Capstone\train_raw_videos.zip` as their source archive):

| Location | Contents found |
|---|---|
| Repo-wide search for `gloss`, `.eaf`, `elan` (filenames + content) | No matches outside this project's own documentation/code (which only *discusses* the absence of gloss) |
| `data/_archive/` | Pre-crop facial feature/landmark backups only — no annotation files |
| `D:\School\Capstone\` (the original How2Sign download location) | `how2sign_train.csv` (non-realigned version of the same sentence-level file), `train_raw_videos.zip`/`.z01`–`.z04` (video only). **No gloss file, no ELAN files, no val/test split CSVs.** |

`how2sign_train.csv` has the identical column set to the realigned CSV
already vendored (`VIDEO_ID, VIDEO_NAME, SENTENCE_ID, SENTENCE_NAME, START,
END, SENTENCE`) minus the forced-realignment — confirmed by diffing headers.
It carries no additional information. **Train split only** — no dev/test
annotation CSVs were ever downloaded, so the current dataset also has no
official validation/test partition (Milestone 3's split is a random
`video_group_id`-safe split of the train CSV, not How2Sign's own dev/test).

### 8.2 Does the *official* How2Sign release contain gloss annotations?

Yes and no — this needed checking against the upstream source, not just this
repo, since the claim itself is about the official dataset:

- The How2Sign paper (Duarte et al., CVPR 2021) states that gloss
  annotations **were collected** for a portion of the corpus, produced by
  ASL linguists using **ELAN**, at a rate of roughly **1 hour of annotator
  time per 90 seconds of video**. Given the full corpus is 80+ hours across
  35,000+ sentences, that annotation cost means gloss was only ever produced
  for a limited subset — not the full training set — even inside the
  original research effort.
- The **official downloadable file listing**, on both the canonical data
  host (`dataverse.csuc.cat`, DOI `10.34810/data33`) and the project's own
  site (`how2sign.github.io`), offers: translation CSVs (`how2sign_train/val/test.csv`
  and their `_realigned` variants), RGB video archives (front + side angle,
  per split), and automatically-extracted 2D keypoints. **No gloss/ELAN
  file appears anywhere in either file listing**, despite "gloss annotation"
  being named as a dataset feature in the project's summary text.
- A still-open, unanswered GitHub issue on the project's repo — [How can I
  get the gloss annotations for each sentences? (opened Dec 2021)](https://github.com/how2sign/how2sign.github.io/issues/5) —
  asks this exact question with no maintainer response, corroborating that
  the gloss subset isn't part of the standard public release/download path.

**Conclusion: the claim that How2Sign "contains" gloss annotations is true
of the underlying research effort, but false of what is actually
downloadable.** The gloss-annotated subset was a research-internal artifact
of the dataset's construction (used in the paper for annotation-quality
analysis, not shipped as a training resource), not a released file. This
project downloaded exactly what the official channels expose; nothing was
missed or filtered out.

### 8.3 Mapping attempt (VIDEO_ID -> gloss sequence -> English translation)

**Not performed.** Per Section 4's "do not fabricate labels" principle, this
audit did not proceed to Steps 2–3 of the request (modify the multimodal
pipeline to output gloss labels; prepare a gloss-recognition dataset),
because there is no genuine gloss source to map from — doing so would mean
inventing gloss labels (e.g. from a lexicon lookup, a pretrained gloss
tagger, or clustering), not sourcing real ones.

- **Available annotations (unchanged):** sentence-level English text +
  timing (train split only) and the derived heuristic sentence-category
  label — see Sections 1 and 4.
- **Mapping success rate:** **0 / 870 accepted samples (0%)** — not because
  matching failed, but because no `VIDEO_ID -> gloss` source table exists
  anywhere in this project's data or the official release to attempt a match
  against. Reporting a non-zero "success rate" here would misrepresent a
  missing input as a partial result.
- **Missing samples:** all 870 (100%) — gloss coverage is uniformly absent,
  not spotty.
- **Multimodal pipeline:** left unchanged (still `(frames, 184)` face+hand+pose,
  no gloss output head). Adding a gloss-label column to
  `build_multimodal_dataset.py`'s manifest now would just be a column of
  placeholder/missing values, which provides no value over documenting the
  gap here.

### 8.4 Required changes to actually obtain gloss labels

None of the following were performed (all require sourcing new external
data or human annotation, not preprocessing work on what's already local):

1. **Contact the How2Sign maintainers directly** (project site / paper
   correspondence) requesting the gloss-annotated subset described in the
   paper — the open GitHub issue suggests this is not self-service, so a
   direct request may be the only path to the authors' original ELAN files.
2. **Source a different, actually-released gloss corpus** and treat it as a
   separate dataset rather than a How2Sign extension — e.g. WLASL or MS-ASL
   (isolated-sign gloss datasets) or RWTH-PHOENIX-Weather-2014T (continuous,
   German Sign Language, gloss-annotated) — each has a different video
   domain from How2Sign's, so clips/features would not transfer 1:1.
3. **Commission new gloss annotation** on a subset of the existing 870
   clips (e.g. via ELAN, following How2Sign's own methodology) — the ~1
   hour-per-90-seconds rate reported in the paper gives a rough effort
   estimate: roughly 40–60 minutes of annotation work per average clip in
   this dataset, i.e. not viable to cover all 870 clips without dedicated
   annotator time.
4. **If a weak/silver gloss label is ever used** (e.g. output from a
   pretrained sign-recognition model run on this project's clips), it must
   be explicitly and permanently labelled as machine-generated/weak in every
   manifest and report it touches — never presented as ground truth gloss.

None of these were executed here; this section documents what each would
require, per "do not train the model / do not fabricate labels."

**Milestone recommendation unchanged:** Option A (Section 5) remains the
correct current milestone. This re-audit does not surface a viable path to
Option B (gloss recognition dataset preparation) without new external
effort per 8.4.

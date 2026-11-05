# Part 2 — Findings, Current-System Flowchart and Facial-Expression Roadmap

Date: 2026-10-10 · Companion to `docs/custom10_part1_report.md`, which holds the implementation detail, full tables and run instructions.

All figures below were measured in this project on 2026-10-10 and trace to files under `outputs/custom10/` and `outputs/models/custom10/`. Anything not measured is marked **Pending**. Status labels: **Tested**, **Implemented**, **Partially implemented**, **Blocked**, **Planned**.

> **Superseded in part (note added 5 Nov 2026).** This is the Capstone 1 snapshot. For current results use
> `docs/capstone2_evaluation_report.md`: 5-seed figures replace the single-run 86.51% / 88.89%, and the facial-affect
> pilot (`docs/fer2013_results.md`) now exists. Plans below to collect a self-recorded set or to run live tests with
> other signers are no longer part of the project. The developer's own recordings are used only to self-test the website,
> and the open datasets remain the only training and evaluation data.

Contents: 1 Presentation summary · 2 Current system table · 3 Findings report · 4 Current-system flowchart · 5 Future-system flowchart · 6 Development roadmap · 7 Comparison framework

---

## 1. Presentation-ready summary

**What the system does today.** It recognises ten isolated ASL signs — Sorry, What, Really, Okay, Fine, Wow, No, Stop, Come, Go — from a short video. MediaPipe extracts hand and face landmarks; a small Transformer classifies the sequence; a Flask page shows the ranked signs with hand and face detection rates.

**Key findings**

1. **Data:** 357 usable clips from two ASL datasets — 41 WLASL, 316 ASL Citizen. "ASL-Lex" in the brief is ASL Citizen: ASL-LEX is a lexical database with no training video; ASL Citizen is the video corpus labelled with ASL-LEX glosses.
2. **Label mapping needed care:** the two datasets use the gloss "what" for two different signs, and WLASL's "fine" includes a different sign. Six clips were excluded so each class is one sign. This judgement should be confirmed by a fluent ASL signer.
3. **Landmark extraction is dependable:** all 363 clips processed without error; a hand and a face were found in every clip. Faces appear in 99.9% of frames. Hands appear in 44% of frames overall but 92% of frames while the hands are in view — most "missing" frames are the signer at rest.
4. **Gesture-only recognition works:** 86.5% accuracy on 126 clips from 13 signers never seen in training (chance: 10%). The same number comes out of the production predictor run on raw video.
5. **Adding face landmarks has not been shown to help:** 88.9% versus 86.5%, a three-clip difference that is not statistically significant (McNemar p = 0.55).
6. **The system does not read facial expressions.** It locates a face mesh. No dataset used here has expression labels, and no expression classifier exists yet.

**Current limitations**

- Small data (185 training clips); every model memorises its training set.
- Test set is almost entirely ASL Citizen webcam clips; behaviour on other cameras and signers is unmeasured.
- Record-then-predict, about 2.5–3.7 s to process a 2.2 s clip on a CPU laptop; not frame-by-frame live captioning.
- Live webcam use and self-recorded data: not tested (no camera in the development session; recordings not yet collected).
- The face-only model failed to train; the cause is not established.

**Next steps**

1. Have a fluent signer confirm the label mapping (which "what"; "come").
2. Collect the self-recorded set under ethics approval; evaluate on it.
3. Fix or explain the face-only training failure before any claim about facial information.
4. Start the facial roadmap (§6) with data and annotation — nothing else can proceed without labels.

---

## 2. Current system table

| Component or dataset | Purpose | Input data / format | Processing method | Output | Status | Evidence / limitations |
|---|---|---|---|---|---|---|
| **WLASL** | Source of ASL sign clips | RGB video only, 320×240–1920×1080, 25–30 fps; JSON index with gloss, `variation_id`, signer, split. No landmarks, no expression labels | Clips matched to index; mapped by gloss + variation | 47 clips present, 41 included | **Tested** | `dataset_report.json`. 6 clips excluded as a different sign variant. Only 4 clips in the test split |
| **ASL-Lex → ASL Citizen** | Source of ASL sign clips (main one) | RGB webcam video, mostly 640×480 at 30 fps; CSV splits with ASL-LEX gloss + code, participant id. No landmarks, no expression labels | Clips matched to split CSVs; mapped by gloss + ASL-LEX code | 316 clips, all included | **Tested** | ASL-LEX itself supplies no video. Licence: non-commercial research, no redistribution |
| **Target vocabulary mapping** | Restrict the system to ten signs; one sign per class | Source gloss + variant per clip | `src/vocabulary.py` rules; `scripts/build_custom10_dataset.py` verifies annotations, duplicates, signer-disjoint split | `custom10_samples.csv`, split, label maps (10 classes) | **Tested** | 0 integrity failures; 9 unit tests. Variant choices made by a non-signer — need expert confirmation |
| **MediaPipe hand landmarks** | Hand shape and motion | Video frames (BGR→RGB) | HandLandmarker, 2 hands, VIDEO mode; zero-fill when absent; 132 engineered features per frame | `(frames, 2, 21, 3)` raw; `(frames, 132)` features | **Tested** | Detected in 363/363 clips; 44.0% of frames, 92.4% within hand span. 10 clips have <10 hand frames. Handedness unverified |
| **MediaPipe face landmarks** | Face mesh for the hand+face models and detection reporting | Video frames | FaceLandmarker, 1 face, VIDEO mode; zero-fill when absent | `(frames, 478, 3)` raw mesh; `(frames, 20)` engineered features | **Tested** | Detected in 363/363 clips, 99.86% of frames. Locates a mesh; does **not** classify expression. Blendshape output is switched off |
| **MediaPipe pose landmarks** | Upper-body context | Video frames | PoseLandmarker; 32 engineered features | `(frames, 33, 4)`; `(frames, 32)` | **Tested** | Used only by the `hand_pose` / `face_hand_pose` modes; no accuracy gain measured |
| **Feature combination** | One tensor per clip for every model | Per-clip face mesh + hand + pose arrays | Concatenate → pad/truncate to 134 frames (train p95) + mask | `(134, 1598)` tensor, mask, label file | **Tested** | 357/357 fused, all with both modalities. Missing frames stay zero |
| **Model training** | Learn the ten signs | Fused tensors, signer-disjoint split 185 / 46 / 126 | Transformer encoder; 5 modes; class-weighted loss, augmentation, early stopping | Checkpoint, metrics, confusion matrix, `model_config.json` | **Tested** | Hand 86.5%, hand+face 88.9% (not significant), face-only failed (10.3%). Single seed; all overfit |
| **Inference + web prototype** | Predict a sign from a new video | Uploaded video or frame buffer | `SignPredictor`: MediaPipe → same features → model → top-k | Ranked signs, confidences, hand/face detection rates, warnings | **Tested** (file upload) / **Implemented** (webcam) | Raw-video accuracy equals offline accuracy. 2.5–3.7 s per clip on CPU. Webcam path not exercised |
| **Self-recorded dataset** | Evaluate on the team's own recordings | Not collected | Loader and evaluation hook exist, gated by `SELF_RECORDED_ENABLED = False` | None | **Blocked** (no data) | Hook reports "disabled"; no result exists or is claimed |
| **Facial-expression recognition** | Interpret the six facial categories | No labelled data | — | — | **Planned** | See §6 |

---

## 3. Report of findings

### A. Current system overview

**Purpose.** A capstone prototype that interprets isolated ASL signs from video, built to investigate whether facial information can be analysed alongside hand gestures.

**Scope.** Ten signs (above). One sign per clip, one signer in frame, front-facing. Not continuous signing, not sentence translation.

**Architecture and stages.**

1. Dataset build — map each clip's source annotation to a target word; verify; split by signer.
2. Landmark extraction — MediaPipe face, hand and pose per frame; missing detections zero-filled and counted.
3. Feature preparation — engineered hand/pose features plus raw face mesh, concatenated and padded.
4. Model — Transformer sequence encoder with attention pooling; variants read hands only, or face and hands jointly.
5. Inference — the same extraction and features applied to a new video, then top-k prediction.
6. Presentation — Flask upload page; webcam record-then-predict script.

### B. Dataset findings

| | WLASL | ASL Citizen (ASL-LEX-annotated) |
|---|---|---|
| Supplies | RGB video + gloss index | RGB video + ASL-LEX gloss/code |
| Does not supply | landmarks, facial-expression labels | landmarks, facial-expression labels |
| Clips present / included | 47 / 41 | 316 / 316 |
| Share of included data | 11.5% | 88.5% |

- **Availability of the ten words:** all ten exist in both sources. "Okay" exists as `ok` / `OK`.
- **Compatibility:** formats differ (resolution, frame rate, label scheme, signer ids) but both are plain video, so one extraction path serves both after the mapping step.
- **Incompatibility found:** the gloss "what" denotes different signs in the two sources; WLASL "fine" variation 1 is a different sign. Resolved by variant-aware mapping (6 exclusions).
- **Class balance:** 33–43 clips per class — balanced. **Source balance:** heavily ASL Citizen. **Split:** 185 / 46 / 126, with 33 / 11 / 13 signers and no signer shared.
- **Missing data:** no expression labels anywhere; no self-recorded clips; 0 corrupt or undecodable files; 0 byte-identical duplicates.
- **Limitations:** small; test set effectively single-source; cross-dataset signer identity unverifiable; spot-check of sign consistency covered 2 clips per source for 8 of the 10 words.

### C. Landmark extraction findings

Measured over all 363 clips (26,156 frames):

| Measure | Count | Percentage |
|---|---|---|
| Samples processed | 363 | 100% |
| Successful hand detection (≥1 frame) | 363 | 100% |
| Successful face detection (≥1 frame) | 363 | 100% |
| Both modalities detected | 363 | 100% |
| Partially processed (one modality only) | 0 | 0% |
| Failed | 0 | 0% |
| Hand detected in ≥50% of frames | 117 | 32.2% |
| Face detected in ≥50% of frames | 363 | 100% |
| Both in ≥50% of frames | 117 | 32.2% |
| Frames with a hand | 11,498 | 43.96% |
| Frames with a face | 26,120 | 99.86% |
| Frames with both | 11,490 | 43.93% |
| Hand frames within hand span | 11,498 of 12,439 | 92.44% |

By source: WLASL hand 59.1% of frames (96.2% in span), face 99.3%; ASL Citizen hand 41.8% (91.7% in span), face 99.95%.

**Reasons for missed detections.** Measured: 52.4% of frames fall before the first or after the last hand detection — rest position, hands out of view. Probable causes of the remaining in-span misses (not individually verified): motion blur, hand-over-hand or hand-over-face occlusion, hands leaving the frame edge, low resolution. Lowest in-span rates: come 82.3%, stop 87.4%. Ten ASL Citizen clips have fewer than 10 hand frames.

**Pending:** per-frame verification of handedness labels; detection rates on self-recorded or live-camera input.

### D. Current system limitations

- **Dataset compatibility.** Combining sources required a manual, sign-level check; gloss equality is not sign equality. The check was done by a non-signer.
- **Landmark detection reliability.** Faces are near-perfect; hands drop about 8% of in-view frames and more for fast or two-handed-contact signs. Clips with very few hand frames still get a prediction (with a warning below 20%).
- **Facial landmarks are not facial expressions.** The system outputs 478 mesh points per frame. It has never been trained on, and cannot output, "happy", "question" or any other category. A face detection rate of 100% says a face was located, nothing more.
- **Whether the face helps is unknown.** Hand+face scored 3 more clips of 126 (p = 0.55); the face-only model could not fit its training data under three settings, so the face branch's contribution is unverified in either direction. The earlier WLASL300 study in this repository found facial input reduced accuracy.
- **Sign ambiguity and context.** One English word can be several signs (shown here for "what" and "fine"), and one sign's meaning can depend on non-manual markers and sentence context. The system classifies isolated citation forms and assigns exactly one of ten labels to anything shown; it has no "none of these" output.
- **Real-time performance.** CPU-only: 26.8 frames/s processing with hands only, 18.3 with the face detector — below camera rate — and MediaPipe is 99.8% of the time. Record-then-predict, not streaming. Live latency **Pending**.
- **Statistical strength.** One seed, 126 test clips (±6 points at 95%), 46 validation clips; all models at 100% training accuracy.
- **Licensing.** ASL Citizen forbids redistribution and commercial use; data and derived features stay local, and sharing trained weights needs checking.

### E. Overall findings

- **Can do, verified:** build a verified ten-sign dataset from two sources; extract hand and face landmarks from every clip with failures handled and reported; produce combined features; train and evaluate gesture-only and hand+face models; classify a new video file end to end with the same accuracy as offline (86.5%); serve this through the web page.
- **Implemented, not verified:** webcam demo with the new model; self-recorded data hooks.
- **Incomplete:** facial-expression recognition (not started — no labels); evidence that facial information helps; expert confirmation of the label mapping; self-recorded evaluation; multi-seed results; the face-only failure's root cause.

---

## 4. Current-system flowchart (as implemented)

Solid boxes are code that ran in this session. Dashed boxes exist but are switched off or were not exercised. File names are the implementing modules.

```mermaid
flowchart TD
    A["Configuration<br/>src/config.py · src/vocabulary.py<br/>10 target words, paths, profile = custom10"] --> B

    subgraph DS["Dataset build — scripts/build_custom10_dataset.py"]
        B["Load dataset/manifest.csv<br/>363 clips"] --> C{"Source?"}
        C -->|WLASL| D["Look up WLASL index<br/>gloss + variation_id + signer"]
        C -->|ASL Citizen| E["Look up split CSVs<br/>ASL-LEX gloss + code + participant"]
        D --> F{"Annotation maps to a<br/>target word?<br/>vocabulary.map_annotation"}
        E --> F
        F -->|no| X1["split = excluded<br/>reason recorded (6 clips)"]
        F -->|yes| G["Assign class_id 0-9<br/>keep manifest split"]
        G --> H{"Checks: file exists, SHA-1 unique,<br/>signers disjoint across splits,<br/>10 classes in every split"}
        H -->|fail| X2["Exit non-zero,<br/>list failures"]
        H -->|pass| I["custom10_samples.csv<br/>split + label maps<br/>357 included"]
    end

    SR["Self-recorded clips<br/>custom10.load_self_recorded_rows<br/>SELF_RECORDED_ENABLED = False"]:::off -.->|"disabled, returns nothing"| I

    I --> J
    X1 --> J

    subgraph EX["Landmark extraction — scripts/run_custom10_extraction.py (all 363 clips)"]
        J["Decode video with OpenCV<br/>frame BGR to RGB, optional crop off"] --> K{"Decodable?"}
        K -->|no| X3["status = error<br/>message logged, run continues"]
        K -->|yes| L["MediaPipe FaceLandmarker<br/>478 x 3 per frame"]
        K -->|yes| M["MediaPipe HandLandmarker<br/>2 x 21 x 3 per frame"]
        K -->|yes| N["MediaPipe PoseLandmarker<br/>33 x 4 per frame"]
        L --> O{"Detected in<br/>this frame?"}
        M --> O
        N --> O
        O -->|no| P["Zero-fill the frame<br/>count as not detected"]
        O -->|yes| Q["Store landmarks"]
        P --> R["Engineered features<br/>hand 132 · pose 32 · face 20"]
        Q --> R
        R --> S["Detection report per clip<br/>both / hand_only / face_only / neither / error<br/>result: 363 both, 0 other"]
    end

    S --> T

    subgraph FU["Feature fusion — build_custom10_multimodal_features.py (357 included)"]
        T["Concatenate per frame<br/>face mesh 1434 + hand 132 + pose 32 = 1598"] --> U["Pad or truncate to 134 frames<br/>(train 95th percentile) + mask"]
        U --> V["Label file with class_id<br/>and per-modality frame counts"]
    end

    V --> W

    subgraph TR["Training — scripts/train_custom10.py · src/train.py"]
        W["MultimodalSignDataset<br/>train 185 · val 46 · test 126"] --> Y["model_factory.build_model(mode)"]
        Y --> Y1["hand: Transformer on hand slice"]
        Y --> Y2["face_hand: joint Transformer<br/>on face + hand tokens"]
        Y --> Y3["hand_pose · face · face_hand_pose"]
        Y1 --> Z["Fit: class-weighted CE, augmentation,<br/>early stopping on val loss"]
        Y2 --> Z
        Y3 --> Z
        Z --> AA["Evaluate: accuracy, precision,<br/>recall, F1, confusion matrix"]
        AA --> AB["checkpoint.pt + model_config.json<br/>(mode, label map, target length)"]
    end

    AB --> AC

    subgraph INF["Inference — src/inference.py · app.py · scripts/evaluate_custom10.py"]
        AC["SignPredictor loads checkpoint<br/>and model_config.json"] --> AD{"Label map equals<br/>vocabulary?"}
        AD -->|no| X4["PredictorLoadError"]
        AD -->|yes| AE["Input: uploaded video file"]
        WC["Webcam frame buffer<br/>scripts/run_webcam_demo.py<br/>not exercised (no camera)"]:::off -.-> AF
        AE --> AF{"Frames read?"}
        AF -->|no| X5["Error message to user<br/>upload deleted"]
        AF -->|yes| AG["Per frame: hand detector always;<br/>face / pose detector if the model<br/>uses it or reporting is on"]
        AG --> AH["Same feature layout as training<br/>zeros where nothing detected"]
        AH --> AI["Pad or truncate, forward pass, softmax"]
        AI --> AJ{"Hand (or face, if used)<br/>in under 20% of frames?"}
        AJ -->|yes| AK["Attach low-detection warning"]
        AJ -->|no| AL["Top-k of the 10 signs"]
        AK --> AL
        AL --> AM["Output: ranked signs, confidence,<br/>hand and face detection rates, timing<br/>upload deleted"]
    end

    FE["Facial-expression classification<br/>NOT IMPLEMENTED<br/>no labels, no model"]:::missing -.-> AM

    classDef off stroke-dasharray: 5 5,fill:#f5f5f5,color:#555;
    classDef missing stroke-dasharray: 5 5,fill:#fde8e8,color:#7a1f1f;
```

Notes on the diagram:

- The face mesh enters the prediction only when a face-inclusive model is loaded. With the default hand-only model the face detector runs for reporting alone.
- There is no rejection class: every processed clip is assigned one of the ten signs.
- The archived `wlasl300` inference profile is omitted; it cannot load without restored metadata.

---

## 5. Future-system flowchart (proposed)

Everything in this diagram beyond the "existing" group is **Planned**. The design choice it encodes: emotion and question marking are **two separate outputs**, and sign recognition keeps its gesture-only path so the multimodal variant always has a baseline to beat.

```mermaid
flowchart TD
    IN["Video input<br/>file or webcam"] --> MP["MediaPipe: hands + face mesh<br/>(existing)"]
    MP --> QC{"Per-frame detection<br/>and quality check"}
    QC -->|"hand missing"| HM["Mask hand frames<br/>flag low hand coverage"]
    QC -->|"face missing or<br/>hand occluding face"| FM["Mask face frames<br/>flag low face coverage"]
    QC -->|ok| HF
    HM --> HF
    FM --> FF

    subgraph EXIST["Existing (Tested)"]
        HF["Hand features, 132 per frame"] --> GM["Gesture model<br/>hand-only Transformer"]
        GM --> GS["Sign probabilities<br/>10 signs — BASELINE"]
    end

    QC -->|ok| FF
    subgraph NEWF["Phase 2 — facial features (Planned)"]
        FF["Face normalisation:<br/>remove head translation / scale / rotation"] --> FD["Descriptors per frame:<br/>brows, eyes, mouth, head pose,<br/>optionally MediaPipe blendshapes"]
        FD --> FT["Temporal window:<br/>dynamics relative to the signer's<br/>own neutral baseline"]
    end

    subgraph NEWC["Phase 3 — two facial heads (Planned)"]
        FT --> EM["Affect head<br/>happy · sad · angry · disgust · scared · neutral<br/>one label per clip"]
        FT --> QM["Linguistic-marker head<br/>question marking: none / present<br/>(later: yes-no vs wh)<br/>independent of affect"]
    end

    subgraph NEWM["Phase 4 — integration (Planned)"]
        GS --> LF["Late fusion / rule layer"]
        QM --> LF
        EM --> LF
        HF --> EF["Alternative: early or joint fusion<br/>hand + face tokens in one model"]
        FT --> EF
        EF --> MS["Sign probabilities — MULTIMODAL"]
        LF --> INT["Interpretation:<br/>sign + question marker + affect"]
    end

    GS --> CMP{"Phase 5 — is multimodal<br/>significantly better than baseline<br/>on signer-independent test data?"}
    MS --> CMP
    CMP -->|no| KEEP["Deploy gesture-only sign model;<br/>show facial outputs as separate,<br/>clearly labelled information"]
    CMP -->|yes| USE["Deploy multimodal sign model"]
    KEEP --> OUT
    USE --> OUT
    INT --> OUT

    OUT["Phase 6 — prototype output<br/>Sign: WHAT · Question marker: present ·<br/>Affect: neutral · confidence and coverage flags<br/>no video stored"]

    DATA["Phase 1 — labelled data<br/>affect labels + question-marker labels<br/>ethics approval for recordings"]:::dep -.->|"required before<br/>any head can be trained"| NEWC

    classDef dep fill:#fff4d6,color:#5a4300,stroke-dasharray: 5 5;
```

---

## 6. Development roadmap: six facial categories

### 6.1 The distinction that shapes the plan

The six requested categories are not one kind of thing:

| Category | Kind of information | Typical facial behaviour | Time course |
|---|---|---|---|
| Happy, Sad, Angry, Disgust, Scared | **Affective** — the signer's displayed emotion | Whole-face configurations | Can persist across many signs |
| Question | **Linguistic / grammatical** — a non-manual marker that is part of ASL grammar | In ASL, yes/no questions are typically marked with raised brows and a forward head tilt; wh-questions with lowered, furrowed brows | Tied to the scope of the question, often aligned with particular signs |

Consequences:

- **A question is not an emotion.** A signer can ask a question while happy, sad or neutral. Putting "question" into one six-way softmax with the emotions forces the model to choose between things that co-occur.
- **They share facial muscles.** Furrowed brows mark a wh-question and also appear in anger; raised brows mark a yes/no question and also appear in surprise or fear. A classifier trained only on emotions will tend to read a wh-question as "angry". This is the main technical risk and must be measured directly.
- **Dataset:** emotion datasets (hearing, non-signing faces) contain no question marking; sign-language corpora with non-manual annotation contain little labelled emotion. No single existing source is expected to cover both.
- **Annotation:** two independent label fields per clip — affect (single choice including neutral) and question marking (none / yes-no / wh) — annotated separately, the linguistic one by, or checked by, a fluent signer.
- **Model:** two output heads, not one. Affect: 6-way including neutral. Question: binary first, three-way later.
- **Evaluation:** separate metrics per head, plus an explicit cross-confusion test (wh-question clips scored by the affect head; angry clips scored by the question head).

"Scared" is treated as the "fear" category of standard emotion datasets.

### 6.2 Phases

#### Phase 1 — Data and annotation

| | |
|---|---|
| **Objective** | Obtain ethically usable, labelled data for affect and for question marking, and a written annotation scheme. |
| **Required changes** | (a) Record that WLASL and ASL Citizen contain **no** expression or non-manual labels — verified: their annotations are gloss, signer and split only. (b) Shortlist external sources and check each licence and content before use. (c) Write the annotation guide (two fields, definitions, examples, "unsure" option). (d) Design the self-recording protocol. (e) Extend the self-recorded manifest (`config.SELF_RECORDED_MANIFEST_PATH`) with `affect` and `question_marker` columns. |
| **Dependencies / datasets** | *Affect candidates to evaluate* (licence and access to be confirmed, not yet obtained): FER-2013, CK+, RAF-DB, AffectNet — all hearing, non-signing faces, mostly still images. *Question-marker candidates:* ASL corpora with non-manual annotation, e.g. the Boston University ASLLRP / NCSLGR materials — availability, licence and label coverage **to be verified**. *Own recordings:* the ten signs produced with and without question marking and with posed affect; requires institutional ethics approval and informed consent covering face video. |
| **Expected output** | Data inventory with licence status; annotation guide; approved ethics application; pilot set of labelled clips. |
| **Evaluation method** | Two annotators label the same pilot subset; report Cohen's kappa per field. Count clips per class per signer. |
| **Completion criteria** | Kappa ≥ 0.6 on both fields; at least 5 signers; at least 30 clips per affect class and per question class; every source has a documented licence permitting this use. |
| **Risks / blockers** | Ethics approval lead time (blocks all recording). No suitable signer-performed emotion data may exist → reliance on posed self-recordings, which limits realism. Emotion datasets are not signers: domain gap. Posed emotion differs from spontaneous. Licences may forbid the intended use. Grammatical labelling needs ASL expertise the team may not have. |

#### Phase 2 — Facial feature extraction

| | |
|---|---|
| **Objective** | Turn the face mesh into descriptors that capture expression rather than identity or head position. |
| **Required changes** | Start from what exists: 478-point mesh for every clip (**Tested**) and 20 engineered features in `src/face_features.py` — brow raise, brow distance, eye aspect ratio, mouth opening/width, head pitch/yaw/roll and their velocities (**Implemented**, computed for all 363 clips, unused by current models). Add: per-signer neutral baseline subtraction; optional MediaPipe blendshapes (supported by the model file, currently `output_face_blendshapes=False`); a hand-over-face occlusion flag using the existing hand landmarks. |
| **Static or temporal?** | Both, for different heads. Affect can be attempted from a few peak frames. Question marking needs temporal features: it is defined by brow and head movement relative to the signer's resting face over the span of the sign, and head tilt is a motion. |
| **Dependencies** | Phase 1 pilot clips for checking that features move as expected. |
| **Expected output** | Feature module with a documented column list; per-frame validity mask; plots of key features on labelled pilot clips. |
| **Evaluation method** | Sanity tests: do brow features separate marked from unmarked question clips of the same signer (effect size)? Are features stable under head translation and scale? Share of frames masked for occlusion. |
| **Completion criteria** | Features computed for 100% of clips with a validity mask; invariance tests pass; at least one feature shows a clear, reported separation on pilot data — or the absence of one is documented. |
| **Risks / blockers** | Hands frequently cover the face while signing, corrupting the mesh without a "missing" signal. Webcam resolution limits subtle brow measurement. Glasses and fringes affect brow landmarks. Neutral baseline needs rest frames (present here: about half of each clip). |

#### Phase 3 — Facial-expression recognition

| | |
|---|---|
| **Objective** | Train and evaluate the affect head and the question-marker head as two separate classifiers. |
| **Required changes** | New training script alongside `scripts/train_custom10.py`; two heads; signer-disjoint splits reusing the builder's leakage checks. First resolve the current face-only training failure (Part 1 §6.2) — the face branch must be shown to fit *something* before it is trusted. |
| **Models to compare** | Lightweight first: logistic regression / SVM / gradient boosting on clip-level feature statistics; small MLP; small GRU or Transformer on the feature sequence. Image-based comparison: a compact pretrained CNN (e.g. MobileNet-class) on face crops for affect only — more accurate on emotion benchmarks in general, but heavier, less private, and trained on non-signers. |
| **Dependencies** | Phases 1 and 2. |
| **Procedure** | Split by signer. Class-weighted loss or resampling for imbalance. Several seeds. Majority-class and gesture-only baselines reported beside every result. No clip, signer or near-duplicate across splits. If external emotion data is used for training, test on signer data only. |
| **Expected output** | Two trained heads; metrics per head; cross-confusion analysis. |
| **Evaluation method** | Per head: accuracy, macro precision / recall / F1, confusion matrix, on unseen signers. Cross-confusion: rate at which wh-question clips are labelled "angry" and vice versa. |
| **Completion criteria** | Each head beats its majority-class baseline with non-overlapping 95% intervals on unseen signers; cross-confusion rate reported; landmark-versus-image comparison reported for affect. |
| **Risks / blockers** | Too little data for anything beyond the simplest models. Emotion models trained on hearing faces misreading grammatical expressions. Posed data inflating scores. Results that do not transfer from still-image datasets to video. |

#### Phase 4 — Multimodal integration

| | |
|---|---|
| **Objective** | Combine hand and facial information, and find out whether it changes interpretation. |
| **Required changes** | Two tracks. *Recognition track:* does the face improve classification of the ten signs? Early fusion (concatenate features), joint fusion (existing `face_hand` mode, **Tested**), late fusion (average or learn weights over gesture and face model outputs — new). *Interpretation track:* keep the sign from the gesture model and attach the question marker and affect as separate outputs — e.g. WHAT + question marker, or REALLY with versus without question marking. |
| **Dependencies** | Phase 3 heads; the existing gesture-only model, which must stay runnable as the baseline (`hand_only_transformer`). |
| **Ambiguity study** | Collect minimal pairs: the same sign with and without question marking (candidates in this vocabulary: REALLY, WHAT, OKAY, FINE, COME, GO). Measure whether the system distinguishes the two readings, which the gesture-only model cannot by construction. |
| **Expected output** | Fusion models; a rule or learned layer producing sign + marker + affect; minimal-pair results. |
| **Evaluation method** | §7. Paired comparison against the gesture-only baseline on identical test clips. |
| **Completion criteria** | Each fusion variant compared with the baseline using a paired test over several seeds; minimal-pair accuracy reported; a written decision on which sign model to deploy. |
| **Risks / blockers** | Fusion adds parameters without benefit — as measured so far in this project (WLASL300: face reduced accuracy; ten-sign: +2.4 points, not significant). Isolated dictionary-style clips contain little question marking, so the benefit may only appear on purpose-recorded data. |

#### Phase 5 — Evaluation

| | |
|---|---|
| **Objective** | Decide, with evidence, whether facial information improves interpretation or only adds complexity. |
| **Required changes** | Extend `scripts/evaluate_custom10.py` to report the facial heads and paired statistics; add self-recorded evaluation once data exists. |
| **Dependencies** | Phases 3–4; self-recorded test set. |
| **Expected output** | One results table per §7; a go / no-go statement. |
| **Evaluation method** | Ten signs: accuracy, macro precision / recall / F1, confusion matrix. Facial heads: the same, separately. Gesture-only versus multimodal: McNemar test on paired predictions, mean ± sd over ≥ 5 seeds, latency per configuration. |
| **Completion criteria** | All cells of the §7 table filled from runs; the deployment decision follows the pre-stated rule in §7. |
| **Risks / blockers** | Test set too small to detect realistic gains (126 clips resolves only differences of roughly 8+ points). Open-data and self-recorded results disagreeing. |

#### Phase 6 — Real-time prototype

| | |
|---|---|
| **Objective** | Show sign, question marker and affect in the existing web prototype, with measured latency. |
| **Required changes** | `src/inference.py`: return the two facial outputs with their coverage flags. `templates/index.html`: three clearly separated fields — "Sign", "Question marker (grammatical)", "Facial affect" — each able to show "not enough face data". Optional: browser camera capture with on-device or in-memory processing. |
| **Dependencies** | Phase 5 decision; a machine with a camera. |
| **Expected output** | Working demo; latency and stability report. |
| **Evaluation method** | End-to-end latency from end of recording to result (mean, p95); processing frames/s; detection coverage per session; prediction stability across repeated performances of the same sign. Baseline today: 2.5 s hand-only, 3.7 s with face, per 2.2 s clip on CPU. |
| **Completion criteria** | Latency target stated and met or missed with numbers; live test on at least 3 signers; privacy checklist satisfied. |
| **Privacy** | Keep the current behaviour: uploads are deleted immediately after prediction (verified) and only prediction text is logged. Do not store video unless a specific, consented purpose requires it. Faces are biometric data; affect inference is sensitive — show it as an estimate, never store it against an identity, and state on the page what is processed. |
| **Risks / blockers** | CPU speed: MediaPipe is 99.8% of processing time, so more model work is cheap but more detectors are not. Showing an emotion guess to a user can mislead or offend; a wrong "angry" on a wh-question is a predictable failure. |

### 6.3 Realistic order

```mermaid
flowchart LR
    P0["Now: confirm label mapping<br/>fix face-only training failure<br/>multi-seed baseline"] --> P1
    E["Ethics approval<br/>(start immediately — longest lead time)"] --> P1
    P1["Phase 1<br/>data + annotation"] --> P2["Phase 2<br/>facial features"]
    P1 --> P3
    P2 --> P3["Phase 3<br/>two facial heads"]
    P3 --> P4["Phase 4<br/>integration"]
    P0 --> P4
    P4 --> P5["Phase 5<br/>evaluation + decision"]
    P5 --> P6["Phase 6<br/>prototype"]
    EX["Existing 363 clips<br/>(no labels needed for feature work)"] -.-> P2
```

- **Start now, in parallel:** the ethics application (it gates every recording), expert review of the label mapping, the face-only failure, and repeating the baseline over several seeds.
- **Phase 2 can begin before Phase 1 finishes**, on the 363 existing clips, because features need no labels — only their validation does.
- **Phase 3 cannot begin without Phase 1 labels.** This is the critical path.
- **Phase 6 is last by necessity:** it should display only what Phase 5 has shown to work.

---

## 7. Comparison framework: gesture-only versus gesture + facial information

**Question.** Does adding facial information improve interpretation of the ten signs, beyond what its extra parameters and compute would explain?

**Fixed across all arms.** Same train / val / test clips and signer-disjoint split; same training recipe, epochs budget and early-stopping rule; same seeds (≥ 5); same hand features. Test set untouched until the end. The gesture-only arm is always re-run alongside, never quoted from an earlier run.

**Arms**

| Arm | Input | Purpose | Status |
|---|---|---|---|
| A. Gesture-only | hands | Baseline | **Tested** (1 seed): 86.51% |
| B. Hands + pose | hands, pose | Does body context help? | **Tested** (1 seed): 86.51% |
| C. Joint fusion | face mesh + hands | Current multimodal model | **Tested** (1 seed): 88.89% |
| D. Early fusion | engineered face features + hands, concatenated | Cheaper facial input | Planned |
| E. Late fusion | gesture model + facial heads, combined at decision level | Uses Phase 3 heads | Planned |
| F. Capacity control | hands only, model enlarged to arm C's parameter count | Separates "face helps" from "bigger model helps" | Planned |
| G. Shuffled-face control | arm C with each clip's face sequence swapped for another clip's | If accuracy is unchanged, the face is not being used | Planned |
| H. Face-only | face mesh | Is there any sign signal in the face? | **Tested**: failed to train (10.3%), cause open |

**Metrics.** Accuracy, macro precision, recall, F1; per-class recall; confusion matrix; top-3 accuracy; parameters; processing time per clip and frames/s; share of clips with a low-detection warning.

**Statistics.** McNemar's exact test on paired test predictions (arm versus A); mean ± standard deviation over seeds; 95% interval on accuracy. Current evidence, arm C versus A: 7 clips gained, 4 lost, p = 0.55 — no demonstrated difference.

**Slices.** By source (WLASL / ASL Citizen / self-recorded); by sign; by hand-detection coverage (clips below versus above 20%); minimal pairs with and without question marking (Phase 4).

**Decision rule, fixed in advance.** Adopt a multimodal sign model only if (1) it beats arm A with p < 0.05 on the paired test **and** its mean over seeds exceeds A's by more than one standard deviation, (2) it also beats the capacity control F, (3) the shuffled-face control G scores lower than the real-face model, and (4) the added latency is acceptable for the prototype. Otherwise deploy gesture-only and present facial outputs as separate information.

**Results table to complete**

| Arm | Test acc (mean ± sd, n seeds) | Macro F1 | p vs A | Params | s / clip | Verdict |
|---|---|---|---|---|---|---|
| A | 86.51% (1 seed) | 0.864 | — | 219,691 | 2.52 | baseline |
| B | 86.51% (1 seed) | 0.858 | Pending | 222,763 | Pending | — |
| C | 88.89% (1 seed) | 0.881 | 0.55 | 483,563 | 3.68 | not shown to differ |
| D, E, F, G | Pending | Pending | Pending | Pending | Pending | — |
| H | 10.32% (failed) | 0.019 | — | 482,347 | Pending | unresolved |

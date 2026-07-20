# Sign Language Recognition Project

---

# Milestone 1 — Development Environment & Dataset Preparation

- [x] Setup Python environment
- [x] Install required dependencies
- [x] Configure MediaPipe and OpenCV
- [x] Verify webcam access
- [x] Prepare How2Sign dataset
- [x] Extract and crop sign language video clips
- [x] Validate processed video dataset

Goal:
Prepare the development environment and create a clean, reproducible sign language video dataset for facial feature extraction.

---

# Milestone 2 — Facial Landmark Extraction & Feature Engineering

- [x] Implement MediaPipe Face Landmarker
- [x] Detect facial landmarks from sign language videos
- [x] Extract raw facial landmarks
- [x] Identify important facial regions:
    - [x] Eyebrows
    - [x] Eyes
    - [x] Mouth
    - [x] Head movement
- [x] Engineer facial expression features
- [x] Normalize facial measurements
- [x] Visualise facial landmarks
- [x] Save extracted facial features
- [x] Perform full dataset facial feature extraction

Goal:
Convert facial movements into numerical feature representations that capture sign language facial expressions and can be used for machine learning.

---

# Milestone 3 — Facial Feature Dataset Preparation

- [x] Generate complete facial feature dataset
- [x] Validate extracted features
- [x] Remove corrupted samples
- [x] Analyse facial detection quality
- [x] Define facial expression categories used in sign language
- [x] Prepare feature-label mapping
- [x] Encode sign language labels
- [x] Perform feature preprocessing
- [x] Normalize feature sequences
- [x] Split dataset:
    - [x] Training set
    - [x] Validation set
    - [x] Testing set

Goal:
Create a machine-learning-ready dataset where facial movement sequences are linked with corresponding sign language meanings.

> **Scientific interpretation, corrected (Milestone 3 audit):** the only repeated-class
> label available (How2Sign's CATEGORY column) is a heuristic sentence-type label
> derived from keyword matching on English sentence translations - not a sign gloss,
> sign ID, or manually annotated facial-expression/non-manual-marker label. The dataset
> this milestone produced supports **weakly supervised sentence-category classification
> based on facial dynamics** (an exploratory/proof-of-concept task), not sign-language
> meaning recognition. See `Milestone_3_Facial_Feature_Dataset_Preparation_Report.md`
> for the full label-source analysis.

---

# Milestone 4 — Multimodal (Face + Hand + Pose) Dataset Preparation

- [x] Search repository for gloss/sign-ID/ELAN annotation (none found - see
      `docs/milestone4_feasibility_assessment.md`)
- [x] Evaluate label sufficiency for gloss/sign recognition (insufficient -
      only the Milestone 3 heuristic sentence-category label exists)
- [x] Design hand landmark + feature extraction (MediaPipe HandLandmarker,
      2 hands, `src/hand_pose_features.py`, `extract_hand_pose_landmarks.py`,
      `extract_hand_pose_features.py`)
- [x] Design pose landmark + feature extraction (MediaPipe PoseLandmarker,
      upper-body subset)
- [x] Design face + hand + pose feature fusion -> `(frames, 184)`
      (`build_multimodal_dataset.py`)
- [x] Design multimodal dataset validation strategy
      (`validate_multimodal_dataset.py`)
- [x] Smoke-test the pipeline end-to-end on sample clips
- [ ] Run full-dataset batch extraction (`--all`) over all 870 accepted clips
- [ ] Missing-frame interpolation for hand/pose (mirroring
      `clean_facial_features.py`)
- [ ] Feature scaling + sequence-length normalization for the multimodal array
- [ ] Multimodal train/val/test split (video-group-safe, mirroring Milestone 3)

Goal:
Extend the facial-only Milestone 2/3 pipeline into a multimodal
(face + hand + pose) feature dataset, so a future sequence model has manual
(hand shape/motion) and body (arm/torso movement) signal alongside facial
non-manual features - **without** fabricating gloss labels that don't exist
in the source data.

> **Scope note:** per the feasibility assessment, this milestone is scoped
> to Option A ("hand + face dataset preparation") of the three candidate
> directions evaluated, since it is the only one achievable without
> sourcing a new external gloss-annotated corpus. See
> `docs/milestone4_feasibility_assessment.md` for the full comparison of
> options A/B/C and their prerequisites.

---

# Milestone 5 — Transformer-based Multimodal Recognition Model

> **Superseded plan note:** the original Milestone 5 planned a simple
> LSTM/GRU sequence model. The project instead migrated to WLASL gloss
> labels ([[project_wlasl_migration]]) and, after four BiLSTM-era baselines
> all underperformed a Hand+Pose baseline on facial fusion, moved directly
> to a researched Transformer architecture rather than iterating on
> LSTM/GRU further. See `docs/research_existing_slr_facial_models.md` and
> `docs/architecture_selection.md` for the literature review and
> architecture decision behind this jump.

- [x] Prepare temporal multimodal feature sequences (WLASL300 face+hand+pose,
      signer-safe split - `docs/wlasl300_migration_report.md`)
- [x] Review existing SLR architectures (skeleton/landmark vs RGB-video vs
      hybrid two-stream - `docs/research_existing_slr_facial_models.md`)
- [x] Select architecture: Transformer branches (face, hand+pose) + joint
      Transformer fusion (`docs/architecture_selection.md`, Option C)
- [x] Implement `TransformerSequenceEncoder`
      (`src/models/transformer_encoder.py`) and fusion variants
      (`src/models/fusion_variants.py`): `CrossModalAttentionSLRModel`,
      `JointTransformerFusionSLRModel`, `ConcatTransformerFusionSLRModel`,
      `SingleBranchTransformerSLRModel`
- [x] Tune hyperparameters: learning rate, batch size, `d_model`/`nhead`/
      layers, dropout, weight decay, label smoothing (`docs/final_experiment_report.md` Section 5)
- [x] Add regularization/augmentation toolkit for the small-sample regime:
      class-weighted loss, focal loss, label smoothing, landmark
      augmentation (`src/preprocessing/landmark_augmentation.py`)
- [x] Evaluate model performance (train/val/test accuracy, top-5, macro-F1/P/R
      for every experiment - `docs/final_experiment_report.md` Section 6)
- [x] Analyse prediction errors (per-class accuracy, confidence analysis,
      confidently-wrong examples - `outputs/models/wlasl300_analysis/`)

Goal:
Recognise WLASL gloss classes from sequential multimodal (face + hand +
pose) landmark features using a Transformer-based architecture, and
determine whether facial non-manual markers add complementary signal over
hand/pose alone. Superseded the original weakly-supervised How2Sign
sentence-category framing once WLASL provided real gloss labels.

---

# Milestone 6 — Evaluation, Ablation and Research Analysis

- [x] Repository audit: confirm final model files, training scripts,
      checkpoints, and dataset split (`outputs/models/wlasl300_*/`,
      `dataset/metadata/wlasl300_split.csv`)
- [x] Full experiment table (A-H): hand-only, hand+pose, face-only,
      face+hand, face+hand+pose Transformers; concat and gated fusion
      baselines; joint-Transformer fusion final model
      (`docs/final_experiment_report.md` Section 6)
- [x] Confusion matrices for every experiment
      (`outputs/models/wlasl300_*/test_confusion_matrix.csv`)
- [x] Per-class accuracy across all experiments
      (`outputs/models/wlasl300_analysis/per_class_accuracy.csv`)
- [x] Confidence analysis (mean softmax confidence, correct vs. incorrect)
      and confidently-wrong error examples
      (`outputs/models/wlasl300_analysis/confidence_analysis.json`,
      `confidently_wrong_examples.csv`)
- [x] Facial-contribution analysis: aggregate accuracy delta, per-video
      overlap between hand-only-correct and face+hand-correct predictions
      (`outputs/models/wlasl300_hybrid/facial_contribution_analysis.json`)
- [x] Ablation study reading the experiment table as controlled changes
      (pose on/off, BiLSTM vs Transformer, fusion mechanism)
      (`docs/final_experiment_report.md` Section 7)
- [x] Publication-quality write-up: `docs/final_experiment_report.md`
      (objective, methodology, architecture, dataset, preprocessing,
      experiments, ablation, limitations, future improvements)
- [x] Reproducibility: seed=42 throughout, re-run baselines confirmed
      bit-identical

Goal:
Answer, with evidence: "Does facial information improve sign recognition,
and was the original naive-fusion failure caused by facial information
being unhelpful or by the architecture/training recipe?" Produce a
publication-quality experimental report suitable for the project write-up.

---

# Milestone 7 — System Integration and Demonstration

> **Model selection note:** per `docs/final_experiment_report.md`'s
> controlled ablation, the production model is the **Hand-only Transformer**
> (`outputs/models/wlasl300_hybrid/exp_a_hand_only_transformer/`), not the
> face+hand joint-fusion model originally planned as "the winning
> checkpoint" when this milestone was first drafted - see
> `docs/system_integration_report.md` Section 1.

- [x] Convert the selected checkpoint
      (`outputs/models/wlasl300_hybrid/exp_a_hand_only_transformer/`) into an
      interpretation-output pipeline (top-k gloss predictions, not raw
      logits) - `src/inference.py::SignPredictor`
- [x] Integrate the trained recognition model into an inference
      script/service (`src/inference.py`, shared by both demo surfaces)
- [x] Develop a demonstration interface accepting video input - Flask web
      UI (`app.py`, `templates/index.html`) and a live webcam demo
      (`scripts/run_webcam_demo.py`)
- [x] Connect camera/video input pipeline (MediaPipe extraction ->
      feature engineering -> model inference, end-to-end) - verified via
      Flask test client and real WLASL video files
- [x] Display prediction results (top-5 glosses + confidence, processing
      FPS, hand-detection rate, session/persistent prediction history,
      error handling for bad files/corrupt video/missing checkpoint)
- [x] Automated unseen-signer evaluation: full WLASL300 test split (300
      signer-disjoint videos) run through the live pipeline end-to-end
      (`scripts/validate_inference_pipeline.py`) - also validates the
      deployed pipeline reproduces the offline-reported accuracy
- [ ] Manual real-time testing with different lighting, camera angles, and
      hand positions - requires a live human tester with a camera, which
      this environment cannot perform; checklist in
      `docs/system_integration_report.md` Section 4
- [ ] Analyse failure cases in the live demonstration setting (distinct
      from the offline test-set analysis in Milestone 6) - blocked on the
      manual testing item above
- [ ] Prepare final project presentation and documentation (screenshots of
      the running Flask/webcam demo still needed - `docs/system_integration_report.md`
      Section 3)

Goal:
Package the Milestone 5/6 research result (the Hand-only Transformer) into
an end-to-end demonstrable system, and validate it beyond the offline
WLASL300 test split. The automated/engineering portions are complete; live
human-tester validation (lighting/angle/position variation, screenshots)
remains open and requires a session with camera/display access.

Goal:
Package the Milestone 5/6 research result (the Joint-Transformer face+hand
model) into an end-to-end demonstrable system, and validate it beyond the
offline WLASL300 test split.

---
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

# Milestone 5 — Facial + Multimodal Expression Recognition Model Development

- [ ] Prepare temporal multimodal feature sequences (Milestone 4 output)
- [ ] Design baseline recognition model
- [ ] Train LSTM/GRU sequence model
- [ ] Tune hyperparameters:
    - [ ] Learning rate
    - [ ] Batch size
    - [ ] Sequence length
    - [ ] Hidden layers
- [ ] Evaluate model performance
- [ ] Analyse prediction errors
- [ ] Improve model using advanced methods if required:
    - [ ] Bidirectional LSTM
    - [ ] Attention mechanism
    - [ ] Transformer-based sequence modelling

Goal:
Recognise sentence-category patterns from sequential multimodal
(face + hand + pose) features. See Milestone 3/4 label-source notes: this
remains weakly supervised sentence-category classification, not gloss-level
sign recognition, unless a gloss-annotated corpus is separately sourced.

---

# Milestone 6 — Recognition System Integration

- [ ] Convert recognised patterns into interpretation output
- [ ] Integrate trained multimodal recognition model
- [ ] Develop Flask web interface
- [ ] Connect camera/video input pipeline
- [ ] Display prediction results
- [ ] Create user interaction interface

Goal:
Develop an end-to-end system that receives video input and provides
predicted sign language interpretation output.

---

# Milestone 7 — Real-Time Testing, Evaluation & Documentation

- [ ] Perform real-time testing
- [ ] Test with different users
- [ ] Test different lighting conditions
- [ ] Evaluate recognition accuracy
- [ ] Measure system performance:
    - [ ] Accuracy
    - [ ] Precision
    - [ ] Recall
    - [ ] F1-score
- [ ] Analyse failure cases
- [ ] Improve system reliability
- [ ] Complete final documentation
- [ ] Prepare project presentation

Goal:
Evaluate the robustness of the developed sign language recognition system and document the final results.

---
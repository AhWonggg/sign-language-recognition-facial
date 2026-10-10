# Transformer-based Isolated Sign Language Recognition

Transformer-based isolated sign language recognition with multimodal
facial landmark investigation.

The current system recognises ten isolated ASL signs from MediaPipe hand
(and optionally face) landmarks using a Transformer sequence model - see
"Current system" below. An earlier production model covered 296 WLASL
glosses from hand landmarks. A separate research phase
(Milestones 2-6) investigated whether fusing facial non-manual-marker
landmarks alongside hand/pose data could improve recognition; a controlled
ablation (`docs/final_experiment_report.md`) found that it does not on this
isolated single-word dataset, and facial input was excluded from the final
production model as a result. That investigation - MediaPipe facial
landmark extraction, feature engineering, and eight Transformer fusion
architectures - is documented in full below and in `docs/` as an
**experimental research component**, not the production model. See
`docs/system_integration_report.md` for the deployed system.

## Current status

| Phase | Outcome |
|---|---|
| Milestones 1-4 | Facial + hand + pose landmark extraction and dataset preparation (How2Sign, then migrated to WLASL - see `docs/wlasl300_migration_report.md`) |
| Milestone 5 | Transformer architecture research and selection (`docs/architecture_selection.md`) |
| Milestone 6 | Full experiment ablation (A-H) + controlled facial-contribution analysis - **facial landmarks do not improve isolated-gloss recognition here**; hand-only Transformer is the best model (27.3% test acc / 55.0% top-5 on WLASL300, 296 classes). Full report: `docs/final_experiment_report.md` |
| Milestone 7 | System integration: production inference pipeline (`src/inference.py`), Flask demo (`app.py`), webcam demo (`scripts/run_webcam_demo.py`). Report: `docs/system_integration_report.md` |
| Ten-sign system (2026-10) | Vocabulary narrowed to ten signs on WLASL + ASL Citizen (357 clips, signer-independent split). MediaPipe found a hand and a face in all 363 clips. Hand-only Transformer: 86.5% test accuracy on 126 unseen-signer clips; hand + face: 88.9%, not a statistically significant difference (McNemar p = 0.55). Reports: `docs/custom10_part1_report.md`, `docs/custom10_part2_findings_and_roadmap.md` |

## Current system: ten ASL signs (WLASL + ASL Citizen)

The active pipeline recognises ten isolated ASL signs - **Sorry, What, Really,
Okay, Fine, Wow, No, Stop, Come, Go** - from clips drawn from two open
datasets: WLASL and ASL Citizen (the video corpus annotated with ASL-LEX
glosses; "ASL-Lex" in the project brief). MediaPipe extracts hand, face and
pose landmarks from every clip; models are trained on hands alone
(gesture-only baseline) or on hands + face. Reports:
`docs/custom10_part1_report.md` (implementation, label mapping, detection and
test results) and `docs/custom10_part2_findings_and_roadmap.md` (findings,
flowcharts, facial-expression roadmap).

```bash
pip install -r requirements.txt

# 1. Sample table, split and label maps (needs the two source annotation files once)
python scripts/build_custom10_dataset.py --wlasl-index <WLASL_v0.3.json> --asl-citizen-root <ASL_Citizen>
python scripts/build_custom10_dataset.py --check          # re-verify later, no external files

# 2. MediaPipe hand / face / pose landmarks + detection report (resume-safe)
python scripts/run_custom10_extraction.py

# 3. Fuse into padded training tensors
python -m src.preprocessing.build_custom10_multimodal_features

# 4. Train (gesture-only baseline, then hand + face)
python scripts/train_custom10.py --mode hand --run-name hand_only_transformer --class-weighted --augment
python scripts/train_custom10.py --mode face_hand --run-name face_hand_joint_transformer --class-weighted --augment

# 5. End-to-end check of the production predictor on the raw test videos
python scripts/evaluate_custom10.py

# 6. Demos (load outputs/models/custom10/hand_only_transformer by default)
python app.py                        # Flask web demo at http://127.0.0.1:5000
python scripts/run_webcam_demo.py    # webcam record-and-predict demo

# Tests
python -m pytest tests/test_custom10_vocabulary.py tests/test_custom10_pipeline.py tests/test_frame_preprocessing.py
```

The videos and everything derived from them stay local (`dataset/videos`,
`dataset/processed` are git-ignored): ASL Citizen's licence allows
non-commercial research use only and forbids redistributing the data.

A self-recorded set of the ten signs is planned but not collected. It is
switched off (`config.SELF_RECORDED_ENABLED = False`) and nothing above needs
it.

### Archived WLASL300 model

The Milestone 6/7 hand-only Transformer (296 WLASL300 classes) is still in
`outputs/models/wlasl300_hybrid/`, but the WLASL300 videos and metadata were
replaced by the ten-sign dataset, so it only loads after that metadata is
restored (`SLR_INFERENCE_PROFILE=wlasl300`). The sections below describe that
earlier work.

---

## Research history (Milestones 1-4)

This project originally focused on recognising facial non-manual features
used in sign-language communication, before the controlled ablation above
found that signal to be unhelpful for isolated-gloss recognition. The
sections below are kept as a historical/technical record of that
investigation.

## Milestone 1: Environment Setup

- [x] Project folder created
- [x] Git repository initialised
- [x] Python 3.11 installed
- [x] Virtual environment created
- [x] VS Code interpreter configured
- [x] Dependencies installed
- [x] MediaPipe Face Landmarker model downloaded
- [x] Webcam access verified
- [x] Facial landmarks detected
- [x] Facial blendshapes extracted
- [x] Dependencies frozen

## Milestone 2: Facial Feature Extraction

Converts each How2Sign clip into a sequence of numerical facial-expression
features, in five stages. Each stage reads the previous stage's output from
disk, so they can be re-run independently.

### Pipeline

1. **Landmark detection** (`src/face_features.py`) - `FaceLandmarkerModel`
   wraps MediaPipe's FaceLandmarker task (`models/face_landmarker.task`) and
   returns 478 3D landmarks (468 face mesh points + 10 iris points) per
   detected face.
2. **Raw landmark extraction** (`src/preprocessing/extract_facial_landmarks.py`)
   - runs the model over every frame of a clip and saves one `(frames, 478, 3)`
   array per clip. Frames with no detected face are filled with `zeros(478, 3)`
   rather than dropped, so every clip keeps exactly one row per video frame.
3. **Feature engineering** (`src/preprocessing/extract_facial_features.py`,
   using `FeatureExtractor` in `src/face_features.py`) - converts raw
   landmarks into 19 interpretable features per frame (eyebrows, eyes,
   mouth, head pose - see column list below), normalised by interocular
   distance so they're invariant to camera distance, face size, and video
   resolution. Missing-detection frames become an all-zero feature row
   rather than dividing by a zero-length scale reference.
4. **Visualization** (`src/preprocessing/visualize_landmarks.py`) - draws
   detected landmarks (colour-coded by region) on a few sample frames per
   clip, for visually checking detection accuracy and region alignment.
5. **Dataset manifest & validation** (`src/preprocessing/check_facial_feature_dataset.py`)
   - the manifest records one row per clip (frame/feature counts, detection
   rate, status); the validation script re-checks every manifest row for
   missing/corrupted files, dimension mismatches, NaN/Inf values, and empty
   arrays, and reports the detection-rate distribution across the dataset.

### Output folders

| Path | Contents |
|---|---|
| `data/features/facial_landmarks/<clip_id>.npy` | Raw landmarks, shape `(frames, 478, 3)` |
| `data/features/facial/<clip_id>.npy` | Engineered features, shape `(frames, 19)` |
| `data/metadata/facial_landmark_manifest.csv` | Per-clip raw-extraction stats |
| `data/metadata/facial_feature_manifest.csv` | Per-clip feature stats (video/landmark/feature paths, frame & feature counts, detection rate, status) |
| `reports/preprocessing/facial_feature_quality_report.csv` | Per-clip validation results + detection-rate distribution |
| `outputs/landmark_visualization/<clip_id>/frame_<NNN>.png` | Landmark-annotated sample frames |

### Engineered features (`FEATURE_COLUMNS` in `src/face_features.py`)

| Group | Features |
|---|---|
| Eyebrows | `eyebrow_left_raise`, `eyebrow_right_raise`, `eyebrow_distance`, `eyebrow_left_velocity`, `eyebrow_right_velocity` |
| Eyes | `eye_left_ratio`, `eye_right_ratio`, `eye_avg_ratio`, `eye_avg_velocity`, `blink_left`, `blink_right` |
| Mouth | `mouth_opening`, `mouth_width`, `mouth_velocity`, `mouth_width_velocity` |
| Head | `head_pitch`, `head_yaw`, `head_roll`, `head_velocity` |

### How to run

All scripts refuse to silently process the full 872-clip dataset - pass
`--video`/`--landmarks` for one clip, or `--limit N` for a small batch.
Full-dataset batch processing is Milestone 2's Phase 6 (not yet implemented).

```bash
# One clip end-to-end
python -m src.preprocessing.extract_facial_landmarks --video data/processed/clips/<clip>.mp4
python -m src.preprocessing.extract_facial_features --landmarks data/features/facial_landmarks/<clip>.npy
python -m src.preprocessing.visualize_landmarks --video data/processed/clips/<clip>.mp4

# Small batch (first N clips, alphabetically)
python -m src.preprocessing.extract_facial_landmarks --limit 5
python -m src.preprocessing.extract_facial_features --limit 5

# Validate whatever is in the feature manifest
python -m src.preprocessing.check_facial_feature_dataset

# Run all pipeline tests
pytest tests/
```

### Dependencies

Same as Milestone 1 (`requirements.txt`): `opencv-python`, `mediapipe`,
`numpy`, `pandas`, `tqdm` (progress bars), `pytest` (tests). No new
dependencies were added for Milestone 2.

## Milestone 4: Multimodal (Face + Hand + Pose) Dataset Preparation

Adds a hand + pose feature pipeline alongside the unchanged facial pipeline,
then fuses both into one `(frames, 184)` sequence per clip:
`src/hand_pose_features.py`, `src/preprocessing/extract_hand_pose_landmarks.py`,
`extract_hand_pose_features.py`, `build_multimodal_dataset.py`,
`validate_multimodal_dataset.py`. See
`docs/milestone4_feasibility_assessment.md` for the full gloss-annotation
search findings, feature design rationale, and next-milestone recommendation
- **no sign-gloss labels exist in this repository**, so this stage prepares
the multimodal *input* representation only, not a gloss-recognition dataset.

Shortly after, the project migrated from How2Sign to WLASL
(see `docs/wlasl300_migration_report.md`), which does provide gloss labels,
unblocking real gloss-recognition modelling in Milestones 5-7 below.

## Milestones 5-6: Transformer Architecture Research & Ablation

Full experiment design, architecture selection, and an 8-point required
ablation (hand-only / hand+pose / face-only / face+hand / face+hand+pose
Transformers, concat baseline, gated baseline, joint-fusion model), plus a
controlled single-vs-multimodal comparison that isolates the effect of
adding facial landmarks from the effect of the architecture upgrade itself.

- `docs/research_existing_slr_facial_models.md` - literature review
- `docs/architecture_selection.md` - why Transformer branches + learned
  fusion were chosen over RGB-video/pretrained-checkpoint alternatives
- `docs/final_experiment_report.md` - **authoritative final report**:
  full experiment table, ablation, and the facial-contribution finding
  (facial landmarks measurably *hurt* accuracy once architecture/training
  recipe are controlled for - see that report's Section 9 for why)
- `docs/archive/facial_multimodal_slr_final_report.md` - an earlier, superseded
  pass kept for its literature review

## Milestone 7: System Integration and Demonstration

Packages the Milestone 6 result (Hand-only Transformer, 27.3% test
accuracy / 55.0% top-5 on WLASL300) into a runnable system:

- `src/inference.py` - production inference pipeline (video -> MediaPipe
  hand landmarks -> feature engineering -> Transformer -> top-5 predictions)
- `app.py` - Flask web demo (upload a clip, see top-5 + confidence +
  processing FPS + session history)
- `scripts/run_webcam_demo.py` - live webcam record-and-predict demo
- `scripts/validate_inference_pipeline.py` - automated end-to-end
  validation of the deployed pipeline against the offline-trained model's
  reported accuracy, doubling as an unseen-signer evaluation (WLASL300's
  split is signer-disjoint)
- `docs/system_integration_report.md` - architecture, workflow, deployment
  requirements, and limitations of the deployed system

## Obtaining the datasets

Raw video files are not included in this repository (dataset licensing +
repository size). To reproduce from scratch:

1. Download the WLASL dataset following the official instructions at
   [dxli94/WLASL](https://github.com/dxli94/WLASL).
2. Run `scripts/build_wlasl300_metadata.py`, `scripts/copy_wlasl300_assets.py`,
   and `scripts/build_wlasl300_quality_report.py` (set the `WLASL_SOURCE_ROOT`
   environment variable to your local WLASL clone) to reproduce this
   project's WLASL300 subset.
3. Run `scripts/run_wlasl300_extraction.py` to reproduce the extracted
   landmark/feature tensors.
4. All trained checkpoints and metrics are already included under
   `outputs/models/`, so training does not need to be re-run to reproduce
   the reported results - only to verify them from scratch.

The self-recorded demonstration dataset (`data/raw/demo_dataset/`) is
personal recordings and is not distributed; `data/metadata/demo_dataset_*.csv`
documents its structure and `results/demo_dataset_predictions.csv` contains
its full evaluation results, so the demo dataset's *findings* are
reproducible even though the *recordings* are not.
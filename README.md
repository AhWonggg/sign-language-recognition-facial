# Multimodal Sign Language Interpretation Using Hand Gestures and Facial Expressions

Capstone project: isolated ASL sign recognition for ten signs (**Sorry, What,
Really, Okay, Fine, Wow, No, Stop, Come, Go**) from short videos, with a
controlled investigation of whether facial and pose information adds anything
beyond the hands. The project compares a landmark-based Transformer with an
ImageNet-pretrained CNN, and includes a local record/upload → process → predict
web prototype.

Stack: Python 3.11.9, MediaPipe Tasks, PyTorch (CPU), torchvision, OpenCV,
NumPy, pandas, scikit-learn, SciPy, Flask.

**Main report (Capstone 2): [`docs/capstone2_evaluation_report.md`](docs/capstone2_evaluation_report.md)**

## Status (22 October 2026)

| Component | Status | Where |
|---|---|---|
| Dataset: WLASL + ASL Citizen, 357 of 363 clips, signer-independent split, leakage/duplicate audit, detection coverage | ✅ done | `scripts/build_custom10_dataset.py`, `scripts/audit_custom10_dataset.py` |
| Baseline reproduction (hand-only Transformer) | ✅ reproduced exactly | report §5 |
| Modality comparison: hand / hand+pose / face / face+hand / face+hand+pose × 5 seeds, paired statistics | ✅ done | `scripts/run_custom10_seeds.py`, `scripts/analyze_custom10_seeds.py` |
| Face-only failure analysis | ✅ done | `scripts/diagnose_face_only.py` |
| CNN (frozen MobileNetV3-Small) vs Transformer: accuracy, size, training time, latency, memory | ✅ done | `scripts/train_custom10_cnn.py`, `scripts/benchmark_latency.py` |
| Fine-tuned CNN (matched tuning grid, GPU-trained, CPU-scored) and CPU-vs-GPU training comparison | ✅ done (1–2 Nov) | `docs/cnn_finetune_protocol.md`, `scripts/train_custom10_cnn_finetune.py`, `scripts/analyze_custom10_devices.py` |
| Web prototype (multimodal): hand-only sign + separate facial expression, shown as a plain pair; browser recording + upload, JSON API, error handling, temp-file privacy, timing display, "no sign result" below a top-1 score of 0.55 | ✅ implemented and covered by automated tests; website-vs-offline consistency check (126 clips) in `outputs/custom10/web_parity/`; 🟡 real-camera self-test in progress | `app.py`, `templates/index.html`, `src/interpretation.py`, `scripts/check_web_parity.py` |
| Facial affect and question-marker classifiers | ⏳ question marker **not implemented** (no labelled data). Affect: **experimental FER-2013 pilot** (5 classes, ResNet-18, test macro-F1 0.754 ± 0.006 on FER-2013 itself), not validated on signing; **on by default in the website** as the facial-expression half of the multimodal output (`SLR_FACIAL_AFFECT=0` turns it off), off by default for offline scripts | `docs/fer2013_results.md`, `docs/facial_tasks_feasibility.md`, `src/facial_analysis.py`, `src/facial_affect.py` |
| Website self-test (developer's own recordings, functional check only, not a dataset) | 🟡 in progress (recorded 4 Nov; results not yet added) | — |
| Repository audit: tensor integrity, train/inference parity, metric reproducibility, missing-hand robustness, CNN sensitivity, request serialization | ✅ done (23 Oct) | `docs/repository_audit.md` |

### Results so far (test split: 126 clips, 13 unseen signers; mean ± SD over 5 seeds)

| Model | Top-1 | Macro-F1 | End-to-end latency per clip (CPU) |
|---|---|---|---|
| Hand-only Transformer (**baseline**, and the sign model of the multimodal website) | 0.878 ± 0.011 | 0.876 ± 0.011 | 1.40 s |
| Hand + pose Transformer | 0.868 ± 0.016 | 0.864 ± 0.017 | — |
| Face-only Transformer | 0.103 ± 0.017 (chance) | 0.019 ± 0.003 | — |
| Hand + face joint Transformer (experimental comparison) | 0.905 ± 0.024 | 0.901 ± 0.027 | 2.08 s |
| Hand + face + pose joint Transformer | 0.856 ± 0.018 | 0.850 ± 0.018 | 2.93 s |
| Fine-tuned MobileNetV3-Small + Transformer head (pixels) | 0.405 ± 0.050 | 0.391 ± 0.054 | 0.26 s |
| Frozen MobileNetV3-Small + Transformer head (pixels) | 0.208 ± 0.064 | 0.176 ± 0.091 | 0.26 s |

Hand + face vs hand-only: +2.7 points, signer-cluster bootstrap 95% CI [−0.0,
+5.7], Holm p = 0.18. **Not a significant improvement**, so the prototype keeps
the hand-only model for the sign and uses the face for the separate facial-expression
output; face + hand stays an experimental comparison. Trained on a GPU, face + hand
scored 0.863, below hand-only.
The fine-tuned CNN is 5.4× faster but 47 points less accurate (frozen: 67). Latencies
were measured on 1 Nov on an idle laptop. Full tables, per-class results, confusion
analysis and the CPU/GPU training comparison are in the report.

## System flowchart (as implemented)

```mermaid
flowchart TD
    A[Browser: record with webcam<br/>or upload a video] --> B[Flask app.py<br/>validate type/size/emptiness<br/>save to OS temp dir]
    B --> C[OpenCV decode<br/>reject undecodable or > 450 frames]
    C --> D[MediaPipe HandLandmarker<br/>+ FaceLandmarker, reported only<br/>+ PoseLandmarker if the model uses pose]
    D --> E[Feature preparation<br/>hand features 132-d per frame<br/>zero-fill missing frames<br/>pad/truncate to 134 + mask]
    E --> F[Transformer encoder<br/>attention pooling → 10 logits]
    F --> G[Top-5 ranked signs + score<br/>top-1 below 0.55 → 'no sign result']
    D --> H[Detection rates + low-detection warnings]
    C --> I[Facial-expression model, separate stage:<br/>16 sampled frames → face crop 48×48<br/>FER-2013 ResNet-18 → happy / angry / sad / surprise / neutral<br/>on by default in the website; SLR_FACIAL_AFFECT=0 turns it off]
    G & I --> P["Plain pairing (src/interpretation.py)<br/>e.g. REALLY · Facial expression: Surprise<br/>no contextual meaning added"]
    P & H --> J[Result page / JSON with per-stage timings<br/>question marker: 'not available']
    J --> K[Temp dir deleted]
```

## Repository structure

| Path | Responsibility |
|---|---|
| `app.py`, `templates/index.html` | Flask prototype: recording, upload, validation, `/predict`, `/api/predict`, `/api/health` |
| `src/vocabulary.py` | The ten target signs, class order, and the mapping from WLASL/ASL Citizen annotations (variant rules) |
| `src/custom10.py`, `src/config.py` | Sample table access, paths, feature-layout slices |
| `src/face_features.py`, `src/hand_pose_features.py` | MediaPipe wrappers and hand/pose feature engineering |
| `src/preprocessing/build_custom10_multimodal_features.py` | Fuses face/hand/pose into padded (134, 1598) tensors + masks |
| `src/dataset.py`, `src/train.py` | PyTorch dataset; training/evaluation harness, per-clip prediction export |
| `src/models/model_factory.py`, `src/models/fusion_variants.py` | Landmark Transformer variants per modality mode |
| `src/models/cnn_baseline.py` | Frozen MobileNetV3-Small frame encoder + Transformer head |
| `src/inference.py` | Production predictor: video → landmarks → model → ranked signs, timings, detection rates |
| `src/facial_analysis.py` | Status of the separate facial tasks (affect: experimental, not validated on signing; question marker: not available) |
| `src/facial_affect.py`, `src/interpretation.py` | Facial-expression stage (FER-2013 model on face crops); plain sign + expression pairing shown by the website |
| `src/stats.py` | McNemar, signer-cluster bootstrap, Holm, Wilcoxon, Wilson CI |
| `scripts/` | Dataset build/audit, extraction, training, seed sweep, CNN, diagnosis, benchmarking, analysis |
| `outputs/models/custom10/` | Trained runs (metrics, configs, per-clip predictions; seed/CNN checkpoints are git-ignored) |
| `outputs/custom10/` | Dataset audit, detection report, analysis tables, latency benchmark, face diagnosis |
| `docs/` | Reports. Capstone 2: `capstone2_evaluation_report.md`, `facial_tasks_feasibility.md`, `fer2013_results.md`, `cnn_finetune_protocol.md`; Capstone 1: `custom10_part1_report.md`, `custom10_part2_findings_and_roadmap.md` |
| `tests/` | Automated tests (see below) |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (source .venv/bin/activate elsewhere)
pip install -r requirements.txt   # exact versions used: requirements-lock.txt
```

MediaPipe models (`models/hand_landmarker.task`, `face_landmarker.task`,
`pose_landmarker.task`) are in the repo. torchvision downloads the
MobileNetV3-Small ImageNet weights into the torch hub cache on first use.

### Datasets and licensing

The videos are **not** in the repository. You need:
- **WLASL** (`WLASL_v0.3.json` index + videos). Research use.
- **ASL Citizen** (Microsoft Research licence): non-commercial research only.
  Do not redistribute the data or modifications, and do not include a
  substantial portion in publications.

Clips go to `dataset/videos/<video_id>.mp4`. `dataset/`, extracted landmarks,
CNN embeddings and uploads are git-ignored. No self-recorded data is used
for training or quantitative evaluation (`config.SELF_RECORDED_ENABLED = False`).
The developer's own recordings are used only to self-test the website (camera
input, detection, displayed results); they are not a research dataset and are
not distributed.

## Commands

```bash
# Phase 1 - dataset and baseline
python scripts/build_custom10_dataset.py --wlasl-index <WLASL_v0.3.json> --asl-citizen-root <ASL_Citizen>
python scripts/build_custom10_dataset.py --check
python scripts/run_custom10_extraction.py                 # MediaPipe, resume-safe (~45-60 min)
python -m src.preprocessing.build_custom10_multimodal_features
python scripts/audit_custom10_dataset.py                   # leakage, duplicates, coverage
python scripts/train_custom10.py --mode hand --run-name hand_only_transformer --class-weighted --augment

# Phase 2 - controlled comparisons
python scripts/run_custom10_seeds.py                       # 5 modes x 5 seeds (~1 h CPU)
python scripts/train_custom10_cnn.py --extract             # cache CNN frame embeddings
python scripts/train_custom10_cnn.py                       # 5 CNN seeds
python scripts/train_custom10_cnn.py --patience 30 --output-root outputs/models/custom10/sensitivity/cnn_mobilenet_v3_small_patience30   # post-hoc sensitivity check
python scripts/diagnose_face_only.py --retrain-standardized 42 43 44
python scripts/analyze_missing_data.py                     # missing-hand stress test + subgroup accuracy
python scripts/benchmark_latency.py                        # idle machine
python scripts/analyze_custom10_seeds.py                   # tables, paired tests, experiment_summary.json -> outputs/custom10/analysis/

# End-to-end check of the production predictor on raw test videos
python scripts/evaluate_custom10.py

# Prototype (multimodal website: sign + facial expression)
python app.py                                              # http://127.0.0.1:5000 ; set SLR_FACIAL_AFFECT=0 for sign only
python scripts/check_web_parity.py                         # with the website running: 126 test clips, website vs offline
python scripts/run_webcam_demo.py                          # OpenCV window demo

# Tests
python -m pytest tests/test_custom10_vocabulary.py tests/test_custom10_pipeline.py tests/test_frame_preprocessing.py tests/test_stats.py tests/test_cnn_baseline.py tests/test_app.py tests/test_data_integrity.py tests/test_reported_metrics.py
```

`tests/test_data_integrity.py` (every training tensor, split integrity,
train/inference feature parity) and `tests/test_reported_metrics.py` (every
reported metric re-derived from saved predictions) run against the local
dataset and run outputs, and skip on a checkout without them.
`tests/smoke_test.py` is a manual webcam check (no test functions). Tests
write only to pytest's temp dirs. Don't run a bare `pytest tests/` from older
checkouts; archived suites may touch data.

## Known limitations and future work

- Test set: 126 clips from 13 signers, almost all from ASL Citizen. Differences of 2–3 points cannot be resolved.
- Variant mapping and exclusions were judged by a non-signer and need confirming by an ASL-fluent person.
- Hands appear in only 43.8% of frames (rest periods). Face features mostly encode signer identity.
- Facial affect and question marking: no labelled signer data. The FER-2013 affect pilot (`docs/fer2013_results.md`) is evaluated on FER-2013 only (non-signers); on signer clips its output has no ground truth. See `docs/facial_tasks_feasibility.md` for the question task (ASLLRP annotations).
- The prototype is record-then-predict (~1.3 s per clip), not continuous real-time. Real-camera self-testing of the website is in progress.
- The website is multimodal: the hand-only model gives the sign, a separate FER-2013 model gives the facial expression, and the two are shown as a plain pair ("REALLY · Facial expression: Surprise"). The expression model has not been validated on signing faces. Combinations are never turned into contextual words ("doubtful"), because no sign × emotion table has been validated.
- MediaPipe per-frame inference dominates latency. Landmarker start-up is only ~20–90 ms per request, and trackers are deliberately not reused across clips (VIDEO-mode state would leak between uploads). Not running FaceLandmarker for a hand-only model (`SLR_REPORT_FACE=0`) saves ~0.55 s per clip.
- Removing 75% of hand detections drops hand-only accuracy to 56.7%. Hand + face and hand + pose degrade less (see report §5.4).
- A fine-tuned or hand-cropped CNN (needs GPU) was not tested.

### Archived WLASL300 model

The Milestone 6/7 hand-only Transformer (296 WLASL300 classes) is still in
`outputs/models/wlasl300_hybrid/`, but the WLASL300 videos and metadata were
replaced by the ten-sign dataset, so it only loads after that metadata is
restored (`SLR_INFERENCE_PROFILE=wlasl300`). Its results (27.3% top-1 on 296
classes, `docs/final_experiment_report.md`) are a different task from the
ten-sign results above and should not be compared directly. The sections
below describe that earlier work.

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
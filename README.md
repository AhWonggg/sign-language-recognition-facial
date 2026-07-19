# Sign Language Facial Expression Recognition

This project focuses on recognising facial non-manual features used in
sign-language communication.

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
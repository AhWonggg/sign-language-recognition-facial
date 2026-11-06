"""Project-wide paths and MediaPipe landmark index groups.

Migrated from the How2Sign Milestone 3/4 project
(D:\\School\\SLR Interpret\\sign-language-recognition-facial). Landmark
selection, feature-engineering constants, velocity/normalization formulas,
and binary-flag handling are unchanged from the original - only paths (and
FACE_CROP_ENABLED's default, see below) were retargeted for WLASL's layout.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- Models -------------------------------------------------------------
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "face_landmarker.task"
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
POSE_MODEL_PATH = MODELS_DIR / "pose_landmarker.task"
# MediaPipe acceleration: "cpu" (default, what the app and every reported
# number uses) or "gpu" (MediaPipe's GPU delegate - Linux/macOS only, needs
# OpenGL ES/EGL). Only scripts/benchmark_latency.py's GPU runs set
# SLR_MEDIAPIPE_DELEGATE=gpu; the GPU delegate can differ numerically.
import os as _os_mp

MEDIAPIPE_DELEGATE = _os_mp.environ.get("SLR_MEDIAPIPE_DELEGATE", "cpu").strip().lower()


def mediapipe_base_options(model_path):
    """BaseOptions for every landmarker, honouring MEDIAPIPE_DELEGATE."""
    import mediapipe as mp

    delegate = mp.tasks.BaseOptions.Delegate.GPU if MEDIAPIPE_DELEGATE == "gpu" else None
    return mp.tasks.BaseOptions(model_asset_path=str(model_path), delegate=delegate)

# --- Dataset (WLASL) ------------------------------------------------------
# OLD (How2Sign): DATA_CLIPS_DIR = data/processed/clips
DATASET_DIR = PROJECT_ROOT / "dataset"
DATA_VIDEOS_DIR = DATASET_DIR / "videos"
DATA_METADATA_DIR = DATASET_DIR / "metadata"
WLASL_METADATA_CSV = DATA_METADATA_DIR / "wlasl_metadata.csv"
WLASL_JSON_PATH = PROJECT_ROOT / "start_kit" / "WLASL_v0.3.json"

DATA_PROCESSED_DIR = DATASET_DIR / "processed"

# Raw MediaPipe landmarks (intermediate stage, not the final feature
# vectors) - kept out of dataset/processed/{face,hand,pose} so those
# directories hold only the final engineered (frames, N) feature arrays.
DATA_LANDMARKS_DIR = DATA_PROCESSED_DIR / "landmarks"
FACIAL_LANDMARKS_DIR = DATA_LANDMARKS_DIR / "face"
HAND_LANDMARKS_DIR = DATA_LANDMARKS_DIR / "hand"
POSE_LANDMARKS_DIR = DATA_LANDMARKS_DIR / "pose"

# Final engineered feature vectors - required output layout.
FACIAL_FEATURES_DIR = DATA_PROCESSED_DIR / "face"
HAND_FEATURES_DIR = DATA_PROCESSED_DIR / "hand"
POSE_FEATURES_DIR = DATA_PROCESSED_DIR / "pose"
LABELS_DIR = DATA_PROCESSED_DIR / "labels"

# --- Manifests / reports --------------------------------------------------
FACIAL_LANDMARK_MANIFEST_PATH = DATA_METADATA_DIR / "facial_landmark_manifest.csv"
FACIAL_FEATURE_MANIFEST_PATH = DATA_METADATA_DIR / "facial_feature_manifest.csv"
HAND_LANDMARK_MANIFEST_PATH = DATA_METADATA_DIR / "hand_landmark_manifest.csv"
POSE_LANDMARK_MANIFEST_PATH = DATA_METADATA_DIR / "pose_landmark_manifest.csv"
HAND_FEATURE_MANIFEST_PATH = DATA_METADATA_DIR / "hand_feature_manifest.csv"
POSE_FEATURE_MANIFEST_PATH = DATA_METADATA_DIR / "pose_feature_manifest.csv"

REPORTS_DIR = PROJECT_ROOT / "reports"
PREPROCESSING_REPORTS_DIR = REPORTS_DIR / "preprocessing"
FACIAL_LANDMARK_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "facial_landmark_errors.csv"
FACIAL_FEATURE_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "facial_feature_errors.csv"
HAND_LANDMARK_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "hand_landmark_errors.csv"
POSE_LANDMARK_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "pose_landmark_errors.csv"
HAND_FEATURE_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "hand_feature_errors.csv"
POSE_FEATURE_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "pose_feature_errors.csv"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEBUG_DIR = OUTPUTS_DIR / "debug"

FPS_DEFAULT = 30

# --- Crop-before-detect (MediaPipe Face Landmarker) --------------------------
# How2Sign clips are 1280x720 with the signer framed from the waist up, so
# cropping to the upper-center region improved MediaPipe's face detection
# rate there. WLASL clips (checked: dataset/videos/69241.mp4, also
# 1280x720, same waist-up framing) were empirically re-tested rather than
# assuming the old setting carries over: FaceLandmarker detected the face in
# 75/75 frames on the *raw* frame, identical to 75/75 with the crop applied
# (see outputs/debug/69241_frame_original.jpg vs _frame_crop.jpg). Cropping
# gave no measurable benefit on this sample, so it defaults OFF for WLASL -
# the crop utility (src/frame_preprocessing.py) is kept unchanged and can be
# re-enabled per-run if a future video needs it.
FACE_CROP_ENABLED = False
FACE_CROP_TOP_RATIO = 0.55  # keep the top 55% of the frame's height
FACE_CROP_WIDTH_RATIO = 0.50  # keep the center 50% of the frame's width
FACE_CROP_SIZE = 640  # resize the crop to FACE_CROP_SIZE x FACE_CROP_SIZE

# Unlike face detection, hand/pose detection is run on the *full* frame, not
# the upper-center face crop - unchanged from the original project.
HAND_POSE_CROP_ENABLED = False

# --- Canonical 468-point face mesh index groups -----------------------------
# "left"/"right" follow MediaPipe's convention: the SUBJECT's own left/right,
# which is mirrored relative to a front-facing camera image. Indices were
# verified against the canonical face model; always re-verify visually with
# draw_landmarks() before trusting them for a new use case.

# 6-point eye contours for Eye Aspect Ratio (Soukupova & Cech, 2016),
# ordered [corner_a, upper_1, upper_2, corner_b, lower_2, lower_1].
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]

RIGHT_EYEBROW = [70, 63, 105, 66, 107]
LEFT_EYEBROW = [336, 296, 334, 293, 300]

# Innermost eyebrow point (closest to the glabella), used for frown/distance.
RIGHT_EYEBROW_INNER = 107
LEFT_EYEBROW_INNER = 336

# Mouth points for opening (vertical) and width (horizontal).
MOUTH_TOP_INNER = 13
MOUTH_BOTTOM_INNER = 14
MOUTH_RIGHT_CORNER = 61
MOUTH_LEFT_CORNER = 291

# Nose points, useful as a stable head-pose sanity reference.
NOSE_TIP = 1
NOSE_BRIDGE = 6
CHIN = 152

# Outer eye corners, used as an interocular-distance scale reference so
# distance-based features are invariant to the subject's distance from
# the camera.
RIGHT_EYE_OUTER_CORNER = 33
LEFT_EYE_OUTER_CORNER = 263

# --- Hand / pose landmark index groups (Milestone 4) ------------------------
# MediaPipe HandLandmarker: 21 points per hand, (x, y, z) each.
NUM_HAND_LANDMARKS = 21
HAND_WRIST = 0
HAND_MIDDLE_FINGER_MCP = 9  # base of the middle finger; used as a hand-size scale reference
HAND_FINGERTIPS = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky tips

# MediaPipe PoseLandmarker: 33 body points, (x, y, z, visibility) each. Only
# the upper-body subset relevant to signing is used for engineered features;
# the full 33-point array is still saved at the raw-landmark stage.
NUM_POSE_LANDMARKS = 33
POSE_NOSE = 0
POSE_LEFT_SHOULDER = 11
POSE_RIGHT_SHOULDER = 12
POSE_LEFT_ELBOW = 13
POSE_RIGHT_ELBOW = 14
POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16
POSE_LEFT_HIP = 23
POSE_RIGHT_HIP = 24
POSE_UPPER_BODY_POINTS: dict[str, int] = {
    "nose": POSE_NOSE,
    "left_shoulder": POSE_LEFT_SHOULDER,
    "right_shoulder": POSE_RIGHT_SHOULDER,
    "left_elbow": POSE_LEFT_ELBOW,
    "right_elbow": POSE_RIGHT_ELBOW,
    "left_wrist": POSE_LEFT_WRIST,
    "right_wrist": POSE_RIGHT_WRIST,
    "left_hip": POSE_LEFT_HIP,
    "right_hip": POSE_RIGHT_HIP,
}

# --- Milestone 5: training-ready multimodal (face+hand+pose) dataset --------
MULTIMODAL_DIR = DATA_PROCESSED_DIR / "multimodal"
MULTIMODAL_FEATURES_DIR = MULTIMODAL_DIR / "features"
MULTIMODAL_LABELS_DIR = MULTIMODAL_DIR / "labels"
MULTIMODAL_MASKS_DIR = MULTIMODAL_DIR / "masks"
MULTIMODAL_SPLIT_PATH = DATA_METADATA_DIR / "multimodal_split.csv"

# 20 (face, CLEAN_FEATURE_COLUMNS) + 132 (hand, HAND_FEATURE_COLUMNS) + 32
# (pose, POSE_FEATURE_COLUMNS), concatenated in that order.
MULTIMODAL_FEATURE_DIM = 184

# Padding length is derived from this percentile of TRAIN split sequence
# lengths only - val/test are padded/truncated to that same number, never
# influence it. Mirrors the archived Milestone 3 pipeline's
# SEQUENCE_NORMALIZATION_METHOD/SEQUENCE_LENGTH_PERCENTILE precedent.
MULTIMODAL_SEQUENCE_LENGTH_PERCENTILE = 95

MULTIMODAL_SEQUENCE_STATS_PATH = DATA_METADATA_DIR / "multimodal_sequence_length_stats.json"
MULTIMODAL_LABEL_TO_ID_PATH = DATA_METADATA_DIR / "multimodal_label_to_id.json"
MULTIMODAL_ID_TO_LABEL_PATH = DATA_METADATA_DIR / "multimodal_id_to_label.json"
MULTIMODAL_FUSION_MANIFEST_PATH = DATA_METADATA_DIR / "multimodal_fusion_manifest.csv"
MULTIMODAL_SEQUENCE_LENGTH_REPORT_PATH = PREPROCESSING_REPORTS_DIR / "multimodal_sequence_length_report.txt"
MULTIMODAL_VALIDATION_REPORT_PATH = PREPROCESSING_REPORTS_DIR / "multimodal_dataset_validation_report.csv"
MULTIMODAL_VALIDATION_SUMMARY_PATH = PREPROCESSING_REPORTS_DIR / "multimodal_dataset_validation_summary.txt"

# --- Milestone 6: column layout within the 184-dim fused feature vector -----
# Matches the concatenation order in src/preprocessing/build_multimodal_features.py:
# face[0:20] + hand[20:152] + pose[152:184]. Hand+pose is a contiguous slice
# because hand and pose were concatenated adjacently.
MULTIMODAL_FACE_SLICE = slice(0, 20)
MULTIMODAL_HAND_POSE_SLICE = slice(20, 184)

# --- Raw facial landmark ablation: dataset/processed/raw_face/<id>.npy -----
# Flattened (frames, 478, 3) MediaPipe face mesh -> (frames, 1434), padded/
# truncated to the same target_length as the engineered multimodal dataset
# (config.MULTIMODAL_SEQUENCE_STATS_PATH) since both are derived 1:1 from the
# same per-frame landmark stream - see src/preprocessing/build_raw_face_dataset.py.
RAW_FACE_FEATURES_DIR = DATA_PROCESSED_DIR / "raw_face"
RAW_FACE_FEATURE_DIM = 478 * 3

# --- Milestone 6: baseline / multimodal model training outputs --------------
MODELS_OUTPUT_DIR = OUTPUTS_DIR / "models"
BASELINE_OUTPUT_DIR = MODELS_OUTPUT_DIR / "baseline_hand_pose"
MULTIMODAL_MODEL_OUTPUT_DIR = MODELS_OUTPUT_DIR / "multimodal_face_hand_pose"
FACE_ONLY_OUTPUT_DIR = MODELS_OUTPUT_DIR / "face_only"
RAW_FACE_OUTPUT_DIR = MODELS_OUTPUT_DIR / "raw_face_multimodal"

# --- WLASL300: controlled-experiment re-run of Milestone 6 on the larger,
# 299-class corpus (archived WLASL300 migration report; docs/PROJECT_DOCUMENTATION.md §12.1). Per-modality engineered
# features (dataset/processed/wlasl300/{face,hand,pose}/<video_id>.npy) and the
# signer-safe split (wlasl300_split.csv) already exist from the migration; this
# block adds the fused/padded training-ready tensors this milestone builds on
# top of them, kept in a fully separate tree from WLASL100's so neither
# dataset's files are read, written, or overwritten by the other's pipeline.
WLASL300_PROCESSED_DIR = DATA_PROCESSED_DIR / "wlasl300"
WLASL300_FACE_FEATURES_DIR = WLASL300_PROCESSED_DIR / "face"
WLASL300_HAND_FEATURES_DIR = WLASL300_PROCESSED_DIR / "hand"
WLASL300_POSE_FEATURES_DIR = WLASL300_PROCESSED_DIR / "pose"
# Raw (frames, 478, 3) MediaPipe face mesh, pre-flattening.
WLASL300_FACIAL_LANDMARKS_DIR = WLASL300_PROCESSED_DIR / "landmarks" / "face"
# Already flattened to (target_length, 1434) and padded/truncated at
# migration time (src/preprocessing/build_raw_face_dataset.py run against the
# WLASL300 tree) - target_length fixed at 117, see
# WLASL300_SEQUENCE_STATS_PATH. Treated as read-only input here.
WLASL300_RAW_FACE_FEATURES_DIR = WLASL300_PROCESSED_DIR / "raw_face"

WLASL300_SPLIT_PATH = DATA_METADATA_DIR / "wlasl300_split.csv"
WLASL300_SEQUENCE_STATS_PATH = DATA_METADATA_DIR / "wlasl300_sequence_length_stats.json"
WLASL300_LABEL_TO_ID_PATH = DATA_METADATA_DIR / "wlasl300_label_to_id.json"
WLASL300_ID_TO_LABEL_PATH = DATA_METADATA_DIR / "wlasl300_id_to_label.json"

# Engineered face+hand+pose fusion, same 184-dim column order as WLASL100's
# MULTIMODAL_FACE_SLICE/MULTIMODAL_HAND_POSE_SLICE (face[0:20]+hand+pose[20:184]).
WLASL300_MULTIMODAL_DIR = WLASL300_PROCESSED_DIR / "multimodal"
WLASL300_MULTIMODAL_FEATURES_DIR = WLASL300_MULTIMODAL_DIR / "features"
WLASL300_MULTIMODAL_MASKS_DIR = WLASL300_MULTIMODAL_DIR / "masks"
WLASL300_MULTIMODAL_LABELS_DIR = WLASL300_MULTIMODAL_DIR / "labels"
WLASL300_MULTIMODAL_FUSION_MANIFEST_PATH = DATA_METADATA_DIR / "wlasl300_multimodal_fusion_manifest.csv"
WLASL300_FEATURE_DIM = 184
WLASL300_FACE_SLICE = slice(0, 20)
WLASL300_HAND_POSE_SLICE = slice(20, 184)
# Hand alone (Experiment 1, "hand only") - the hand sub-slice of WLASL300_HAND_POSE_SLICE.
WLASL300_HAND_ONLY_SLICE = slice(20, 152)

# Raw-facial ablation: raw face landmarks (1434) + hand (132) + pose (32),
# column order raw_face[0:1434] + hand[1434:1566] + pose[1566:1598]. Reuses
# WLASL300_MULTIMODAL_MASKS_DIR/LABELS_DIR - identical target_length, split,
# and per-video frame counts as the engineered fusion above, so a second mask/
# label set would be redundant (see src/preprocessing/build_wlasl300_raw_face_hand_pose.py).
WLASL300_RAW_FACE_HAND_POSE_DIR = WLASL300_PROCESSED_DIR / "raw_face_hand_pose"
WLASL300_RAW_FACE_HAND_POSE_DIM = 478 * 3 + 132 + 32  # 1598
WLASL300_RAW_FACE_SLICE = slice(0, 478 * 3)
WLASL300_RAW_HAND_POSE_SLICE = slice(478 * 3, 478 * 3 + 132 + 32)

WLASL300_BASELINE_OUTPUT_DIR = MODELS_OUTPUT_DIR / "wlasl300_baseline_hand_pose"
WLASL300_MULTIMODAL_MODEL_OUTPUT_DIR = MODELS_OUTPUT_DIR / "wlasl300_multimodal_face_hand_pose"
WLASL300_RAW_FACE_HAND_POSE_OUTPUT_DIR = MODELS_OUTPUT_DIR / "wlasl300_raw_face_hand_pose"
# Model 4: deep facial encoder (normalization + movement features + BiLSTM)
# gated-fused with hand+pose - see src/models/deep_facial_gated_model.py.
WLASL300_DEEP_FACIAL_GATED_OUTPUT_DIR = MODELS_OUTPUT_DIR / "wlasl300_deep_facial_gated"
# Experiment 1: hand-only (132-dim) BiLSTM ablation.
WLASL300_HAND_ONLY_OUTPUT_DIR = MODELS_OUTPUT_DIR / "wlasl300_hand_only"
# Experiment 6: Transformer-branch + cross-modal/joint-transformer fusion
# candidates and their regularization/augmentation iterations - see
# scripts/train_wlasl300_hybrid.py, each run gets its own --run-name subdir.
WLASL300_HYBRID_OUTPUT_DIR = MODELS_OUTPUT_DIR / "wlasl300_hybrid"

# --- Custom 10-word vocabulary (WLASL + ASL Citizen / ASL-LEX) ---------------
# Current dataset configuration. dataset/videos holds one flat folder of
# single-sign clips from two sources: WLASL (numeric video ids) and ASL Citizen
# (asl_citizen_<participant>_<file stem> ids). "ASL-Lex" in the project brief
# refers to ASL Citizen here: ASL-LEX itself is a lexical database with no
# training video, and ASL Citizen is the video corpus annotated with ASL-LEX
# glosses and codes - see src/vocabulary.py and docs/PROJECT_DOCUMENTATION.md §4.
# Everything below lives in its own tree so the archived WLASL100/WLASL300
# tracks above are never read or overwritten by this one.
import os as _os

CUSTOM10_MANIFEST_PATH = DATASET_DIR / "manifest.csv"
# Optional external annotation sources, only needed to (re)build the sample
# table in scripts/build_custom10_dataset.py. Nothing downstream reads them.
WLASL_INDEX_JSON_PATH = Path(_os.environ.get("WLASL_INDEX_JSON", str(WLASL_JSON_PATH)))
ASL_CITIZEN_ROOT = Path(_os.environ.get("ASL_CITIZEN_ROOT", str(PROJECT_ROOT / "external" / "ASL_Citizen")))

CUSTOM10_SAMPLES_PATH = DATA_METADATA_DIR / "custom10_samples.csv"
CUSTOM10_SPLIT_PATH = DATA_METADATA_DIR / "custom10_split.csv"
CUSTOM10_LABEL_TO_ID_PATH = DATA_METADATA_DIR / "custom10_label_to_id.json"
CUSTOM10_ID_TO_LABEL_PATH = DATA_METADATA_DIR / "custom10_id_to_label.json"
CUSTOM10_SEQUENCE_STATS_PATH = DATA_METADATA_DIR / "custom10_sequence_length_stats.json"
CUSTOM10_FUSION_MANIFEST_PATH = DATA_METADATA_DIR / "custom10_multimodal_fusion_manifest.csv"

CUSTOM10_PROCESSED_DIR = DATA_PROCESSED_DIR / "custom10"
CUSTOM10_FACIAL_LANDMARKS_DIR = CUSTOM10_PROCESSED_DIR / "landmarks" / "face"
CUSTOM10_HAND_LANDMARKS_DIR = CUSTOM10_PROCESSED_DIR / "landmarks" / "hand"
CUSTOM10_POSE_LANDMARKS_DIR = CUSTOM10_PROCESSED_DIR / "landmarks" / "pose"
CUSTOM10_FACE_FEATURES_DIR = CUSTOM10_PROCESSED_DIR / "face"
CUSTOM10_HAND_FEATURES_DIR = CUSTOM10_PROCESSED_DIR / "hand"
CUSTOM10_POSE_FEATURES_DIR = CUSTOM10_PROCESSED_DIR / "pose"
# Padded training tensors. Same raw_face[0:1434] + hand[1434:1566] +
# pose[1566:1598] column order as WLASL300_RAW_FACE_HAND_POSE_DIR, so the
# existing models in src/models/fusion_variants.py work unchanged.
CUSTOM10_RAW_FACE_HAND_POSE_DIR = CUSTOM10_PROCESSED_DIR / "raw_face_hand_pose"
CUSTOM10_MASKS_DIR = CUSTOM10_PROCESSED_DIR / "masks"
CUSTOM10_LABELS_DIR = CUSTOM10_PROCESSED_DIR / "labels"
CUSTOM10_RAW_FACE_SLICE = WLASL300_RAW_FACE_SLICE
CUSTOM10_HAND_SLICE = slice(478 * 3, 478 * 3 + 132)
CUSTOM10_HAND_POSE_SLICE = WLASL300_RAW_HAND_POSE_SLICE
CUSTOM10_FEATURE_DIM = WLASL300_RAW_FACE_HAND_POSE_DIM
CUSTOM10_SEQUENCE_LENGTH_PERCENTILE = 95

CUSTOM10_MODELS_OUTPUT_DIR = MODELS_OUTPUT_DIR / "custom10"
CUSTOM10_REPORTS_DIR = OUTPUTS_DIR / "custom10"
CUSTOM10_DETECTION_REPORT_PATH = CUSTOM10_REPORTS_DIR / "detection_report.csv"
CUSTOM10_DETECTION_SUMMARY_PATH = CUSTOM10_REPORTS_DIR / "detection_summary.json"
CUSTOM10_DATASET_REPORT_PATH = CUSTOM10_REPORTS_DIR / "dataset_report.json"
# Run directory (under CUSTOM10_MODELS_OUTPUT_DIR) that src/inference.py,
# app.py and scripts/run_webcam_demo.py load by default.
CUSTOM10_DEFAULT_RUN_NAME = "hand_only_transformer"
# A sample counts as having a modality "reliably" detected when at least this
# fraction of its frames have it; "detected at all" (>= 1 frame) is reported
# alongside it so neither definition hides the other.
CUSTOM10_RELIABLE_DETECTION_RATE = 0.5

# Which trained model the demo entry points load: "custom10" (current) or
# "wlasl300" (archived Milestone 6/7 model; needs the WLASL300 metadata that
# now lives only in the 2026-10-07 backup zip).
INFERENCE_PROFILE = _os.environ.get("SLR_INFERENCE_PROFILE", "custom10")

# --- Self-recorded dataset (NOT COLLECTED YET) -------------------------------
# Recordings of the ten target signs are planned but do not exist. Everything
# that would consume them is gated on this flag, which stays False until the
# clips and SELF_RECORDED_MANIFEST_PATH are actually present. Nothing in the
# current pipeline needs them. Expected manifest columns:
#   video_id, word, signer_id, video_path[, lighting, camera_angle, notes]
SELF_RECORDED_ENABLED = _os.environ.get("SLR_SELF_RECORDED", "0") == "1"
SELF_RECORDED_DIR = PROJECT_ROOT / "data" / "raw" / "self_recorded_custom10"
SELF_RECORDED_MANIFEST_PATH = PROJECT_ROOT / "data" / "metadata" / "self_recorded_custom10_manifest.csv"
# Run MediaPipe FaceLandmarker at inference even when the loaded model only
# uses hands, so the demo reports hand and face detection side by side. Costs
# extra time per frame; set SLR_REPORT_FACE=0 to skip it for a hand-only model.
INFERENCE_REPORT_FACE_DETECTION = _os.environ.get("SLR_REPORT_FACE", "1") == "1"

# --- FER-2013 facial-affect pilot (docs/fer2013_results.md) -----------------
# External dataset: <root>/{train,val,test}/<Class>/<n>.png, 48x48 greyscale.
# Set FER2013_ROOT to where it lives; images there are only ever read.
FER2013_ROOT = Path(_os.environ.get("FER2013_ROOT", str(PROJECT_ROOT / "external" / "FER-2013")))
FER2013_OUTPUT_DIR = OUTPUTS_DIR / "fer2013"
FER2013_MANIFEST_PATH = FER2013_OUTPUT_DIR / "manifest.csv"
# Derived image arrays and the upload bundle (git-ignored: copies of the images).
FER2013_DATA_DIR = FER2013_OUTPUT_DIR / "data"
FER2013_UPLOAD_DIR = FER2013_OUTPUT_DIR / "upload"
FER2013_RUNS_DIR = FER2013_OUTPUT_DIR / "runs"
# Facial-affect stage (src/facial_affect.py): loads the checkpoint named in
# selection.json (scripts/evaluate_fer2013.py select) and runs after the
# sign prediction, which it never changes. Not validated on signers.
# Library default (SignPredictor, offline scripts, tests): off, so offline
# evaluation stays sign-only and unchanged.
FACIAL_AFFECT_ENABLED = _os.environ.get("SLR_FACIAL_AFFECT", "0") == "1"
# The website (app.py) is the multimodal prototype - sign from the hand-only
# model + facial expression from this stage (decided 5 Nov 2026) - so it runs
# the stage unless SLR_FACIAL_AFFECT=0. Setting the variable either way
# applies to both defaults.
WEBSITE_FACIAL_AFFECT_ENABLED = _os.environ.get("SLR_FACIAL_AFFECT", "1") == "1"
FACIAL_AFFECT_SELECTION_PATH = FER2013_OUTPUT_DIR / "selection.json"
FACIAL_AFFECT_MAX_FRAMES = 16  # frames sampled uniformly per clip
# Square crop side = this x the larger side of the face-mesh bounding box.
# Fixed by eye to resemble FER-2013 framing (brow to chin); not tuned - there
# is no labelled signer data to tune it on.
FACIAL_AFFECT_CROP_MARGIN = 1.2

"""Project-wide paths, feature layout, MediaPipe landmark index groups and
feature flags for the ten-sign (custom10) pipeline, the FER-2013 facial
expression stage and the website.

Environment variables read here:
    SLR_MEDIAPIPE_DELEGATE   "cpu" (default) or "gpu"
    SLR_REPORT_FACE          "1" (default) / "0": face detection for reporting only
    SLR_FACIAL_AFFECT        facial-expression stage; library default off, website default on
    WLASL_INDEX_JSON, ASL_CITIZEN_ROOT, FER2013_ROOT   external dataset locations
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- MediaPipe models -------------------------------------------------------
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "face_landmarker.task"
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
POSE_MODEL_PATH = MODELS_DIR / "pose_landmarker.task"
# MediaPipe acceleration: "cpu" (default, what the app and every reported
# number uses) or "gpu" (MediaPipe's GPU delegate - Linux/macOS only, needs
# OpenGL ES/EGL). Only scripts/benchmark_latency.py's GPU runs set
# SLR_MEDIAPIPE_DELEGATE=gpu; the GPU delegate can differ numerically.
MEDIAPIPE_DELEGATE = os.environ.get("SLR_MEDIAPIPE_DELEGATE", "cpu").strip().lower()


def mediapipe_base_options(model_path):
    """BaseOptions for every landmarker, honouring MEDIAPIPE_DELEGATE."""
    import mediapipe as mp

    delegate = mp.tasks.BaseOptions.Delegate.GPU if MEDIAPIPE_DELEGATE == "gpu" else None
    return mp.tasks.BaseOptions(model_asset_path=str(model_path), delegate=delegate)


# --- Dataset directories ----------------------------------------------------
DATASET_DIR = PROJECT_ROOT / "dataset"
DATA_VIDEOS_DIR = DATASET_DIR / "videos"
DATA_METADATA_DIR = DATASET_DIR / "metadata"
DATA_PROCESSED_DIR = DATASET_DIR / "processed"

# Default output locations of the src/preprocessing/extract_* stages when run
# on their own (python -m ...). scripts/run_custom10_extraction.py passes the
# CUSTOM10_* locations below instead.
DATA_LANDMARKS_DIR = DATA_PROCESSED_DIR / "landmarks"
FACIAL_LANDMARKS_DIR = DATA_LANDMARKS_DIR / "face"
HAND_LANDMARKS_DIR = DATA_LANDMARKS_DIR / "hand"
POSE_LANDMARKS_DIR = DATA_LANDMARKS_DIR / "pose"
FACIAL_FEATURES_DIR = DATA_PROCESSED_DIR / "face"
HAND_FEATURES_DIR = DATA_PROCESSED_DIR / "hand"
POSE_FEATURES_DIR = DATA_PROCESSED_DIR / "pose"

FACIAL_LANDMARK_MANIFEST_PATH = DATA_METADATA_DIR / "facial_landmark_manifest.csv"
FACIAL_FEATURE_MANIFEST_PATH = DATA_METADATA_DIR / "facial_feature_manifest.csv"
HAND_LANDMARK_MANIFEST_PATH = DATA_METADATA_DIR / "hand_landmark_manifest.csv"
POSE_LANDMARK_MANIFEST_PATH = DATA_METADATA_DIR / "pose_landmark_manifest.csv"
HAND_FEATURE_MANIFEST_PATH = DATA_METADATA_DIR / "hand_feature_manifest.csv"
POSE_FEATURE_MANIFEST_PATH = DATA_METADATA_DIR / "pose_feature_manifest.csv"

# Per-stage error CSVs (git-ignored).
REPORTS_DIR = PROJECT_ROOT / "reports"
PREPROCESSING_REPORTS_DIR = REPORTS_DIR / "preprocessing"
FACIAL_LANDMARK_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "facial_landmark_errors.csv"
FACIAL_FEATURE_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "facial_feature_errors.csv"
HAND_LANDMARK_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "hand_landmark_errors.csv"
POSE_LANDMARK_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "pose_landmark_errors.csv"
HAND_FEATURE_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "hand_feature_errors.csv"
POSE_FEATURE_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "pose_feature_errors.csv"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_OUTPUT_DIR = OUTPUTS_DIR / "models"

FPS_DEFAULT = 30

# --- Crop-before-detect (MediaPipe Face Landmarker) --------------------------
# Cropping to the upper-centre region helped face detection on How2Sign's
# 1280x720 clips. Re-tested on a WLASL clip (69241.mp4): FaceLandmarker found
# the face in 75/75 frames with and without the crop, so it defaults OFF. The
# crop utility (src/frame_preprocessing.py) is kept and can be re-enabled
# per run.
FACE_CROP_ENABLED = False
FACE_CROP_TOP_RATIO = 0.55  # keep the top 55% of the frame's height
FACE_CROP_WIDTH_RATIO = 0.50  # keep the center 50% of the frame's width
FACE_CROP_SIZE = 640  # resize the crop to FACE_CROP_SIZE x FACE_CROP_SIZE

# Hand/pose detection always runs on the *full* frame.
HAND_POSE_CROP_ENABLED = False

# --- Canonical 468-point face mesh index groups -----------------------------
# "left"/"right" follow MediaPipe's convention: the SUBJECT's own left/right,
# which is mirrored relative to a front-facing camera image. Indices were
# verified against the canonical face model; always re-verify visually
# before trusting them for a new use case.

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

# --- Hand / pose landmark index groups --------------------------------------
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

# --- Custom 10-word vocabulary (WLASL + ASL Citizen / ASL-LEX) ---------------
# dataset/videos holds one flat folder of single-sign clips from two sources:
# WLASL (numeric video ids) and ASL Citizen (asl_citizen_<participant>_<file
# stem> ids). "ASL-Lex" in the project brief refers to ASL Citizen here:
# ASL-LEX itself is a lexical database with no training video, and ASL Citizen
# is the video corpus annotated with ASL-LEX glosses and codes - see
# src/vocabulary.py and docs/PROJECT_DOCUMENTATION.md §4.
CUSTOM10_MANIFEST_PATH = DATASET_DIR / "manifest.csv"
# Optional external annotation sources, only needed to (re)build the sample
# table in scripts/build_custom10_dataset.py. Nothing downstream reads them.
WLASL_INDEX_JSON_PATH = Path(os.environ.get("WLASL_INDEX_JSON", str(PROJECT_ROOT / "start_kit" / "WLASL_v0.3.json")))
ASL_CITIZEN_ROOT = Path(os.environ.get("ASL_CITIZEN_ROOT", str(PROJECT_ROOT / "external" / "ASL_Citizen")))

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
# Padded training tensors, one (target_length, 1598) array per clip.
CUSTOM10_RAW_FACE_HAND_POSE_DIR = CUSTOM10_PROCESSED_DIR / "raw_face_hand_pose"
CUSTOM10_MASKS_DIR = CUSTOM10_PROCESSED_DIR / "masks"
CUSTOM10_LABELS_DIR = CUSTOM10_PROCESSED_DIR / "labels"

# Feature layout of every training tensor and of live inference:
#   raw face mesh (478 x 3)   [0:1434]
#   hand features (132)       [1434:1566]
#   pose features (32)        [1566:1598]
_RAW_FACE_DIM = 478 * 3
_HAND_DIM = 132
_POSE_DIM = 32
CUSTOM10_RAW_FACE_SLICE = slice(0, _RAW_FACE_DIM)
CUSTOM10_HAND_SLICE = slice(_RAW_FACE_DIM, _RAW_FACE_DIM + _HAND_DIM)
CUSTOM10_HAND_POSE_SLICE = slice(_RAW_FACE_DIM, _RAW_FACE_DIM + _HAND_DIM + _POSE_DIM)
CUSTOM10_FEATURE_DIM = _RAW_FACE_DIM + _HAND_DIM + _POSE_DIM  # 1598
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

# Run MediaPipe FaceLandmarker at inference even when the loaded model only
# uses hands, so the demo reports hand and face detection side by side. Costs
# extra time per frame; set SLR_REPORT_FACE=0 to skip it for a hand-only model.
INFERENCE_REPORT_FACE_DETECTION = os.environ.get("SLR_REPORT_FACE", "1") == "1"

# --- FER-2013 facial-affect pilot (docs/fer2013_results.md) -----------------
# External dataset: <root>/{train,val,test}/<Class>/<n>.png, 48x48 greyscale.
# Set FER2013_ROOT to where it lives; images there are only ever read.
FER2013_ROOT = Path(os.environ.get("FER2013_ROOT", str(PROJECT_ROOT / "external" / "FER-2013")))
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
FACIAL_AFFECT_ENABLED = os.environ.get("SLR_FACIAL_AFFECT", "0") == "1"
# The website (app.py) is the multimodal prototype - sign from the hand-only
# model + facial expression from this stage (decided 5 Nov 2026) - so it runs
# the stage unless SLR_FACIAL_AFFECT=0. Setting the variable either way
# applies to both defaults.
WEBSITE_FACIAL_AFFECT_ENABLED = os.environ.get("SLR_FACIAL_AFFECT", "1") == "1"
FACIAL_AFFECT_SELECTION_PATH = FER2013_OUTPUT_DIR / "selection.json"
FACIAL_AFFECT_MAX_FRAMES = 16  # frames sampled uniformly per clip
# Square crop side = this x the larger side of the face-mesh bounding box.
# Fixed by eye to resemble FER-2013 framing (brow to chin); not tuned - there
# is no labelled signer data to tune it on.
FACIAL_AFFECT_CROP_MARGIN = 1.2

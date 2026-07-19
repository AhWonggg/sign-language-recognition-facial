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

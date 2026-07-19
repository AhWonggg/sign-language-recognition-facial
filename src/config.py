"""Project-wide paths and MediaPipe Face Landmarker index groups."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_RAW_VIDEOS_DIR = DATA_RAW_DIR / "videos"
DATA_RAW_TMP_DIR = DATA_RAW_DIR / "_tmp"
DATA_ANNOTATIONS_DIR = PROJECT_ROOT / "data" / "annotations"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATA_CLIPS_DIR = DATA_PROCESSED_DIR / "clips"
DATA_METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
DATA_LABELS_DIR = PROJECT_ROOT / "data" / "labels"
DATA_FEATURES_DIR = PROJECT_ROOT / "data" / "features"
FACIAL_LANDMARKS_DIR = DATA_FEATURES_DIR / "facial_landmarks"
FACIAL_LANDMARK_MANIFEST_PATH = DATA_METADATA_DIR / "facial_landmark_manifest.csv"
FACIAL_FEATURES_DIR = DATA_FEATURES_DIR / "facial"
FACIAL_FEATURE_MANIFEST_PATH = DATA_METADATA_DIR / "facial_feature_manifest.csv"
FACIAL_CLEAN_FEATURES_DIR = DATA_FEATURES_DIR / "facial_clean"
FACIAL_CLEAN_FEATURE_MANIFEST_PATH = DATA_METADATA_DIR / "facial_clean_feature_manifest.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
PREPROCESSING_REPORTS_DIR = REPORTS_DIR / "preprocessing"
DATASET_REPORT_DIR = PREPROCESSING_REPORTS_DIR / "dataset_analysis"
FACIAL_LANDMARK_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "facial_landmark_errors.csv"
FACIAL_FEATURE_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "facial_feature_errors.csv"
FACIAL_FEATURE_QUALITY_REPORT_PATH = PREPROCESSING_REPORTS_DIR / "facial_feature_quality_report.csv"
FACIAL_FEATURE_SUMMARY_PATH = PREPROCESSING_REPORTS_DIR / "facial_feature_summary.txt"
FACIAL_CLEANING_REPORT_PATH = PREPROCESSING_REPORTS_DIR / "facial_cleaning_report.csv"
FACIAL_CLEANING_SUMMARY_PATH = PREPROCESSING_REPORTS_DIR / "facial_cleaning_summary.txt"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
LANDMARK_VISUALIZATION_DIR = OUTPUTS_DIR / "landmark_visualization"
FACE_CROP_DEBUG_DIR = OUTPUTS_DIR / "face_crop_debug"

CLIP_MANIFEST_PATH = DATA_METADATA_DIR / "clip_manifest.csv"

FPS_DEFAULT = 30

# --- Milestone 3: facial feature dataset preparation ------------------------
DOCS_DIR = PROJECT_ROOT / "docs"
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_PREPROCESSING_DIR = MODELS_DIR / "preprocessing"
OUTPUTS_MILESTONE3_DIR = OUTPUTS_DIR / "milestone3"
DATA_PROCESSED_FACIAL_SEQUENCES_DIR = DATA_PROCESSED_DIR / "facial_sequences"
DATA_PROCESSED_MILESTONE3_DIR = DATA_PROCESSED_DIR / "milestone3"

# Phase 2: master dataset manifest joining every Milestone 1/2 manifest.
FACIAL_DATASET_MANIFEST_PATH = DATA_METADATA_DIR / "facial_dataset_manifest.csv"
DATASET_MANIFEST_SUMMARY_PATH = PREPROCESSING_REPORTS_DIR / "facial_dataset_manifest_summary.txt"

# Phase 3: per-sample validation.
MILESTONE3_VALIDATION_REPORT_PATH = PREPROCESSING_REPORTS_DIR / "milestone3_validation_report.csv"
MILESTONE3_VALIDATION_SUMMARY_PATH = PREPROCESSING_REPORTS_DIR / "milestone3_validation_summary.txt"
EXCLUDED_SAMPLES_PATH = DATA_METADATA_DIR / "excluded_samples.csv"

# Physiologically-implausible value bounds for the continuous (non-velocity,
# non-binary) feature columns, used by Phase 3 validation. Velocities already
# have their own tighter limits enforced in clean_facial_features.py
# (VELOCITY_LIMITS); these are looser sanity bounds applied post-cleaning.
FEATURE_VALUE_BOUNDS: dict[str, tuple[float, float]] = {
    "eyebrow_left_raise": (-2.0, 2.0),
    "eyebrow_right_raise": (-2.0, 2.0),
    "eyebrow_distance": (0.0, 3.0),
    "eye_left_ratio": (0.0, 1.0),
    "eye_right_ratio": (0.0, 1.0),
    "eye_avg_ratio": (0.0, 1.0),
    "mouth_opening": (0.0, 3.0),
    "mouth_width": (0.0, 3.0),
    "head_pitch": (-180.0, 180.0),
    "head_yaw": (-180.0, 180.0),
    "head_roll": (-180.0, 180.0),
}

# Phase 4: facial-detection quality analysis. Bands are checked low-to-high;
# a sample falls in the first band whose lower bound it meets.
DETECTION_QUALITY_BANDS: list[tuple[str, float]] = [
    ("excellent", 0.95),
    ("good", 0.85),
    ("moderate", 0.70),
    ("poor", 0.50),
    ("critical", 0.0),
]
# Below this detection rate a sample is flagged "warning" (still usable, but
# reviewed) rather than "valid" in Phase 3 validation.
MIN_DETECTION_RATE = 0.70
# Below this detection rate AND with fewer than MIN_USABLE_DETECTED_FRAMES
# real detections, a sample is excluded outright (Phase 3/4 documented rule -
# detection quality alone never triggers exclusion; both conditions must hold).
CRITICAL_DETECTION_RATE = 0.30
MIN_USABLE_DETECTED_FRAMES = 8

FACIAL_DETECTION_QUALITY_ANALYSIS_PATH = PREPROCESSING_REPORTS_DIR / "facial_detection_quality_analysis.csv"
FACIAL_DETECTION_QUALITY_SUMMARY_PATH = PREPROCESSING_REPORTS_DIR / "facial_detection_quality_summary.txt"

# Phase 5: facial-expression taxonomy.
FACIAL_EXPRESSION_CATEGORIES_PATH = DATA_METADATA_DIR / "facial_expression_categories.csv"
FACIAL_EXPRESSION_LABEL_DOC_PATH = DOCS_DIR / "facial_expression_label_definition.md"

# Phase 6/7: label mapping and encoding.
FEATURE_LABEL_MAPPING_PATH = DATA_METADATA_DIR / "feature_label_mapping.csv"
LABEL_TO_ID_PATH = DATA_METADATA_DIR / "label_to_id.json"
ID_TO_LABEL_PATH = DATA_METADATA_DIR / "id_to_label.json"
LABEL_ENCODING_REPORT_PATH = PREPROCESSING_REPORTS_DIR / "label_encoding_report.txt"
UNKNOWN_LABEL_ID = -1  # reserved id for labels never seen during encoder fitting
RARE_CLASS_THRESHOLD = 20  # a class with fewer samples than this is flagged "rare"

# Phase 8: missing-frame handling.
FACIAL_PREPROCESSING_MANIFEST_PATH = DATA_METADATA_DIR / "facial_preprocessing_manifest.csv"
MAX_INTERPOLATION_GAP = 5  # frames; longer internal face_detected=0 runs are left un-interpolated

# Phase 9: feature scaling.
FACIAL_FEATURE_SCALER_PATH = MODELS_PREPROCESSING_DIR / "facial_feature_scaler.pkl"
FACIAL_FEATURE_SCALER_PARAMS_PATH = MODELS_PREPROCESSING_DIR / "facial_feature_scaler_parameters.json"
FACIAL_FEATURE_ORDER_PATH = DATA_METADATA_DIR / "facial_feature_order.json"
FEATURE_SCALING_METHOD = "standard"  # "standard" (z-score) or "robust" (median/IQR)
# Never z-score these - they are binary flags, not continuous measurements.
BINARY_FEATURE_COLUMNS = ["blink_left", "blink_right", "face_detected"]

# Phase 10: sequence-length normalization.
SEQUENCE_NORMALIZATION_METHOD = "pad_and_mask"  # pad short sequences, truncate the long tail, boolean mask
SEQUENCE_LENGTH_PERCENTILE = 95  # target length = this percentile of TRAIN split's sequence lengths
TARGET_SEQUENCE_LENGTH = None  # resolved at runtime from the training split; set to override

# Phase 11: dataset split.
RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15
TRAIN_MANIFEST_PATH = DATA_METADATA_DIR / "train_manifest.csv"
VALIDATION_MANIFEST_PATH = DATA_METADATA_DIR / "validation_manifest.csv"
TEST_MANIFEST_PATH = DATA_METADATA_DIR / "test_manifest.csv"
DATASET_SPLIT_SUMMARY_PATH = DATA_METADATA_DIR / "dataset_split_summary.csv"

# --- Crop-before-detect (MediaPipe Face Landmarker) --------------------------
# How2Sign clips are 1280x720 with the signer framed from the waist up, so
# the face occupies too little of the frame for MediaPipe's face detector to
# reliably find it. Cropping to the upper-center region where the face
# actually sits, then resizing to a fixed square, restores the face's
# relative size in the image MediaPipe sees. This only changes the frame
# passed to detection - saved landmarks, features, and manifests are
# unaffected. See src/frame_preprocessing.py.
FACE_CROP_ENABLED = True
FACE_CROP_TOP_RATIO = 0.55  # keep the top 55% of the frame's height
FACE_CROP_WIDTH_RATIO = 0.50  # keep the center 50% of the frame's width
FACE_CROP_SIZE = 640  # resize the crop to FACE_CROP_SIZE x FACE_CROP_SIZE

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

# --- Milestone 4: multimodal (face + hand + pose) dataset preparation -------
# Model files, obtained the same way as models/face_landmarker.task (MediaPipe
# Tasks API, downloaded from https://storage.googleapis.com/mediapipe-models/).
# Kept as separate HandLandmarker/PoseLandmarker tasks rather than the legacy
# `mp.solutions.holistic.Holistic` API, which this MediaPipe version
# (0.10.35) no longer ships - see docs/milestone4_feasibility_assessment.md
# Section 3 for the rationale.
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
POSE_MODEL_PATH = MODELS_DIR / "pose_landmarker.task"

HAND_LANDMARKS_DIR = DATA_FEATURES_DIR / "hand_landmarks"
HAND_LANDMARK_MANIFEST_PATH = DATA_METADATA_DIR / "hand_landmark_manifest.csv"
HAND_LANDMARK_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "hand_landmark_errors.csv"

POSE_LANDMARKS_DIR = DATA_FEATURES_DIR / "pose_landmarks"
POSE_LANDMARK_MANIFEST_PATH = DATA_METADATA_DIR / "pose_landmark_manifest.csv"
POSE_LANDMARK_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "pose_landmark_errors.csv"

BODY_FEATURES_DIR = DATA_FEATURES_DIR / "body"  # engineered hand+pose features
BODY_FEATURE_MANIFEST_PATH = DATA_METADATA_DIR / "body_feature_manifest.csv"
BODY_FEATURE_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "body_feature_errors.csv"

MULTIMODAL_FEATURES_DIR = DATA_FEATURES_DIR / "multimodal"  # face + hand + pose fused
MULTIMODAL_FEATURE_MANIFEST_PATH = DATA_METADATA_DIR / "multimodal_feature_manifest.csv"
MULTIMODAL_FUSION_SUMMARY_PATH = PREPROCESSING_REPORTS_DIR / "multimodal_fusion_summary.txt"

# Unlike face detection, hand/pose detection is run on the *full* frame, not
# the upper-center face crop (FACE_CROP_*) - How2Sign clips frame the signer
# from the waist up specifically so hands and arms stay in view, and the
# face crop region would clip off hands whenever they move away from the face.
HAND_POSE_CROP_ENABLED = False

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

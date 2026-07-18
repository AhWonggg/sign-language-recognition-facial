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
REPORTS_DIR = PROJECT_ROOT / "reports"
PREPROCESSING_REPORTS_DIR = REPORTS_DIR / "preprocessing"
DATASET_REPORT_DIR = PREPROCESSING_REPORTS_DIR / "dataset_analysis"
FACIAL_LANDMARK_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "facial_landmark_errors.csv"
FACIAL_FEATURE_ERRORS_PATH = PREPROCESSING_REPORTS_DIR / "facial_feature_errors.csv"
FACIAL_FEATURE_QUALITY_REPORT_PATH = PREPROCESSING_REPORTS_DIR / "facial_feature_quality_report.csv"
FACIAL_FEATURE_SUMMARY_PATH = PREPROCESSING_REPORTS_DIR / "facial_feature_summary.txt"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
LANDMARK_VISUALIZATION_DIR = OUTPUTS_DIR / "landmark_visualization"

FPS_DEFAULT = 30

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

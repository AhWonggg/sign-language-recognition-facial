"""Hand and pose landmark detection and movement-feature engineering.

Mirrors the structure of face_features.py, but for MediaPipe's HandLandmarker
and PoseLandmarker tasks. Unlike the facial-expression features (small,
hand-crafted, geometrically interpretable), hand/pose features are close to
the raw landmark coordinates themselves (normalised for translation/scale)
plus a handful of movement/velocity summaries - full hand shape is the signal
that matters for manual sign features, not a reduced set of named measurements.

Migrated unchanged from the How2Sign Milestone 4 project - landmark
selection, normalization formulas, and velocity calculations are identical.

BodyFeatureExtractor works from one entry point:
  - extract_from_array(left_hand, right_hand, pose): raw landmark arrays
    already saved to disk by
    src/preprocessing/extract_hand_pose_landmarks.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import mediapipe as mp
import numpy as np

from . import config

# --- Feature column definitions ---------------------------------------------

_HAND_COORD_COLUMNS = [
    f"{side}_hand_{axis}{i}"
    for side in ("left", "right")
    for i in range(config.NUM_HAND_LANDMARKS)
    for axis in ("x", "y", "z")
]

HAND_FEATURE_COLUMNS = _HAND_COORD_COLUMNS + [
    "left_hand_wrist_velocity",
    "right_hand_wrist_velocity",
    "left_hand_openness",
    "right_hand_openness",
    "left_hand_detected",
    "right_hand_detected",
]

_POSE_COORD_COLUMNS = [
    f"pose_{name}_{axis}"
    for name in config.POSE_UPPER_BODY_POINTS
    for axis in ("x", "y", "z")
]

POSE_FEATURE_COLUMNS = _POSE_COORD_COLUMNS + [
    "pose_left_wrist_velocity",
    "pose_right_wrist_velocity",
    "pose_shoulder_tilt",
    "pose_movement",
    "pose_detected",
]

BODY_FEATURE_COLUMNS = HAND_FEATURE_COLUMNS + POSE_FEATURE_COLUMNS


# --- MediaPipe task wrappers -------------------------------------------------


class HandLandmarkerModel:
    """Thin wrapper around MediaPipe's HandLandmarker task (2 hands)."""

    _RUNNING_MODES = {
        "IMAGE": mp.tasks.vision.RunningMode.IMAGE,
        "VIDEO": mp.tasks.vision.RunningMode.VIDEO,
        "LIVE_STREAM": mp.tasks.vision.RunningMode.LIVE_STREAM,
    }

    def __init__(self, running_mode: str = "VIDEO", num_hands: int = 2):
        mode = self._RUNNING_MODES[running_mode]
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(config.HAND_MODEL_PATH)),
            running_mode=mode,
            num_hands=num_hands,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._mode = mode

    def detect(self, rgb_frame: np.ndarray, timestamp_ms: int = 0):
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        if self._mode == mp.tasks.vision.RunningMode.IMAGE:
            return self._landmarker.detect(mp_image)
        return self._landmarker.detect_for_video(mp_image, timestamp_ms)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandLandmarkerModel":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class PoseLandmarkerModel:
    """Thin wrapper around MediaPipe's PoseLandmarker task (1 person)."""

    _RUNNING_MODES = {
        "IMAGE": mp.tasks.vision.RunningMode.IMAGE,
        "VIDEO": mp.tasks.vision.RunningMode.VIDEO,
        "LIVE_STREAM": mp.tasks.vision.RunningMode.LIVE_STREAM,
    }

    def __init__(self, running_mode: str = "VIDEO", num_poses: int = 1):
        mode = self._RUNNING_MODES[running_mode]
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(config.POSE_MODEL_PATH)),
            running_mode=mode,
            num_poses=num_poses,
        )
        self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        self._mode = mode

    def detect(self, rgb_frame: np.ndarray, timestamp_ms: int = 0):
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        if self._mode == mp.tasks.vision.RunningMode.IMAGE:
            return self._landmarker.detect(mp_image)
        return self._landmarker.detect_for_video(mp_image, timestamp_ms)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "PoseLandmarkerModel":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# --- Raw-landmark conversion -------------------------------------------------


def hand_landmarks_to_array(mp_landmarks) -> np.ndarray:
    """One hand's MediaPipe NormalizedLandmark list -> (21, 3) float32 array."""
    return np.array([[lm.x, lm.y, lm.z] for lm in mp_landmarks], dtype=np.float32)


def pose_landmarks_to_array(mp_landmarks) -> np.ndarray:
    """One person's MediaPipe NormalizedLandmark list -> (33, 4) float32 array
    of (x, y, z, visibility)."""
    return np.array(
        [[lm.x, lm.y, lm.z, lm.visibility] for lm in mp_landmarks], dtype=np.float32
    )


def split_hands_by_side(result) -> tuple[np.ndarray, np.ndarray]:
    """Assigns each detected hand in a HandLandmarker result to a
    (21, 3) left_hand / right_hand array using MediaPipe's own handedness
    classification, zero-filling whichever side wasn't detected this frame.

    MediaPipe's "Left"/"Right" handedness label already follows the
    subject's-own-hand convention (mirrored relative to a front-facing
    camera image), matching how src/config.py names LEFT_EYE/RIGHT_EYE for
    the face - always re-verify visually before trusting it for a new camera
    setup, per the same caveat in config.py.
    """
    left = np.zeros((config.NUM_HAND_LANDMARKS, 3), dtype=np.float32)
    right = np.zeros((config.NUM_HAND_LANDMARKS, 3), dtype=np.float32)

    if not result.hand_landmarks:
        return left, right

    for hand_landmarks, handedness in zip(result.hand_landmarks, result.handedness):
        side = handedness[0].category_name  # "Left" or "Right"
        array = hand_landmarks_to_array(hand_landmarks)
        if side == "Left":
            left = array
        elif side == "Right":
            right = array

    return left, right


def is_valid_hand(landmarks: np.ndarray) -> bool:
    return bool(np.any(landmarks != 0))


def is_valid_pose(landmarks: np.ndarray) -> bool:
    return bool(np.any(landmarks != 0))


# --- Feature engineering -----------------------------------------------------


def _xyz(landmarks: np.ndarray, index: int) -> np.ndarray:
    return np.asarray(landmarks[index, :3], dtype=np.float64)


def hand_size(landmarks: np.ndarray) -> float:
    """Wrist-to-middle-finger-MCP distance; the scale reference that makes
    hand shape features invariant to hand size and camera distance."""
    wrist = _xyz(landmarks, config.HAND_WRIST)
    mcp = _xyz(landmarks, config.HAND_MIDDLE_FINGER_MCP)
    return float(np.linalg.norm(wrist - mcp))


def normalized_hand_coords(landmarks: np.ndarray) -> np.ndarray:
    """(21, 3) hand landmarks -> wrist-relative, hand-size-scaled coords, so
    hand shape is comparable across signers and camera distances. Returns
    zeros unchanged (a missing-detection frame stays all-zero)."""
    if not is_valid_hand(landmarks):
        return np.zeros((config.NUM_HAND_LANDMARKS, 3), dtype=np.float64)

    scale = hand_size(landmarks)
    wrist = _xyz(landmarks, config.HAND_WRIST)
    return (landmarks[:, :3].astype(np.float64) - wrist) / (scale + 1e-6)


def hand_openness(landmarks: np.ndarray, scale: float) -> float:
    """Mean wrist-to-fingertip distance, normalised by hand size. Larger
    values = fingers extended away from the wrist (open hand); smaller
    values = fingers curled toward the wrist (fist/closed handshape)."""
    wrist = _xyz(landmarks, config.HAND_WRIST)
    tip_distances = [
        np.linalg.norm(_xyz(landmarks, tip) - wrist) for tip in config.HAND_FINGERTIPS
    ]
    return float(np.mean(tip_distances)) / (scale + 1e-6)


def pose_scale(landmarks: np.ndarray) -> float:
    """Shoulder-width distance; the scale reference for pose features,
    analogous to interocular distance for the face."""
    left = _xyz(landmarks, config.POSE_LEFT_SHOULDER)
    right = _xyz(landmarks, config.POSE_RIGHT_SHOULDER)
    return float(np.linalg.norm(left - right))


def normalized_pose_coords(landmarks: np.ndarray) -> dict[str, np.ndarray]:
    """Upper-body pose points -> shoulder-midpoint-relative, shoulder-width-
    scaled coords, keyed by point name. Returns zeros unchanged (a missing-
    detection frame stays all-zero)."""
    if not is_valid_pose(landmarks):
        return {name: np.zeros(3) for name in config.POSE_UPPER_BODY_POINTS}

    scale = pose_scale(landmarks)
    left_shoulder = _xyz(landmarks, config.POSE_LEFT_SHOULDER)
    right_shoulder = _xyz(landmarks, config.POSE_RIGHT_SHOULDER)
    center = (left_shoulder + right_shoulder) / 2.0

    return {
        name: (_xyz(landmarks, idx) - center) / (scale + 1e-6)
        for name, idx in config.POSE_UPPER_BODY_POINTS.items()
    }


def shoulder_tilt(landmarks: np.ndarray) -> float:
    """In-image tilt (roll, degrees) of the shoulder line - same idea as
    head_roll in face_features.py, but for the torso."""
    left = _xyz(landmarks, config.POSE_LEFT_SHOULDER)
    right = _xyz(landmarks, config.POSE_RIGHT_SHOULDER)
    return float(np.degrees(np.arctan2(left[1] - right[1], left[0] - right[0])))


@dataclass
class _PrevState:
    left_wrist_raw: np.ndarray | None = None
    right_wrist_raw: np.ndarray | None = None
    pose_left_wrist_raw: np.ndarray | None = None
    pose_right_wrist_raw: np.ndarray | None = None
    pose_upper_body_raw: np.ndarray | None = None  # (9, 3) stacked raw points


class BodyFeatureExtractor:
    """Converts one frame's raw hand + pose landmark arrays into an
    engineered feature row, tracking previous-frame raw positions so it can
    compute velocity/movement features."""

    def __init__(self, fps: float = config.FPS_DEFAULT):
        self._fps = fps
        self._prev = _PrevState()

    def extract_from_array(
        self,
        left_hand: np.ndarray,
        right_hand: np.ndarray,
        pose: np.ndarray,
    ) -> dict[str, float]:
        """left_hand, right_hand: (21, 3) raw arrays (zeros if undetected).
        pose: (33, 4) raw array (zeros if undetected).
        Returns a dict of BODY_FEATURE_COLUMNS -> value for this frame."""
        row: dict[str, float] = {}
        row.update(self._hand_features("left", left_hand))
        row.update(self._hand_features("right", right_hand))
        row.update(self._pose_features(pose))
        return row

    def _hand_features(self, side: str, landmarks: np.ndarray) -> dict[str, float]:
        detected = is_valid_hand(landmarks)
        norm_coords = normalized_hand_coords(landmarks)

        coords: dict[str, float] = {}
        for i in range(config.NUM_HAND_LANDMARKS):
            coords[f"{side}_hand_x{i}"] = float(norm_coords[i, 0])
            coords[f"{side}_hand_y{i}"] = float(norm_coords[i, 1])
            coords[f"{side}_hand_z{i}"] = float(norm_coords[i, 2])

        wrist_raw = _xyz(landmarks, config.HAND_WRIST) if detected else None
        prev_wrist = getattr(self._prev, f"{side}_wrist_raw")
        wrist_velocity = self._velocity(wrist_raw, prev_wrist)
        setattr(self._prev, f"{side}_wrist_raw", wrist_raw)

        openness = hand_openness(landmarks, hand_size(landmarks)) if detected else 0.0

        coords[f"{side}_hand_wrist_velocity"] = wrist_velocity
        coords[f"{side}_hand_openness"] = openness
        coords[f"{side}_hand_detected"] = float(detected)
        return coords

    def _pose_features(self, landmarks: np.ndarray) -> dict[str, float]:
        detected = is_valid_pose(landmarks)
        norm_points = normalized_pose_coords(landmarks)

        row: dict[str, float] = {}
        for name, point in norm_points.items():
            row[f"pose_{name}_x"] = float(point[0])
            row[f"pose_{name}_y"] = float(point[1])
            row[f"pose_{name}_z"] = float(point[2])

        left_wrist_raw = _xyz(landmarks, config.POSE_LEFT_WRIST) if detected else None
        right_wrist_raw = _xyz(landmarks, config.POSE_RIGHT_WRIST) if detected else None
        row["pose_left_wrist_velocity"] = self._velocity(
            left_wrist_raw, self._prev.pose_left_wrist_raw
        )
        row["pose_right_wrist_velocity"] = self._velocity(
            right_wrist_raw, self._prev.pose_right_wrist_raw
        )
        self._prev.pose_left_wrist_raw = left_wrist_raw
        self._prev.pose_right_wrist_raw = right_wrist_raw

        row["pose_shoulder_tilt"] = shoulder_tilt(landmarks) if detected else 0.0

        if detected:
            upper_body_raw = np.stack(
                [_xyz(landmarks, idx) for idx in config.POSE_UPPER_BODY_POINTS.values()]
            )
        else:
            upper_body_raw = None
        row["pose_movement"] = self._movement(upper_body_raw, self._prev.pose_upper_body_raw)
        self._prev.pose_upper_body_raw = upper_body_raw

        row["pose_detected"] = float(detected)
        return row

    def _velocity(self, current: np.ndarray | None, previous: np.ndarray | None) -> float:
        if current is None or previous is None:
            return 0.0
        return float(np.linalg.norm(current - previous) * self._fps)

    def _movement(self, current: np.ndarray | None, previous: np.ndarray | None) -> float:
        """Mean per-point velocity magnitude across a set of raw points -
        a single scalar summarising how much the whole upper body moved
        between consecutive frames."""
        if current is None or previous is None:
            return 0.0
        return float(np.mean(np.linalg.norm(current - previous, axis=1)) * self._fps)

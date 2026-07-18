"""Facial landmark detection and expression-feature engineering.

Wraps MediaPipe's FaceLandmarker task and converts raw 3D landmarks into a
small set of interpretable facial-expression features (eyebrows, eyes,
mouth, head pose) intended as LSTM input for sign-language non-manual
markers.
"""

from __future__ import annotations

from dataclasses import dataclass

import mediapipe as mp
import numpy as np

from . import config

FEATURE_COLUMNS = [
    "eyebrow_left_raise",
    "eyebrow_right_raise",
    "eyebrow_distance",
    "eyebrow_left_velocity",
    "eyebrow_right_velocity",
    "eye_left_ratio",
    "eye_right_ratio",
    "eye_avg_ratio",
    "blink_left",
    "blink_right",
    "mouth_opening",
    "mouth_width",
    "mouth_velocity",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "head_velocity",
]

# EAR below this value is treated as an eye closure/blink. Soukupova & Cech
# (2016) report ~0.2 as a typical threshold; re-tune against your own footage.
EAR_BLINK_THRESHOLD = 0.21


class FaceLandmarkerModel:
    """Thin wrapper around MediaPipe's FaceLandmarker task."""

    _RUNNING_MODES = {
        "IMAGE": mp.tasks.vision.RunningMode.IMAGE,
        "VIDEO": mp.tasks.vision.RunningMode.VIDEO,
        "LIVE_STREAM": mp.tasks.vision.RunningMode.LIVE_STREAM,
    }

    def __init__(self, running_mode: str = "VIDEO", num_faces: int = 1):
        mode = self._RUNNING_MODES[running_mode]
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(config.MODEL_PATH)
            ),
            running_mode=mode,
            num_faces=num_faces,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._mode = mode

    def detect(self, rgb_frame: np.ndarray, timestamp_ms: int = 0):
        """Run detection on one RGB frame (HxWx3, uint8)."""
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        if self._mode == mp.tasks.vision.RunningMode.IMAGE:
            return self._landmarker.detect(mp_image)
        return self._landmarker.detect_for_video(mp_image, timestamp_ms)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "FaceLandmarkerModel":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _xyz(landmarks, index: int) -> np.ndarray:
    lm = landmarks[index]
    return np.array([lm.x, lm.y, lm.z])


def _dist(landmarks, i: int, j: int) -> float:
    return float(np.linalg.norm(_xyz(landmarks, i) - _xyz(landmarks, j)))


def interocular_distance(landmarks) -> float:
    """Distance between the outer eye corners; the scale reference used to
    normalise every other distance feature so they stay comparable across
    subjects and camera distances."""
    return _dist(landmarks, config.LEFT_EYE_OUTER_CORNER, config.RIGHT_EYE_OUTER_CORNER)


def eye_aspect_ratio(landmarks, eye_points: list[int]) -> float:
    """EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||).

    Drops sharply when the eyelid closes, since the vertical terms shrink
    while the horizontal corner distance stays roughly constant.
    """
    p1, p2, p3, p4, p5, p6 = eye_points
    vertical = _dist(landmarks, p2, p6) + _dist(landmarks, p3, p5)
    horizontal = _dist(landmarks, p1, p4)
    return vertical / (2.0 * horizontal + 1e-6)


def eyebrow_raise(landmarks, eyebrow_points: list[int], eye_points: list[int], scale: float) -> float:
    """Vertical gap between an eyebrow and its eye, normalised by scale.
    Larger values = eyebrow raised further above the eye."""
    eyebrow_center = np.mean([_xyz(landmarks, i) for i in eyebrow_points], axis=0)
    eye_center = np.mean([_xyz(landmarks, i) for i in eye_points], axis=0)
    # Image y grows downward, so eye_y - eyebrow_y is positive and grows
    # as the eyebrow lifts further above the eye.
    return float(eye_center[1] - eyebrow_center[1]) / scale


def eyebrow_distance(landmarks, scale: float) -> float:
    """Distance between the two inner eyebrow points, normalised by scale.
    Shrinks when frowning (brows drawn together)."""
    return _dist(landmarks, config.LEFT_EYEBROW_INNER, config.RIGHT_EYEBROW_INNER) / scale


def mouth_opening(landmarks, scale: float) -> float:
    return _dist(landmarks, config.MOUTH_TOP_INNER, config.MOUTH_BOTTOM_INNER) / scale


def mouth_width(landmarks, scale: float) -> float:
    return _dist(landmarks, config.MOUTH_LEFT_CORNER, config.MOUTH_RIGHT_CORNER) / scale


def head_pose_euler_angles(transformation_matrix) -> tuple[float, float, float]:
    """Decompose FaceLandmarker's 4x4 facial transformation matrix into
    (pitch, yaw, roll) in degrees, using the standard XYZ Euler decomposition.
    Near-vertical head poses (gimbal lock) fall back to roll=0."""
    r = np.asarray(transformation_matrix)[:3, :3]
    sy = np.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
    if sy >= 1e-6:
        pitch = np.arctan2(r[2, 1], r[2, 2])
        yaw = np.arctan2(-r[2, 0], sy)
        roll = np.arctan2(r[1, 0], r[0, 0])
    else:
        pitch = np.arctan2(-r[1, 2], r[1, 1])
        yaw = np.arctan2(-r[2, 0], sy)
        roll = 0.0
    pitch, yaw, roll = np.degrees([pitch, yaw, roll])
    return float(pitch), float(yaw), float(roll)


@dataclass
class _PrevState:
    eyebrow_left: float | None = None
    eyebrow_right: float | None = None
    mouth_opening: float | None = None
    head_angles: np.ndarray | None = None


class FeatureExtractor:
    """Converts one FaceLandmarker result into an engineered feature row,
    tracking previous-frame state so it can compute velocity features."""

    def __init__(self, fps: float = config.FPS_DEFAULT):
        self._fps = fps
        self._prev = _PrevState()

    def extract(self, result) -> dict[str, float] | None:
        """Returns a dict of FEATURE_COLUMNS -> value, or None if no face
        was detected in this frame."""
        if not result.face_landmarks:
            return None

        landmarks = result.face_landmarks[0]
        scale = interocular_distance(landmarks)

        eb_left = eyebrow_raise(landmarks, config.LEFT_EYEBROW, config.LEFT_EYE, scale)
        eb_right = eyebrow_raise(landmarks, config.RIGHT_EYEBROW, config.RIGHT_EYE, scale)
        eb_dist = eyebrow_distance(landmarks, scale)

        ear_left = eye_aspect_ratio(landmarks, config.LEFT_EYE)
        ear_right = eye_aspect_ratio(landmarks, config.RIGHT_EYE)

        mouth_open = mouth_opening(landmarks, scale)
        mouth_w = mouth_width(landmarks, scale)

        if result.facial_transformation_matrixes:
            pitch, yaw, roll = head_pose_euler_angles(
                result.facial_transformation_matrixes[0]
            )
        else:
            pitch = yaw = roll = 0.0
        angles = np.array([pitch, yaw, roll])

        eb_left_vel = self._velocity(eb_left, self._prev.eyebrow_left)
        eb_right_vel = self._velocity(eb_right, self._prev.eyebrow_right)
        mouth_vel = self._velocity(mouth_open, self._prev.mouth_opening)
        head_vel = (
            0.0
            if self._prev.head_angles is None
            else float(np.linalg.norm(angles - self._prev.head_angles) * self._fps)
        )

        self._prev = _PrevState(eb_left, eb_right, mouth_open, angles)

        return {
            "eyebrow_left_raise": eb_left,
            "eyebrow_right_raise": eb_right,
            "eyebrow_distance": eb_dist,
            "eyebrow_left_velocity": eb_left_vel,
            "eyebrow_right_velocity": eb_right_vel,
            "eye_left_ratio": ear_left,
            "eye_right_ratio": ear_right,
            "eye_avg_ratio": (ear_left + ear_right) / 2.0,
            "blink_left": float(ear_left < EAR_BLINK_THRESHOLD),
            "blink_right": float(ear_right < EAR_BLINK_THRESHOLD),
            "mouth_opening": mouth_open,
            "mouth_width": mouth_w,
            "mouth_velocity": mouth_vel,
            "head_pitch": pitch,
            "head_yaw": yaw,
            "head_roll": roll,
            "head_velocity": head_vel,
        }

    def _velocity(self, current: float, previous: float | None) -> float:
        if previous is None:
            return 0.0
        return float((current - previous) * self._fps)

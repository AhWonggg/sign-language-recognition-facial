"""Frame preprocessing for MediaPipe Face Landmarker detection input.

Migrated unchanged from the How2Sign Milestone 3 project. How2Sign clips
are 1280x720 with the signer framed from the waist up, so the face occupies
too little of the frame for MediaPipe's face detector to reliably find it in
that dataset; cropping to the upper-center region where the face actually
sits, then resizing to a fixed square, restored the face's relative size in
the image MediaPipe sees.

WLASL clips (checked: dataset/videos/69241.mp4, same 1280x720 waist-up
framing) were empirically re-tested rather than assuming the crop still
helps: FaceLandmarker detected the face in 75/75 raw frames, identical to
75/75 with the crop applied. No measurable benefit was found, so
config.FACE_CROP_ENABLED defaults to False for WLASL - this module (and its
ratios) are kept unchanged so cropping can still be enabled per-run if a
future video needs it.

This module only decides what frame gets *handed to the detector*. It does
not touch landmark extraction, feature engineering, or anything saved to
disk elsewhere in the pipeline - callers still receive normalized landmark
coordinates exactly as before, just detected against a cropped/resized
frame instead of the full one when enabled.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import config


def compute_crop_box(
    frame_height: int,
    frame_width: int,
    top_ratio: float = config.FACE_CROP_TOP_RATIO,
    width_ratio: float = config.FACE_CROP_WIDTH_RATIO,
) -> tuple[int, int, int, int]:
    """Returns (x0, y0, x1, y1) pixel bounds of the upper-center crop
    region: the top `top_ratio` of the frame's height, centered over the
    middle `width_ratio` of its width."""
    crop_height = max(1, round(frame_height * top_ratio))
    crop_width = max(1, round(frame_width * width_ratio))
    x0 = (frame_width - crop_width) // 2
    y0 = 0
    x1 = x0 + crop_width
    y1 = crop_height
    return x0, y0, x1, y1


def crop_and_resize(
    frame_bgr: np.ndarray,
    top_ratio: float = config.FACE_CROP_TOP_RATIO,
    width_ratio: float = config.FACE_CROP_WIDTH_RATIO,
    size: int = config.FACE_CROP_SIZE,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crops the upper-center region of `frame_bgr` and resizes it to a
    `size` x `size` square. Returns (resized_frame, crop_box), where
    crop_box is the (x0, y0, x1, y1) pixel bounds used, in the original
    frame's coordinate space."""
    height, width = frame_bgr.shape[:2]
    x0, y0, x1, y1 = compute_crop_box(height, width, top_ratio, width_ratio)
    cropped = frame_bgr[y0:y1, x0:x1]
    resized = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_LINEAR)
    return resized, (x0, y0, x1, y1)


def prepare_detection_frame(
    frame_bgr: np.ndarray, enabled: bool | None = None
) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """Returns the frame that should be passed to MediaPipe for detection.

    When face cropping is enabled, returns the crop+resize of `frame_bgr`
    plus the crop box it used. When disabled, returns `frame_bgr` unchanged
    and a None crop box.

    `enabled` defaults to config.FACE_CROP_ENABLED; pass it explicitly to
    override (used by the before/after comparison and debug visualization).
    """
    if enabled is None:
        enabled = config.FACE_CROP_ENABLED
    if not enabled:
        return frame_bgr, None
    return crop_and_resize(frame_bgr)

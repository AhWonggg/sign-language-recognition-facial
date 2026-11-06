"""Production inference pipeline.

Video (file or a list of captured frames) -> MediaPipe landmark extraction ->
the same feature layout the model was trained on -> pad/truncate ->
Transformer forward pass -> ranked sign predictions.

Which model is loaded is decided by a profile (config.INFERENCE_PROFILE):

* "custom10" (current): a model trained by scripts/train_custom10.py on the
  ten target signs. Its run directory's model_config.json says which
  modalities it uses (hand only, or hand + face, ...), so only the MediaPipe
  detectors that model needs feed the prediction.
* "wlasl300" (archived): the Milestone 6 Experiment A hand-only Transformer.
  It needs the WLASL300 metadata, which is no longer in dataset/metadata.

Feature engineering is not reimplemented here: hands and pose go through
src.hand_pose_features.BodyFeatureExtractor and the face mesh is used raw,
exactly as in the offline extraction, so live input and training data share
one definition. Frames where a detector finds nothing stay zero-filled and
are counted; they are never interpolated.

A reported face detection means MediaPipe located a face mesh. This module
does not classify facial expressions; every result carries the status of
the separate facial tasks from src/facial_analysis.py (not available, no
validated classifier). Only if the FER-2013 affect stage is switched on
(facial_affect=True; default config.FACIAL_AFFECT_ENABLED, off - the website
passes config.WEBSITE_FACIAL_AFFECT_ENABLED, on) does src/facial_affect.py
run after the sign prediction and fill in the affect entry.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from src import config, facial_analysis, vocabulary
from src.face_features import FaceLandmarkerModel, landmarks_to_array
from src.hand_pose_features import (
    HAND_FEATURE_COLUMNS,
    POSE_FEATURE_COLUMNS,
    BodyFeatureExtractor,
    HandLandmarkerModel,
    PoseLandmarkerModel,
    is_valid_hand,
    pose_landmarks_to_array,
    split_hands_by_side,
)
from src.models import model_factory

WLASL300_CHECKPOINT = config.WLASL300_HYBRID_OUTPUT_DIR / "exp_a_hand_only_transformer" / "checkpoint.pt"
CUSTOM10_CHECKPOINT = config.CUSTOM10_MODELS_OUTPUT_DIR / config.CUSTOM10_DEFAULT_RUN_NAME / "checkpoint.pt"
# Kept for callers that imported the old name.
DEFAULT_CHECKPOINT = CUSTOM10_CHECKPOINT if config.INFERENCE_PROFILE == "custom10" else WLASL300_CHECKPOINT

PROFILES = ("custom10", "wlasl300")
RAW_FACE_DIM = 478 * 3
_ZERO_POSE = np.zeros((config.NUM_POSE_LANDMARKS, 4), dtype=np.float32)
_ZERO_FACE = np.zeros(RAW_FACE_DIM, dtype=np.float32)
LOW_DETECTION_RATE_THRESHOLD = 0.2


@dataclass
class Prediction:
    gloss: str  # class label as used in training (e.g. "ok")
    confidence: float
    display: str = ""  # human-readable form (e.g. "Okay")

    def __post_init__(self) -> None:
        if not self.display:
            self.display = self.gloss


@dataclass
class InferenceResult:
    predictions: list[Prediction]  # top-k, sorted descending by confidence
    num_frames: int
    hand_detected_frames: int
    hand_detection_rate: float
    extraction_seconds: float
    inference_seconds: float
    total_seconds: float
    processing_fps: float
    warning: str | None = None
    # None = FaceLandmarker was not run for this request.
    face_detected_frames: int | None = None
    face_detection_rate: float | None = None
    both_detected_frames: int | None = None
    modalities_used: tuple[str, ...] = field(default_factory=tuple)  # what the model's prediction is based on
    decode_seconds: float = 0.0  # video decoding; 0 when frames were passed in directly
    # Status of the separate facial tasks (src/facial_analysis.py). Never a
    # label unless that task's classifier has been validated.
    facial_analysis: dict = field(default_factory=facial_analysis.facial_outputs)

    @property
    def top1(self) -> Prediction:
        return self.predictions[0]

    @property
    def end_to_end_seconds(self) -> float:
        """Decode + landmark extraction + model; total_seconds excludes decoding."""
        return self.decode_seconds + self.total_seconds


class VideoInputError(ValueError):
    """The uploaded video itself is unusable (cannot be opened, has no
    frames, or is too long) - a client error, not a server fault."""


class PredictorLoadError(RuntimeError):
    """Raised when the model/checkpoint can't be loaded - distinct from
    per-request inference errors so callers can show a startup-time message
    ("train the model first") rather than a per-video one."""


class SignPredictor:
    """Loads one trained model; call .predict_video() or .predict_frames()
    as many times as needed. Not thread-safe - create one instance per
    process/worker, or serialize calls (app.py holds a lock)."""

    def __init__(
        self,
        checkpoint_path: Path | None = None,
        id_to_label_path: Path | None = None,
        device: str | None = None,
        profile: str | None = None,
        report_face_detection: bool | None = None,
        facial_affect: bool | None = None,
    ) -> None:
        self.profile = profile or config.INFERENCE_PROFILE
        if self.profile not in PROFILES:
            raise PredictorLoadError(f"Unknown inference profile {self.profile!r}; expected one of {PROFILES}")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        if self.profile == "custom10":
            self._load_custom10(checkpoint_path, id_to_label_path)
        else:
            self._load_wlasl300(checkpoint_path, id_to_label_path)

        self.modalities = model_factory.MODE_MODALITIES[self.mode]
        if report_face_detection is None:
            report_face_detection = config.INFERENCE_REPORT_FACE_DETECTION
        self.run_face = "face" in self.modalities or report_face_detection
        self.model.to(self.device).eval()

        # Experimental facial affect (src/facial_affect.py): a separate stage
        # that runs after the sign prediction and never feeds it. A load
        # failure is reported in the affect entry, not raised - the sign
        # model still works.
        if facial_affect is None:
            facial_affect = config.FACIAL_AFFECT_ENABLED
        self.affect_predictor = None
        self.affect_error: str | None = None
        if facial_affect:
            from src.facial_affect import AffectPredictor

            try:
                self.affect_predictor = AffectPredictor(device=self.device)
            except Exception as exc:
                self.affect_error = f"Facial affect is switched on but its model could not be loaded: {exc}"

    # --- loading ----------------------------------------------------------

    def _load_custom10(self, checkpoint_path: Path | None, id_to_label_path: Path | None) -> None:
        checkpoint_path = Path(checkpoint_path or CUSTOM10_CHECKPOINT)
        self.checkpoint_path = checkpoint_path
        config_path = checkpoint_path.parent / "model_config.json"
        if not checkpoint_path.exists() or not config_path.exists():
            raise PredictorLoadError(
                f"Custom10 model not found: {checkpoint_path} (and its model_config.json). Run "
                f"`python scripts/train_custom10.py --mode hand --run-name {config.CUSTOM10_DEFAULT_RUN_NAME} "
                "--class-weighted --augment` first."
            )
        model_config = json.loads(config_path.read_text(encoding="utf-8"))
        self.mode = model_config["mode"]
        self.target_length = int(model_config["target_length"])
        self.id_to_label = (
            json.loads(Path(id_to_label_path).read_text(encoding="utf-8")) if id_to_label_path else model_config["id_to_label"]
        )
        if self.id_to_label != vocabulary.ID_TO_LABEL:
            raise PredictorLoadError(
                f"Label map stored with {checkpoint_path} does not match src/vocabulary.py - the checkpoint was "
                "trained with a different vocabulary; retrain it."
            )
        self.num_classes = len(self.id_to_label)
        self.display_names = vocabulary.DISPLAY_NAMES
        self.model_name = f"Custom 10-sign model - {self.mode.replace('_', ' + ')} ({checkpoint_path.parent.name})"
        self._build_and_load(checkpoint_path, model_config.get("hparams", {}))

    def _load_wlasl300(self, checkpoint_path: Path | None, id_to_label_path: Path | None) -> None:
        checkpoint_path = Path(checkpoint_path or WLASL300_CHECKPOINT)
        self.checkpoint_path = checkpoint_path
        id_to_label_path = Path(id_to_label_path or config.WLASL300_ID_TO_LABEL_PATH)
        if not checkpoint_path.exists():
            raise PredictorLoadError(
                f"Checkpoint not found: {checkpoint_path}. Run "
                "`python scripts/train_wlasl300_single_modality.py --mode hand "
                "--run-name exp_a_hand_only_transformer --class-weighted --dropout 0.4 "
                "--weight-decay 1e-3 --label-smoothing 0.1 --augment` first."
            )
        for required in (id_to_label_path, config.WLASL300_SEQUENCE_STATS_PATH):
            if not required.exists():
                raise PredictorLoadError(
                    f"WLASL300 metadata not found: {required}. The WLASL300 dataset was replaced by the custom "
                    "10-word dataset; restore its metadata from the backup archive to use this profile."
                )
        self.mode = "hand"
        self.id_to_label = json.loads(id_to_label_path.read_text(encoding="utf-8"))
        self.num_classes = len(self.id_to_label)
        self.display_names = {}
        self.target_length = json.loads(config.WLASL300_SEQUENCE_STATS_PATH.read_text(encoding="utf-8"))["target_length"]
        self.model_name = "WLASL300 Hand-only Transformer (Milestone 6 Experiment A)"
        self._build_and_load(checkpoint_path, {"d_model": 96, "nhead": 4, "num_layers": 2, "dropout": 0.4})

    def _build_and_load(self, checkpoint_path: Path, hparams: dict) -> None:
        self.model = model_factory.build_model(
            self.mode, num_classes=self.num_classes, max_len=self.target_length + 1, **hparams
        )
        try:
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
        except Exception as exc:
            raise PredictorLoadError(f"Failed to load checkpoint {checkpoint_path}: {exc}") from exc

    def warm_up(self) -> float:
        """Creates and closes each MediaPipe landmarker this predictor uses,
        once. The first landmarker in a process pays a one-off runtime start-up
        (measured ~0.8 s for HandLandmarker on the development CPU; later
        ones ~20-90 ms), which would otherwise land on the first user request.
        Landmarkers are still created fresh per clip afterwards: VIDEO-mode
        trackers carry state between frames, and sharing one across clips
        would change predictions relative to the offline pipeline.
        Returns the seconds spent."""
        t0 = time.perf_counter()
        models = [HandLandmarkerModel(running_mode="VIDEO")]
        if "pose" in self.modalities:
            models.append(PoseLandmarkerModel(running_mode="VIDEO"))
        if self.run_face:
            models.append(FaceLandmarkerModel(running_mode="VIDEO"))
        for m in models:
            m.close()
        return time.perf_counter() - t0

    # --- feature extraction -------------------------------------------------

    def _extract_features(
        self, frames_bgr: list[np.ndarray], timestamps_ms: list[int] | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Returns ((n_frames, 1598) features in the training layout,
        per-frame hand-detected flags, per-frame face-detected flags or None
        if the face detector was not run). Columns of modalities the loaded
        model does not use are left at zero - the model never reads them."""
        n = len(frames_bgr)
        if timestamps_ms is None or any(b <= a for a, b in zip(timestamps_ms, timestamps_ms[1:])):
            # MediaPipe VIDEO mode needs strictly increasing timestamps.
            timestamps_ms = [int(i * (1000 / config.FPS_DEFAULT)) for i in range(n)]

        use_hand = "hand" in self.modalities or "pose" in self.modalities
        use_pose = "pose" in self.modalities
        face_in_model = "face" in self.modalities

        features = np.zeros((n, config.CUSTOM10_FEATURE_DIM), dtype=np.float32)
        hand_flags = np.zeros(n, dtype=bool)
        face_flags = np.zeros(n, dtype=bool) if self.run_face else None
        extractor = BodyFeatureExtractor(fps=config.FPS_DEFAULT)

        # Hands are always detected: every profile either uses them or
        # reports their detection rate.
        hand_model = HandLandmarkerModel(running_mode="VIDEO")
        pose_model = PoseLandmarkerModel(running_mode="VIDEO") if use_pose else None
        face_model = FaceLandmarkerModel(running_mode="VIDEO") if self.run_face else None
        try:
            for idx, frame in enumerate(frames_bgr):
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ts = timestamps_ms[idx]

                left, right = split_hands_by_side(hand_model.detect(rgb, ts))
                hand_flags[idx] = is_valid_hand(left) or is_valid_hand(right)

                pose = _ZERO_POSE
                if pose_model is not None:
                    pose_result = pose_model.detect(rgb, ts)
                    if pose_result.pose_landmarks:
                        pose = pose_landmarks_to_array(pose_result.pose_landmarks[0])

                if use_hand:
                    row = extractor.extract_from_array(left, right, pose)
                    features[idx, config.CUSTOM10_HAND_SLICE] = [row[col] for col in HAND_FEATURE_COLUMNS]
                    if use_pose:
                        features[idx, config.CUSTOM10_HAND_SLICE.stop :] = [row[col] for col in POSE_FEATURE_COLUMNS]

                if face_model is not None:
                    face_result = face_model.detect(rgb, ts)
                    if face_result.face_landmarks:
                        face_flags[idx] = True
                        if face_in_model:
                            features[idx, config.CUSTOM10_RAW_FACE_SLICE] = landmarks_to_array(
                                face_result.face_landmarks[0]
                            ).reshape(-1)
        finally:
            hand_model.close()
            if pose_model is not None:
                pose_model.close()
            if face_model is not None:
                face_model.close()
        return features, hand_flags, face_flags

    def _pad_or_truncate(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mirrors src/preprocessing/build_multimodal_features.py::pad_or_truncate
        exactly, so live inference sees sequences shaped the same way training did."""
        target = self.target_length
        frames = features.shape[0]
        if frames >= target:
            return features[:target], np.ones(target, dtype=bool)
        padded = np.zeros((target, features.shape[1]), dtype=np.float32)
        padded[:frames] = features
        mask = np.zeros(target, dtype=bool)
        mask[:frames] = True
        return padded, mask

    @torch.no_grad()
    def _predict_from_features(self, features: np.ndarray, top_k: int) -> list[Prediction]:
        padded, mask = self._pad_or_truncate(features)
        x = torch.from_numpy(padded).float().unsqueeze(0).to(self.device)
        m = torch.from_numpy(mask).bool().unsqueeze(0).to(self.device)
        logits = self.model(x, m)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        top_idx = np.argsort(probs)[::-1][:top_k]
        predictions = []
        for i in top_idx:
            label = self.id_to_label[str(i)]
            predictions.append(
                Prediction(gloss=label, confidence=float(probs[i]), display=self.display_names.get(label, label))
            )
        return predictions

    # --- public API ---------------------------------------------------------

    def predict_frames(
        self, frames_bgr: list[np.ndarray], top_k: int = 5, timestamps_ms: list[int] | None = None
    ) -> InferenceResult:
        """frames_bgr: list of OpenCV BGR frames, in temporal order (from a
        video file or a webcam recording buffer). timestamps_ms: optional
        per-frame timestamps; a 30 fps clock is assumed when omitted."""
        if not frames_bgr:
            return InferenceResult(
                predictions=[Prediction(gloss="(none)", confidence=0.0)],
                num_frames=0,
                hand_detected_frames=0,
                hand_detection_rate=0.0,
                extraction_seconds=0.0,
                inference_seconds=0.0,
                total_seconds=0.0,
                processing_fps=0.0,
                warning="No frames captured - nothing to predict.",
                modalities_used=tuple(sorted(self.modalities)),
            )

        t0 = time.perf_counter()
        features, hand_flags, face_flags = self._extract_features(frames_bgr, timestamps_ms)
        t1 = time.perf_counter()
        predictions = self._predict_from_features(features, top_k=top_k)
        t2 = time.perf_counter()

        num_frames = len(frames_bgr)
        hand_frames = int(hand_flags.sum())
        hand_rate = hand_frames / num_frames
        face_frames = int(face_flags.sum()) if face_flags is not None else None
        face_rate = face_frames / num_frames if face_frames is not None else None

        # Warn about every modality the prediction actually depends on.
        warnings = []
        if ("hand" in self.modalities or "pose" in self.modalities) and hand_rate < LOW_DETECTION_RATE_THRESHOLD:
            warnings.append(
                f"Hand detected in only {hand_rate:.0%} of frames - prediction is unreliable. "
                "Check lighting, framing, and that both hands are visible in the frame."
            )
        if "face" in self.modalities and face_rate is not None and face_rate < LOW_DETECTION_RATE_THRESHOLD:
            warnings.append(
                f"Face detected in only {face_rate:.0%} of frames - the facial input to this model is mostly "
                "missing, so the prediction is unreliable."
            )

        total = t2 - t0
        result = InferenceResult(
            predictions=predictions,
            num_frames=num_frames,
            hand_detected_frames=hand_frames,
            hand_detection_rate=hand_rate,
            extraction_seconds=t1 - t0,
            inference_seconds=t2 - t1,
            total_seconds=total,
            processing_fps=(num_frames / total) if total > 0 else 0.0,
            warning=" ".join(warnings) or None,
            face_detected_frames=face_frames,
            face_detection_rate=face_rate,
            both_detected_frames=int((hand_flags & face_flags).sum()) if face_flags is not None else None,
            modalities_used=tuple(sorted(self.modalities)),
        )
        # After the sign result is final; timed separately (not in total_seconds).
        if self.affect_predictor is not None:
            try:
                affect = self.affect_predictor.predict(frames_bgr)
            except Exception as exc:
                affect = facial_analysis.affect_unavailable_output(f"Facial affect failed for this clip: {exc}")
            result.facial_analysis = facial_analysis.facial_outputs(affect=affect)
        elif self.affect_error is not None:
            result.facial_analysis = facial_analysis.facial_outputs(affect=facial_analysis.affect_unavailable_output(self.affect_error))
        return result

    def predict_video(self, video_path: Path, top_k: int = 5, max_frames: int | None = None) -> InferenceResult:
        """Raises VideoInputError when the file cannot be decoded, has no
        frames, or has more than max_frames frames (decoding stops there, so
        an over-long upload does not fill memory)."""
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        t0 = time.perf_counter()
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise VideoInputError(f"Could not open video: {video_path.name} (unsupported codec or corrupted file?)")

        frames: list[np.ndarray] = []
        timestamps: list[int] = []
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                if max_frames is not None and len(frames) >= max_frames:
                    raise VideoInputError(
                        f"Video is longer than {max_frames} frames (about {max_frames / config.FPS_DEFAULT:.0f} s at "
                        f"{config.FPS_DEFAULT} fps) - record a single sign."
                    )
                frames.append(frame)
                # Same clock the offline extraction stage uses.
                timestamps.append(int(capture.get(cv2.CAP_PROP_POS_MSEC)))
        finally:
            capture.release()

        if not frames:
            raise VideoInputError(f"No frames could be read from {video_path.name} (empty or corrupted file?)")
        decode_seconds = time.perf_counter() - t0

        result = self.predict_frames(frames, top_k=top_k, timestamps_ms=timestamps)
        result.decode_seconds = decode_seconds
        return result

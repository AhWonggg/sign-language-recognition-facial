"""Milestone 7: production inference pipeline for the selected model
(Hand-only Transformer, Milestone 6 Experiment A - 27.33% test accuracy,
the best-performing model of the full ablation in
docs/final_experiment_report.md, chosen over the earlier face+hand
"joint fusion" model per that report's Section 9/11).

Video (file or a list of captured frames) -> MediaPipe hand landmark
extraction -> engineered hand features -> pad/truncate -> Transformer
forward pass -> top-k gloss predictions. Deliberately reuses the exact
feature-engineering code already validated against the training pipeline
(src.hand_pose_features.BodyFeatureExtractor, HAND_FEATURE_COLUMNS) rather
than reimplementing it, so live predictions use the same 132-dim feature
definition the model was trained on - no face or pose extraction is run at
all, since the selected model doesn't use either.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from src import config
from src.hand_pose_features import (
    HAND_FEATURE_COLUMNS,
    BodyFeatureExtractor,
    HandLandmarkerModel,
    is_valid_hand,
    split_hands_by_side,
)
from src.models.fusion_variants import SingleBranchTransformerSLRModel

DEFAULT_CHECKPOINT = config.WLASL300_HYBRID_OUTPUT_DIR / "exp_a_hand_only_transformer" / "checkpoint.pt"
HAND_FEATURE_DIM = 132
_ZERO_POSE = np.zeros((config.NUM_POSE_LANDMARKS, 4), dtype=np.float32)
LOW_DETECTION_RATE_THRESHOLD = 0.2


@dataclass
class Prediction:
    gloss: str
    confidence: float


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

    @property
    def top1(self) -> Prediction:
        return self.predictions[0]


class PredictorLoadError(RuntimeError):
    """Raised when the model/checkpoint can't be loaded - distinct from
    per-request inference errors so callers can show a startup-time message
    ("train the model first") rather than a per-video one."""


class SignPredictor:
    """Loads the Hand-only Transformer once; call .predict_video() or
    .predict_frames() as many times as needed. Not thread-safe - create one
    instance per process/worker."""

    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_CHECKPOINT,
        id_to_label_path: Path = config.WLASL300_ID_TO_LABEL_PATH,
        device: str | None = None,
    ) -> None:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise PredictorLoadError(
                f"Checkpoint not found: {checkpoint_path}. Run "
                "`python scripts/train_wlasl300_single_modality.py --mode hand "
                "--run-name exp_a_hand_only_transformer --class-weighted --dropout 0.4 "
                "--weight-decay 1e-3 --label-smoothing 0.1 --augment` first."
            )
        if not id_to_label_path.exists():
            raise PredictorLoadError(f"Label map not found: {id_to_label_path}")

        self.id_to_label: dict[str, str] = json.loads(id_to_label_path.read_text(encoding="utf-8"))
        self.num_classes = len(self.id_to_label)
        self.target_length = json.loads(
            config.WLASL300_SEQUENCE_STATS_PATH.read_text(encoding="utf-8")
        )["target_length"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.model = SingleBranchTransformerSLRModel(
            input_dim=HAND_FEATURE_DIM,
            d_model=96,
            nhead=4,
            num_layers=2,
            dropout=0.4,
            num_classes=self.num_classes,
            input_slice=None,
            normalize_face=False,
            max_len=self.target_length + 1,
        )
        try:
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
        except Exception as exc:
            raise PredictorLoadError(f"Failed to load checkpoint {checkpoint_path}: {exc}") from exc
        self.model.to(self.device).eval()

    def _extract_hand_features(self, frames_bgr: list[np.ndarray]) -> tuple[np.ndarray, int]:
        """Returns ((n_frames, 132) engineered hand features, count of
        frames with at least one hand detected)."""
        rows = []
        detected_count = 0
        extractor = BodyFeatureExtractor(fps=config.FPS_DEFAULT)
        with HandLandmarkerModel(running_mode="VIDEO") as hand_model:
            for idx, frame in enumerate(frames_bgr):
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp_ms = int(idx * (1000 / config.FPS_DEFAULT))
                result = hand_model.detect(rgb, timestamp_ms)
                left, right = split_hands_by_side(result)
                if is_valid_hand(left) or is_valid_hand(right):
                    detected_count += 1
                row = extractor.extract_from_array(left, right, _ZERO_POSE)
                rows.append([row[col] for col in HAND_FEATURE_COLUMNS])
        features = np.array(rows, dtype=np.float32) if rows else np.zeros((0, HAND_FEATURE_DIM), dtype=np.float32)
        return features, detected_count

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
        return [Prediction(gloss=self.id_to_label[str(i)], confidence=float(probs[i])) for i in top_idx]

    def predict_frames(self, frames_bgr: list[np.ndarray], top_k: int = 5) -> InferenceResult:
        """frames_bgr: list of OpenCV BGR frames, in temporal order (from a
        video file or a webcam recording buffer)."""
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
            )

        t0 = time.perf_counter()
        features, detected = self._extract_hand_features(frames_bgr)
        t1 = time.perf_counter()
        predictions = self._predict_from_features(features, top_k=top_k)
        t2 = time.perf_counter()

        num_frames = len(frames_bgr)
        detection_rate = detected / num_frames
        warning = None
        if detection_rate < LOW_DETECTION_RATE_THRESHOLD:
            warning = (
                f"Hand detected in only {detection_rate:.0%} of frames - prediction is unreliable. "
                "Check lighting, framing, and that both hands are visible in the frame."
            )

        total = t2 - t0
        return InferenceResult(
            predictions=predictions,
            num_frames=num_frames,
            hand_detected_frames=detected,
            hand_detection_rate=detection_rate,
            extraction_seconds=t1 - t0,
            inference_seconds=t2 - t1,
            total_seconds=total,
            processing_fps=(num_frames / total) if total > 0 else 0.0,
            warning=warning,
        )

    def predict_video(self, video_path: Path, top_k: int = 5) -> InferenceResult:
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {video_path} (unsupported codec or corrupted file?)")

        frames: list[np.ndarray] = []
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                frames.append(frame)
        finally:
            capture.release()

        if not frames:
            raise RuntimeError(f"No frames could be read from {video_path} (empty or corrupted file?)")

        return self.predict_frames(frames, top_k=top_k)

"""Experimental facial-affect stage: the FER-2013 pilot model
(docs/fer2013_results.md) applied to a sign clip. On in the website
(config.WEBSITE_FACIAL_AFFECT_ENABLED), where src/interpretation.py pairs
its label with the sign; off by default for SignPredictor elsewhere
(config.FACIAL_AFFECT_ENABLED). SLR_FACIAL_AFFECT=0/1 sets both.

Kept apart from sign prediction: it has its own FaceLandmarker (IMAGE mode,
stateless between frames), runs only after the sign result exists, and its
output goes only into the `facial_analysis` part of the result. The sign
model never sees it.

Per clip: up to FACIAL_AFFECT_MAX_FRAMES frames sampled uniformly -> face
mesh -> square crop around the mesh's bounding box -> greyscale 48x48 (the
FER-2013 format) -> class probabilities, averaged over the frames where a
face was found.

Not validated on signers: FER-2013 is posed/web photos of non-signers, and
grammatical brow movements (yes/no question raise, wh-question furrow) look
like surprise/anger to it. It stays `validated: False`.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src import config, facial_analysis, fer_affect, fer_labels
from src.face_features import FaceLandmarkerModel


class AffectLoadError(RuntimeError):
    pass


def crop_face(frame_bgr: np.ndarray, landmarks_xy: np.ndarray, margin: float = config.FACIAL_AFFECT_CROP_MARGIN) -> np.ndarray:
    """(48, 48) uint8 greyscale crop of the face. landmarks_xy: (N, 2)
    normalized [0, 1] face-mesh x/y. The square is centred on the mesh's
    bounding box; parts outside the frame are filled by edge replication."""
    h, w = frame_bgr.shape[:2]
    xs, ys = landmarks_xy[:, 0] * w, landmarks_xy[:, 1] * h
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) * margin / 2
    x0, y0, x1, y1 = (int(round(v)) for v in (cx - half, cy - half, cx + half, cy + half))
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError("face box too small")
    grey = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        grey = cv2.copyMakeBorder(grey, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    size = fer_affect.SOURCE_SIZE
    return cv2.resize(grey[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)


class AffectPredictor:
    """Loads the checkpoint selected by scripts/evaluate_fer2013.py. Not
    thread-safe (one FaceLandmarker); app.py serializes predictions."""

    def __init__(
        self, selection_path: Path = config.FACIAL_AFFECT_SELECTION_PATH, max_frames: int = config.FACIAL_AFFECT_MAX_FRAMES,
        device: str | torch.device = "cpu",
    ) -> None:
        if not selection_path.exists():
            raise AffectLoadError(f"{selection_path} not found - run scripts/evaluate_fer2013.py select.")
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        checkpoint = config.PROJECT_ROOT / selection["selected_checkpoint"]
        if not checkpoint.exists():
            raise AffectLoadError(f"Affect checkpoint {checkpoint} not found (checkpoints are git-ignored; unpack fer2013_runs.zip).")
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != selection["selected_checkpoint_sha256"]:
            raise AffectLoadError(f"{checkpoint} does not match the checkpoint recorded in {selection_path.name}.")
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if tuple(ckpt["label_names"]) != fer_labels.AFFECT_LABELS:
            raise AffectLoadError(f"Checkpoint labels {ckpt['label_names']} != src/fer_labels.py")
        self.arch = ckpt["arch"]
        self.model = fer_affect.build_model(self.arch, fer_labels.NUM_CLASSES)
        self.model.load_state_dict(ckpt["model"])
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        # Seconds of the last predict(), split into face mesh + crop and the
        # classifier forward (incl. host<->device copies); for the benchmark.
        self.last_timing: dict[str, float] = {}
        self.max_frames = max_frames
        self.checkpoint_path = checkpoint
        self.checkpoint_sha256 = selection["selected_checkpoint_sha256"]  # verified above
        self.model_name = f"FER-2013 {self.arch} (seed {selection['selected_seed']})"
        self._face = FaceLandmarkerModel(running_mode="IMAGE")

    def close(self) -> None:
        self._face.close()

    @torch.no_grad()
    def predict(self, frames_bgr: list[np.ndarray]) -> dict:
        """The `affect` entry of a result's facial_analysis for one clip."""
        t0 = time.perf_counter()
        idx = np.unique(np.linspace(0, len(frames_bgr) - 1, min(self.max_frames, len(frames_bgr))).round().astype(int))
        crops = []
        for i in idx:
            frame = frames_bgr[i]
            result = self._face.detect(np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            if result.face_landmarks:
                xy = np.array([(p.x, p.y) for p in result.face_landmarks[0]], dtype=np.float32)
                try:
                    crops.append(crop_face(frame, xy))
                except ValueError:
                    pass
        t1 = time.perf_counter()
        scores = None
        if crops:
            x = fer_affect.to_model_input(fer_affect.to_unit_float(torch.from_numpy(np.stack(crops))), self.arch).to(self.device)
            probs = torch.softmax(self.model(x), dim=1).mean(dim=0).cpu().numpy()  # .cpu() waits for the GPU
            scores = {name: float(p) for name, p in zip(fer_labels.AFFECT_LABELS, probs)}
        self.last_timing = {"face_s": t1 - t0, "model_s": time.perf_counter() - t1}
        return facial_analysis.experimental_affect_output(
            scores=scores, frames_sampled=len(idx), frames_with_face=len(crops),
            model_name=self.model_name, seconds=time.perf_counter() - t0,
        )

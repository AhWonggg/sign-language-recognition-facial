"""Milestone 7: Flask demonstration interface for the production sign
recognition pipeline (src/inference.py, Hand-only Transformer).

Upload a short video of a single WLASL-style sign -> top-5 gloss
predictions with confidence, processing FPS, and a running prediction
history for the current server session (in-memory, not persisted - a demo
convenience, not a database).

Usage:
    python app.py
    (then open http://127.0.0.1:5000 in a browser)
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

from flask import Flask, redirect, render_template, request, url_for

from src import config
from src.inference import PredictorLoadError, SignPredictor

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

UPLOAD_DIR = config.OUTPUTS_DIR / "uploads"
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100 MB
MAX_HISTORY = 20

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# Loaded once at process start - avoids reloading the checkpoint per request.
# If the checkpoint is missing, the app still starts so the error page can
# explain what to run first, instead of crashing on import.
_predictor: SignPredictor | None = None
_predictor_error: str | None = None
try:
    _predictor = SignPredictor()
except PredictorLoadError as exc:
    _predictor_error = str(exc)
    logger.error("Failed to load SignPredictor: %s", exc)

_history: list[dict] = []  # most-recent-first, capped at MAX_HISTORY


def _allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template(
        "index.html",
        history=_history,
        predictor_error=_predictor_error,
        model_name="Hand-only Transformer (Milestone 6 Experiment A)",
    )


@app.route("/predict", methods=["POST"])
def predict():
    if _predictor is None:
        return render_template(
            "index.html", history=_history, predictor_error=_predictor_error, error="Model is not loaded."
        )

    file = request.files.get("video")
    if file is None or file.filename == "":
        return render_template(
            "index.html", history=_history, predictor_error=_predictor_error, error="No video file selected."
        )
    if not _allowed_file(file.filename):
        return render_template(
            "index.html",
            history=_history,
            predictor_error=_predictor_error,
            error=f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    temp_name = f"{uuid.uuid4().hex}{Path(file.filename).suffix.lower()}"
    temp_path = UPLOAD_DIR / temp_name
    file.save(temp_path)

    try:
        result = _predictor.predict_video(temp_path)
    except Exception as exc:
        logger.exception("Inference failed for %s", file.filename)
        return render_template(
            "index.html",
            history=_history,
            predictor_error=_predictor_error,
            error=f"Inference failed: {exc}",
        )
    finally:
        temp_path.unlink(missing_ok=True)

    entry = {
        "source_name": file.filename,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "top1_gloss": result.top1.gloss,
        "top1_confidence": result.top1.confidence,
        "predictions": [(p.gloss, p.confidence) for p in result.predictions],
        "num_frames": result.num_frames,
        "hand_detection_rate": result.hand_detection_rate,
        "processing_fps": result.processing_fps,
        "total_seconds": result.total_seconds,
        "warning": result.warning,
    }
    _history.insert(0, entry)
    del _history[MAX_HISTORY:]

    return render_template(
        "index.html", history=_history, predictor_error=_predictor_error, result=entry
    )


@app.route("/clear-history", methods=["POST"])
def clear_history():
    _history.clear()
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

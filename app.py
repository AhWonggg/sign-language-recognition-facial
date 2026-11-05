"""Flask record/upload -> process -> predict website: the multimodal
sign-interpretation prototype. Two independent models:

* sign: the hand-only sign model selected by config.INFERENCE_PROFILE
  (custom 10-sign hand_only_transformer, src/inference.py);
* facial expression: the FER-2013 affect model (src/facial_affect.py), on
  unless SLR_FACIAL_AFFECT=0 (config.WEBSITE_FACIAL_AFFECT_ENABLED). It has
  not been validated on signing and is marked so.

Record a sign in the browser (MediaRecorder, webcam) or upload a short video
of a single sign -> the plain-paired interpretation ("REALLY · Facial
expression: Surprise", src/interpretation.py), ranked predictions for the
ten signs with scores, hand/face detection rates, a per-stage timing
breakdown, and the facial panel (expression scores; the question marker is
shown as not available - no classifier).

Routes:
    GET  /                 page
    POST /predict          form upload, renders the page (original route)
    POST /clear-history    clears the in-memory history
    POST /api/predict      same pipeline, JSON response (used by the recorder)
    GET  /api/health       model status, JSON
    GET  /dashboard/       Capstone dashboard (static; uses /api/predict)

Privacy: each upload is written to a fresh OS temporary directory that is
removed when the request finishes, success or failure. Nothing is uploaded
to an external service. The prediction history lives in memory for the
current server process only. Runs on 127.0.0.1; this is a local prototype
and processes one recorded clip at a time - it is not continuous real-time
interpretation.

Usage:
    python app.py
    (then open http://127.0.0.1:5000 in a browser)
"""

from __future__ import annotations

import functools
import hashlib
import logging
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

from flask import Flask, jsonify, redirect, render_template, request, send_from_directory, url_for
from werkzeug.exceptions import RequestEntityTooLarge

from src import config, facial_analysis, interpretation
from src.inference import PredictorLoadError, SignPredictor, VideoInputError

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100 MB
MAX_FRAMES = 450  # ~15 s at 30 fps; one isolated sign is a few seconds
MAX_HISTORY = 20
TOP_K = 5
UPLOAD_PREFIX = "slr_upload_"
# Below this top-1 score the clip is reported as "no sign result" and the
# user is asked to record/upload again. Confirmed project threshold: 0.55.
# On the 126 saved test predictions (hand_only_transformer/
# pipeline_eval_test.csv) it rejects 10 clips - 8 errors, 2 correct - and
# raises accuracy on accepted clips from 86.5% to 92.2%. It does not catch
# confident errors or every out-of-vocabulary sign.
MIN_CONFIDENCE = 0.55
# Static Capstone dashboard (dashboard/index.html + css/js/assets). It calls
# POST /api/predict for the Test Yourself tab; everything else is static.
DASHBOARD_DIR = Path(__file__).resolve().parent / "dashboard"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# Loaded once at process start - avoids reloading the checkpoint per request.
# If the checkpoint is missing, the app still starts so the error page can
# explain what to run first, instead of crashing on import.
_predictor: SignPredictor | None = None
_predictor_error: str | None = None
try:
    _predictor = SignPredictor(facial_affect=config.WEBSITE_FACIAL_AFFECT_ENABLED)
    logger.info("MediaPipe warm-up took %.2fs", _predictor.warm_up())
except PredictorLoadError as exc:
    _predictor_error = str(exc)
    logger.error("Failed to load SignPredictor: %s", exc)

# Flask's development server handles requests in threads, and SignPredictor
# is not thread-safe, so predictions run one at a time. Concurrent uploads
# wait rather than share model state.
_predict_lock = threading.Lock()

_history: list[dict] = []  # most-recent-first, capped at MAX_HISTORY


class UploadError(Exception):
    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


def _allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def _run_prediction(file) -> dict:
    """Validates one uploaded file, predicts in a temporary directory that is
    always removed, and returns the result entry. Raises UploadError with
    the HTTP status to use."""
    if _predictor is None:
        raise UploadError(f"Model is not loaded. {_predictor_error or ''}".strip(), 503)
    if file is None or file.filename == "":
        raise UploadError("No video file selected.", 400)
    if not _allowed_file(file.filename):
        raise UploadError(f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}", 415)

    t_request = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=UPLOAD_PREFIX) as tmp:
        # The client's filename is never used as a path - only its extension.
        temp_path = Path(tmp) / f"{uuid.uuid4().hex}{Path(file.filename).suffix.lower()}"
        file.save(temp_path)
        if temp_path.stat().st_size == 0:
            raise UploadError("The uploaded file is empty.", 400)
        try:
            with _predict_lock:
                result = _predictor.predict_video(temp_path, top_k=TOP_K, max_frames=MAX_FRAMES)
        except VideoInputError as exc:
            raise UploadError(str(exc), 422) from exc
        except Exception as exc:
            logger.exception("Inference failed for an uploaded %s file", temp_path.suffix)
            raise UploadError(f"Prediction failed: {exc}", 500) from exc
    request_seconds = time.perf_counter() - t_request

    timings = {
        "decode_seconds": result.decode_seconds,
        "landmark_extraction_seconds": result.extraction_seconds,
        "model_seconds": result.inference_seconds,
        "pipeline_seconds": result.end_to_end_seconds,
        "request_seconds": request_seconds,  # incl. saving the upload
    }
    if "seconds" in result.facial_analysis["affect"]:  # experimental affect stage ran (after the sign pipeline)
        timings["facial_affect_seconds"] = result.facial_analysis["affect"]["seconds"]
    accepted = result.top1.confidence >= MIN_CONFIDENCE

    return {
        "source_name": file.filename,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "top1_gloss": result.top1.display,
        "top1_label": result.top1.gloss,
        "top1_confidence": result.top1.confidence,
        # top1_* stay the raw model output; accepted says whether to show it as the answer.
        "accepted": accepted,
        "min_confidence": MIN_CONFIDENCE,
        "interpretation": interpretation.combine(result.top1.display, accepted, result.facial_analysis["affect"]),
        "predictions": [(p.display, p.confidence) for p in result.predictions],
        "num_frames": result.num_frames,
        "hand_detection_rate": result.hand_detection_rate,
        "face_detection_rate": result.face_detection_rate,
        "modalities_used": " + ".join(result.modalities_used),
        "processing_fps": result.processing_fps,
        "total_seconds": result.total_seconds,
        "timings": timings,
        "warning": result.warning,
        "facial_analysis": result.facial_analysis,
    }


def _record(entry: dict) -> None:
    _history.insert(0, entry)
    del _history[MAX_HISTORY:]


def _page(status: int = 200, **kwargs):
    return (
        render_template(
            "index.html",
            history=_history,
            predictor_error=_predictor_error,
            facial_tasks=facial_analysis.facial_outputs(),
            max_frames=MAX_FRAMES,
            **kwargs,
        ),
        status,
    )


@app.context_processor
def _model_context() -> dict:
    affect = getattr(_predictor, "affect_predictor", None)
    return {
        "model_name": _predictor.model_name if _predictor else "(no model loaded)",
        "expression_model_name": f"{affect.model_name}, not validated on signing" if affect else "off",
    }


@app.after_request
def _security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    # Camera only for this page itself; nothing else is requested.
    response.headers.setdefault("Permissions-Policy", "camera=(self), microphone=(), geolocation=()")
    return response


@app.errorhandler(RequestEntityTooLarge)
def _too_large(_exc):
    message = f"File is larger than {MAX_CONTENT_LENGTH // (1024 * 1024)} MB."
    if request.path.startswith("/api/"):
        return jsonify({"ok": False, "error": message}), 413
    return _page(413, error=message)


@app.route("/")
def index():
    return _page()


@app.route("/dashboard/")
@app.route("/dashboard/<path:filename>")
def dashboard(filename: str = "index.html"):
    """The Capstone dashboard. /dashboard redirects here (trailing slash) so
    the page's relative css/js/assets paths resolve under /dashboard/.
    send_from_directory refuses paths outside DASHBOARD_DIR."""
    return send_from_directory(DASHBOARD_DIR, filename)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        entry = _run_prediction(request.files.get("video"))
    except UploadError as exc:
        return _page(exc.status, error=str(exc))
    _record(entry)
    return _page(result=entry)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        entry = _run_prediction(request.files.get("video"))
    except UploadError as exc:
        return jsonify({"ok": False, "error": str(exc)}), exc.status
    _record(entry)
    return jsonify({"ok": True, **entry, "predictions": [{"label": g, "confidence": c} for g, c in entry["predictions"]]})


@app.route("/api/health")
def api_health():
    return jsonify(
        {
            "model_loaded": _predictor is not None,
            "model_name": _predictor.model_name if _predictor else None,
            "profile": config.INFERENCE_PROFILE,
            "error": _predictor_error,
            "facial_analysis": facial_analysis.facial_outputs(),
            "configuration": _configuration(),
        }
    ), (200 if _predictor is not None else 503)


@functools.lru_cache(maxsize=None)
def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _relative(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return Path(path).resolve().relative_to(config.PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


@functools.lru_cache(maxsize=1)
def _git_state() -> dict:
    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", *args], cwd=config.PROJECT_ROOT, capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": None if status is None else bool(status)}


def _configuration() -> dict:
    """What the website is running, so a consistency check can compare it
    with the files the offline pipeline uses (scripts/check_web_parity.py)."""
    p = _predictor
    sign_ckpt = getattr(p, "checkpoint_path", None)
    affect = getattr(p, "affect_predictor", None)
    labels = getattr(p, "id_to_label", None)
    return {
        "sign_model": {
            "checkpoint": _relative(sign_ckpt),
            "sha256": _sha256(Path(sign_ckpt)) if sign_ckpt else None,
            "mode": getattr(p, "mode", None),
            "target_length": getattr(p, "target_length", None),
            "labels": [labels[str(i)] for i in range(len(labels))] if labels else None,
        },
        "facial_expression_model": {
            "enabled": affect is not None,
            "model": getattr(affect, "model_name", None),
            "checkpoint": _relative(getattr(affect, "checkpoint_path", None)),
            "sha256": getattr(affect, "checkpoint_sha256", None),
            "error": getattr(p, "affect_error", None),
        },
        "min_confidence": MIN_CONFIDENCE,
        "top_k": TOP_K,
        "max_frames": MAX_FRAMES,
        "git": _git_state(),
    }


@app.route("/clear-history", methods=["POST"])
def clear_history():
    _history.clear()
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

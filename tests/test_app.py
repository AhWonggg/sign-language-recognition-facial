"""Flask prototype (app.py): routes, input validation, error codes,
temporary-file cleanup, JSON responses, and the facial-task status; plus
inference-side ranking, padding/masking and video-input errors.

Route tests swap in a fake predictor so they run in milliseconds and can
observe the temporary upload; one test runs the real model end to end on a
real clip. Nothing is written outside the OS temp dir / pytest tmp_path.
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

import app as app_module
from src import config, custom10, facial_analysis, vocabulary
from src.inference import InferenceResult, Prediction, SignPredictor, VideoInputError


class FakePredictor:
    model_name = "fake"

    def __init__(self, error: Exception | None = None, top1_confidence: float = app_module.MIN_CONFIDENCE, affect: dict | None = None) -> None:
        self.error = error
        self.top1_confidence = top1_confidence
        self.affect = affect  # an experimental affect entry, as SignPredictor gives with SLR_FACIAL_AFFECT=1
        self.seen_paths: list[Path] = []

    def predict_video(self, path: Path, top_k: int = 5, max_frames: int | None = None) -> InferenceResult:
        path = Path(path)
        self.seen_paths.append(path)
        assert path.exists(), "upload must exist while it is processed"
        assert path.parent.name.startswith(app_module.UPLOAD_PREFIX)
        assert Path(tempfile.gettempdir()) in path.parents, "uploads must go to the OS temp dir, not the repo"
        if self.error:
            raise self.error
        labels = list(vocabulary.TARGET_WORDS)[:top_k]
        confs = np.linspace(self.top1_confidence, 0.05, top_k)
        result = InferenceResult(
            predictions=[Prediction(g, float(c), vocabulary.display_name(g)) for g, c in zip(labels, confs)],
            num_frames=40, hand_detected_frames=30, hand_detection_rate=0.75,
            extraction_seconds=0.5, inference_seconds=0.01, total_seconds=0.51, processing_fps=78.0,
            face_detected_frames=40, face_detection_rate=1.0, both_detected_frames=30,
            modalities_used=("hand",), decode_seconds=0.05,
        )
        if self.affect is not None:
            result.facial_analysis = facial_analysis.facial_outputs(affect=self.affect)
        return result


@pytest.fixture
def client(monkeypatch):
    fake = FakePredictor()
    monkeypatch.setattr(app_module, "_predictor", fake)
    monkeypatch.setattr(app_module, "_predictor_error", None)
    app_module._history.clear()
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as c:
        c.fake = fake
        yield c
    app_module._history.clear()


def _upload(name: str = "clip.mp4", data: bytes = b"not really a video") -> dict:
    return {"video": (io.BytesIO(data), name)}


def _assert_cleaned(fake: FakePredictor) -> None:
    assert fake.seen_paths, "predictor was not called"
    for p in fake.seen_paths:
        assert not p.exists() and not p.parent.exists(), f"temporary upload left behind: {p}"


def test_index_renders_and_shows_facial_tasks_as_not_available(client) -> None:
    res = client.get("/")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "Facial expression (affect)" in html and "Question marker" in html and "not available" in html
    assert res.headers["X-Content-Type-Options"] == "nosniff"


def test_dashboard_is_served_with_its_assets_and_refuses_paths_outside_it(client) -> None:
    assert client.get("/dashboard").status_code in (301, 308)  # -> /dashboard/ so relative paths resolve
    page = client.get("/dashboard/")
    assert page.status_code == 200 and "Interpret ASL with facial expression" in page.get_data(as_text=True)
    for path in ("js/api.js", "css/dashboard.css", "assets/user.png", "vendor/chart.umd.min.js"):
        assert client.get(f"/dashboard/{path}").status_code == 200, path
    assert client.get("/dashboard/../app.py").status_code == 404
    assert client.get("/dashboard/%2e%2e/app.py").status_code == 404


def test_api_predict_returns_ranked_predictions_timings_and_cleans_up(client) -> None:
    res = client.post("/api/predict", data=_upload(), content_type="multipart/form-data")
    assert res.status_code == 200
    body = res.get_json()
    assert body["ok"] is True
    confs = [p["confidence"] for p in body["predictions"]]
    assert confs == sorted(confs, reverse=True) and len(confs) == app_module.TOP_K
    assert body["top1_gloss"] == body["predictions"][0]["label"] == "Sorry"
    assert set(body["timings"]) >= {"decode_seconds", "landmark_extraction_seconds", "model_seconds", "pipeline_seconds"}
    assert body["timings"]["pipeline_seconds"] == pytest.approx(0.56)
    for task in ("affect", "question"):
        assert body["facial_analysis"][task]["status"] == "not_available"
        assert body["facial_analysis"][task]["prediction"] is None
        assert body["facial_analysis"][task]["validated"] is False
    _assert_cleaned(client.fake)
    assert len(app_module._history) == 1
    assert "facial_affect_seconds" not in body["timings"]


def _experimental_affect(scores: dict | None) -> dict:
    return facial_analysis.experimental_affect_output(scores=scores, frames_sampled=16, frames_with_face=16 if scores else 0, model_name="FER-2013 test", seconds=0.2)


def test_experimental_affect_is_shown_apart_and_marked_not_validated(client) -> None:
    client.fake.affect = _experimental_affect({"angry": 0.1, "happy": 0.6, "neutral": 0.2, "sad": 0.05, "surprise": 0.05})
    body = client.post("/api/predict", data=_upload(), content_type="multipart/form-data").get_json()
    affect = body["facial_analysis"]["affect"]
    assert affect["status"] == "experimental" and affect["prediction"] == "happy" and affect["validated"] is False
    assert body["facial_analysis"]["question"]["status"] == "not_available"
    assert body["top1_gloss"] == "Sorry" and body["timings"]["facial_affect_seconds"] == pytest.approx(0.2)

    html = client.post("/predict", data=_upload(), content_type="multipart/form-data").get_data(as_text=True)
    assert '<span class="badge">experimental</span>' in html and "<strong>happy</strong>" in html
    assert "not been validated on signing" in html and "Facial expression model - separate stage" in html


def test_experimental_affect_without_a_face_gives_no_label(client) -> None:
    client.fake.affect = _experimental_affect(None)
    html = client.post("/predict", data=_upload(), content_type="multipart/form-data").get_data(as_text=True)
    assert "no face found in 16 sampled frames" in html


_HAPPY = {"angry": 0.1, "happy": 0.6, "neutral": 0.2, "sad": 0.05, "surprise": 0.05}


def test_interpretation_pairs_sign_and_expression_plainly(client) -> None:
    client.fake.affect = _experimental_affect(_HAPPY)
    body = client.post("/api/predict", data=_upload(), content_type="multipart/form-data").get_json()
    assert body["interpretation"] == {
        "status": "sign_and_expression", "sign": "Sorry", "expression": "happy",
        "expression_status": "detected", "text": "SORRY · Facial expression: Happy",
    }
    html = client.post("/predict", data=_upload(), content_type="multipart/form-data").get_data(as_text=True)
    assert "<strong>SORRY · Facial expression: Happy</strong>" in html
    # Plain pairing only: the history shows the same text, and no contextual reading is added.
    assert html.count("SORRY · Facial expression: Happy") == 2 + 1  # card + history rows of both requests


@pytest.mark.parametrize("affect, text, status", [
    (None, "SORRY · Facial expression: not available", "unavailable"),  # stage off / not loaded
    ("no_face", "SORRY · Facial expression: no face detected", "no_face"),
])
def test_interpretation_without_an_expression_still_gives_the_sign(client, affect, text, status) -> None:
    client.fake.affect = _experimental_affect(None) if affect == "no_face" else None
    body = client.post("/api/predict", data=_upload(), content_type="multipart/form-data").get_json()
    assert body["interpretation"]["status"] == "sign_only" and body["interpretation"]["text"] == text
    assert body["interpretation"]["expression_status"] == status


def test_rejected_sign_gives_no_interpretation_but_keeps_the_expression(client) -> None:
    client.fake.top1_confidence = app_module.MIN_CONFIDENCE - 0.01
    client.fake.affect = _experimental_affect(_HAPPY)
    body = client.post("/api/predict", data=_upload(), content_type="multipart/form-data").get_json()
    assert body["accepted"] is False
    assert body["interpretation"]["status"] == "no_sign_result" and body["interpretation"]["text"] is None
    assert body["interpretation"]["expression"] == "happy"  # still reported, shown in the facial panel
    html = client.post("/predict", data=_upload(), content_type="multipart/form-data").get_data(as_text=True)
    assert "<strong>No sign result</strong>" in html and "Facial expression: Happy" not in html


def test_health_reports_the_configuration_for_consistency_checks(client) -> None:
    conf = client.get("/api/health").get_json()["configuration"]
    assert conf["min_confidence"] == app_module.MIN_CONFIDENCE == 0.55
    assert conf["top_k"] == app_module.TOP_K and conf["max_frames"] == app_module.MAX_FRAMES
    assert set(conf["sign_model"]) == {"checkpoint", "sha256", "mode", "target_length", "labels"}
    assert conf["facial_expression_model"]["enabled"] is False  # the fake predictor has no affect model
    assert set(conf["git"]) == {"commit", "uncommitted_changes"}


def test_website_runs_the_facial_expression_model_by_default() -> None:
    # Unless SLR_FACIAL_AFFECT is set, the website is multimodal and offline code stays sign-only.
    import os

    if "SLR_FACIAL_AFFECT" not in os.environ:
        assert config.WEBSITE_FACIAL_AFFECT_ENABLED is True and config.FACIAL_AFFECT_ENABLED is False


def test_form_predict_renders_result_page(client) -> None:
    res = client.post("/predict", data=_upload(), content_type="multipart/form-data")
    assert res.status_code == 200
    assert "Sign prediction: Sorry" in res.get_data(as_text=True)
    _assert_cleaned(client.fake)


@pytest.mark.parametrize("conf, accepted", [(app_module.MIN_CONFIDENCE, True), (app_module.MIN_CONFIDENCE - 0.01, False)])
def test_low_confidence_is_reported_as_no_sign_result(client, conf, accepted) -> None:
    client.fake.top1_confidence = conf
    body = client.post("/api/predict", data=_upload(), content_type="multipart/form-data").get_json()
    assert body["accepted"] is accepted and body["min_confidence"] == app_module.MIN_CONFIDENCE
    # The raw top-1 stays in the response for analysis either way.
    assert body["top1_gloss"] == "Sorry" and body["top1_confidence"] == pytest.approx(conf)

    html = client.post("/predict", data=_upload(), content_type="multipart/form-data").get_data(as_text=True)
    assert ("Sign prediction: no sign result" in html) is not accepted
    assert ("record or upload the sign again" in html) is not accepted
    assert ("Sign prediction: Sorry" in html) is accepted


@pytest.mark.parametrize(
    "make_data, status",
    [
        (dict, 400),  # no file field
        (lambda: _upload(name=""), 400),  # empty filename
        (lambda: _upload(name="notes.txt"), 415),  # unsupported type
        (lambda: _upload(data=b""), 400),  # empty file
    ],
)
def test_invalid_uploads_are_rejected_with_a_clear_status(client, make_data, status) -> None:
    res = client.post("/api/predict", data=make_data(), content_type="multipart/form-data")
    assert res.status_code == status
    assert res.get_json()["ok"] is False and res.get_json()["error"]
    page = client.post("/predict", data=make_data(), content_type="multipart/form-data")
    assert page.status_code == status and 'role="alert"' in page.get_data(as_text=True)
    assert not app_module._history


@pytest.mark.parametrize("error, status", [(VideoInputError("Could not open video"), 422), (RuntimeError("boom"), 500)])
def test_prediction_failures_return_errors_and_still_delete_the_upload(monkeypatch, client, error, status) -> None:
    fake = FakePredictor(error=error)
    monkeypatch.setattr(app_module, "_predictor", fake)
    res = client.post("/api/predict", data=_upload(), content_type="multipart/form-data")
    assert res.status_code == status
    assert res.get_json()["ok"] is False
    _assert_cleaned(fake)


def test_oversized_upload_returns_413(client) -> None:
    app_module.app.config["MAX_CONTENT_LENGTH"] = 1024
    try:
        res = client.post("/api/predict", data=_upload(data=b"x" * 4096), content_type="multipart/form-data")
        assert res.status_code == 413
    finally:
        app_module.app.config["MAX_CONTENT_LENGTH"] = app_module.MAX_CONTENT_LENGTH


def test_missing_model_gives_503_and_health_reports_it(monkeypatch, client) -> None:
    monkeypatch.setattr(app_module, "_predictor", None)
    monkeypatch.setattr(app_module, "_predictor_error", "checkpoint missing")
    assert client.post("/api/predict", data=_upload(), content_type="multipart/form-data").status_code == 503
    health = client.get("/api/health")
    assert health.status_code == 503 and health.get_json()["model_loaded"] is False


def test_concurrent_requests_are_serialized(monkeypatch, client) -> None:
    """The dev server is threaded and SignPredictor is not thread-safe."""
    import threading
    import time

    state = {"active": 0, "max": 0}
    guard = threading.Lock()
    inner = FakePredictor()

    class SlowPredictor(FakePredictor):
        def predict_video(self, *args, **kwargs):
            with guard:
                state["active"] += 1
                state["max"] = max(state["max"], state["active"])
            time.sleep(0.15)
            try:
                return inner.predict_video(*args, **kwargs)
            finally:
                with guard:
                    state["active"] -= 1

    monkeypatch.setattr(app_module, "_predictor", SlowPredictor())
    codes = []

    def post() -> None:
        with app_module.app.test_client() as c:
            codes.append(c.post("/api/predict", data=_upload(), content_type="multipart/form-data").status_code)

    threads = [threading.Thread(target=post) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert codes == [200, 200, 200]
    assert state["max"] == 1, "predictions overlapped"
    _assert_cleaned(inner)


def test_result_page_describes_scores_as_uncalibrated(client) -> None:
    html = client.post("/predict", data=_upload(), content_type="multipart/form-data").get_data(as_text=True)
    assert "model score" in html and "not calibrated" in html


def test_error_page_keeps_both_input_routes_usable(client) -> None:
    html = client.post("/predict", data=_upload(name="x.txt"), content_type="multipart/form-data").get_data(as_text=True)
    assert 'role="alert"' in html
    assert 'id="upload-form"' in html and 'id="rec-btn"' in html


def test_clear_history(client) -> None:
    client.post("/api/predict", data=_upload(), content_type="multipart/form-data")
    assert app_module._history
    client.post("/clear-history")
    assert not app_module._history


# --- real model ------------------------------------------------------------


@pytest.fixture(scope="module")
def predictor() -> SignPredictor:
    try:
        return SignPredictor(report_face_detection=False)
    except Exception as exc:  # pragma: no cover - environment without the trained model
        pytest.skip(f"production model not available: {exc}")


def _write_video(path: Path, frames: int, fourcc: str = "mp4v") -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), 30, (160, 120))
    if not writer.isOpened():
        pytest.skip(f"OpenCV cannot write {fourcc}")
    for i in range(frames):
        writer.write(np.full((120, 160, 3), (i * 5) % 255, np.uint8))
    writer.release()
    return path


def test_ranking_covers_all_ten_classes_in_descending_order(predictor) -> None:
    feats = np.random.default_rng(0).random((50, config.CUSTOM10_FEATURE_DIM)).astype(np.float32)
    preds = predictor._predict_from_features(feats, top_k=10)
    confs = [p.confidence for p in preds]
    assert confs == sorted(confs, reverse=True)
    assert {p.gloss for p in preds} == set(vocabulary.TARGET_WORDS)
    assert sum(confs) == pytest.approx(1.0, abs=1e-5)
    assert {p.display for p in preds} == set(vocabulary.DISPLAY_NAMES.values())


def test_padding_and_truncation_masks(predictor) -> None:
    t = predictor.target_length
    short, mask = predictor._pad_or_truncate(np.ones((10, 4), np.float32))
    assert short.shape == (t, 4) and mask[:10].all() and not mask[10:].any() and not short[10:].any()
    long, mask = predictor._pad_or_truncate(np.ones((t + 30, 4), np.float32))
    assert long.shape == (t, 4) and mask.all()


def test_undecodable_and_overlong_videos_raise_video_input_error(predictor, tmp_path) -> None:
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"\x00" * 2048)
    with pytest.raises(VideoInputError):
        predictor.predict_video(broken)
    long_clip = _write_video(tmp_path / "long.mp4", frames=40)
    with pytest.raises(VideoInputError, match="longer than"):
        predictor.predict_video(long_clip, max_frames=20)


def test_warm_up_runs_and_leaves_predictions_working(predictor) -> None:
    assert predictor.warm_up() > 0
    preds = predictor._predict_from_features(np.zeros((30, config.CUSTOM10_FEATURE_DIM), np.float32), top_k=3)
    assert len(preds) == 3


def test_video_without_hands_returns_a_prediction_with_a_warning(monkeypatch, predictor, tmp_path) -> None:
    """Missing landmarks must not crash the API; the response says the result is unreliable."""
    clip = _write_video(tmp_path / "blank.mp4", frames=30)
    monkeypatch.setattr(app_module, "_predictor", predictor)
    with app_module.app.test_client() as c:
        res = c.post("/api/predict", data={"video": (clip.open("rb"), "blank.mp4")}, content_type="multipart/form-data")
    body = res.get_json()
    assert res.status_code == 200, body
    assert body["hand_detection_rate"] == 0.0
    assert body["warning"] and "Hand detected in only 0%" in body["warning"]
    app_module._history.clear()


def test_webm_recordings_can_be_decoded(predictor, tmp_path) -> None:
    """Browser recordings arrive as WebM (VP8); OpenCV must decode them."""
    clip = _write_video(tmp_path / "rec.webm", frames=20, fourcc="VP80")
    result = predictor.predict_video(clip)
    assert result.num_frames == 20 and result.decode_seconds > 0


def test_real_clip_end_to_end_through_the_api(monkeypatch, predictor) -> None:
    test_rows = custom10.load_included()
    test_rows = test_rows[test_rows["split"] == "test"]
    if test_rows.empty:
        pytest.skip("no test clips on disk")
    clip = custom10.video_path_for(test_rows.iloc[0]["video_id"])
    if not clip.exists():
        pytest.skip("test clip missing")
    monkeypatch.setattr(app_module, "_predictor", predictor)
    with app_module.app.test_client() as c:
        res = c.post("/api/predict", data={"video": (clip.open("rb"), clip.name)}, content_type="multipart/form-data")
    body = res.get_json()
    assert res.status_code == 200, body
    assert body["top1_label"] in vocabulary.TARGET_WORDS
    assert body["timings"]["landmark_extraction_seconds"] > 0 and body["num_frames"] > 0
    app_module._history.clear()

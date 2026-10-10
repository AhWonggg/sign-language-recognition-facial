"""Integration tests for the custom10 pipeline: the real sample table,
MediaPipe hand + face extraction on real and on deliberately bad input,
feature fusion, every model mode, and the production predictor.

Everything is written under pytest's tmp_path - nothing in dataset/ or
outputs/ is created, modified or deleted. Tests that need the clips, the
built sample table or a trained checkpoint skip (with the reason) when those
are absent, so the suite still runs on a fresh clone.

    pytest tests/test_custom10_pipeline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from src import config, custom10, vocabulary
from src.face_features import is_valid_frame
from src.hand_pose_features import is_valid_hand
from src.models import model_factory
from src.preprocessing import extract_facial_landmarks, extract_hand_pose_landmarks
from src.preprocessing.build_custom10_multimodal_features import fuse_arrays

needs_samples = pytest.mark.skipif(
    not config.CUSTOM10_SAMPLES_PATH.exists(), reason="custom10_samples.csv not built (scripts/build_custom10_dataset.py)"
)


def _real_clip() -> Path:
    """A short included ASL Citizen clip, or skip."""
    if not config.CUSTOM10_SAMPLES_PATH.exists():
        pytest.skip("custom10_samples.csv not built")
    samples = custom10.load_included()
    for video_id in samples[samples["source"] == vocabulary.SOURCE_ASL_CITIZEN]["video_id"]:
        path = custom10.video_path_for(video_id)
        if path.exists():
            return path
    pytest.skip("no dataset clip on disk")


def _write_blank_video(path: Path, frames: int = 12) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for _ in range(frames):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()
    return path


# --- dataset table ------------------------------------------------------------


@needs_samples
def test_real_sample_table_passes_every_integrity_check() -> None:
    import build_custom10_dataset as builder
    import pandas as pd

    samples = custom10.load_samples()
    manifest_ids = list(pd.read_csv(config.CUSTOM10_MANIFEST_PATH, dtype=str)["video_id"])
    assert builder.verify(samples, manifest_ids) == []

    included = samples[samples["included"]]
    assert sorted(included["gloss"].unique()) == sorted(vocabulary.TARGET_WORDS)
    assert set(included["source"]) == {vocabulary.SOURCE_WLASL, vocabulary.SOURCE_ASL_CITIZEN}
    assert vocabulary.SOURCE_SELF_RECORDED not in set(samples["source"])


@needs_samples
def test_label_maps_on_disk_match_the_vocabulary() -> None:
    assert json.loads(config.CUSTOM10_LABEL_TO_ID_PATH.read_text(encoding="utf-8")) == vocabulary.LABEL_TO_ID
    assert json.loads(config.CUSTOM10_ID_TO_LABEL_PATH.read_text(encoding="utf-8")) == vocabulary.ID_TO_LABEL


@needs_samples
def test_fused_labels_agree_with_the_sample_table() -> None:
    if not config.CUSTOM10_LABELS_DIR.exists():
        pytest.skip("features not fused yet")
    samples = custom10.load_included()
    checked = 0
    for row in samples.to_dict("records"):
        label_path = config.CUSTOM10_LABELS_DIR / f"{row['video_id']}.json"
        if not label_path.exists():
            continue
        label = json.loads(label_path.read_text(encoding="utf-8"))
        assert label["class_id"] == row["class_id"] == vocabulary.LABEL_TO_ID[label["gloss"]]
        checked += 1
    assert checked > 0


# --- MediaPipe extraction -------------------------------------------------------


def test_mediapipe_extracts_hand_and_face_landmarks_from_a_real_clip() -> None:
    clip = _real_clip()
    face, total_face, face_detected = extract_facial_landmarks.extract_landmarks_from_video(clip)
    hands, pose, total, left, right, _pose_detected = extract_hand_pose_landmarks.extract_hand_pose_from_video(clip)

    assert total == total_face > 0
    assert face.shape == (total, 478, 3)
    assert hands.shape == (total, 2, 21, 3)
    assert pose.shape == (total, 33, 4)
    assert face_detected > 0, "no face detected in a clip that shows a signer"
    assert left + right > 0, "no hand detected in a clip that shows a sign"
    # The counters agree with what is actually stored: undetected frames are zero-filled.
    assert sum(is_valid_frame(f) for f in face) == face_detected
    assert sum(is_valid_hand(h[0]) for h in hands) == left

    fused = fuse_arrays(face, np.zeros((total, 132), np.float32), np.zeros((total, 32), np.float32))
    assert fused.shape == (total, config.CUSTOM10_FEATURE_DIM)


def test_frames_with_nothing_to_detect_are_zero_filled_not_invented(tmp_path: Path) -> None:
    blank = _write_blank_video(tmp_path / "blank.mp4")
    face, total, face_detected = extract_facial_landmarks.extract_landmarks_from_video(blank)
    hands, _pose, _total, left, right, _ = extract_hand_pose_landmarks.extract_hand_pose_from_video(blank)

    assert total == 12
    assert face_detected == 0 and left == 0 and right == 0
    assert not face.any() and not hands.any()


def test_undecodable_file_is_reported_as_an_error_without_raising(tmp_path: Path) -> None:
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"this is not a video")

    face_result = extract_facial_landmarks.process_single_video(broken, output_dir=tmp_path / "face")
    hand_result, pose_result = extract_hand_pose_landmarks.process_single_video(
        broken, hand_output_dir=tmp_path / "hand", pose_output_dir=tmp_path / "pose"
    )
    assert face_result.status == hand_result.status == pose_result.status == "error"
    assert face_result.error and hand_result.error
    assert not (tmp_path / "face" / "broken.npy").exists()


def test_detection_report_marks_an_unprocessed_clip_as_error() -> None:
    import run_custom10_extraction as runner

    row = runner.detection_row(
        {"video_id": "does_not_exist", "source": "WLASL", "gloss": "go", "source_gloss": "go", "split": "train", "included": True}
    )
    assert row["status"] == "error"
    assert row["hand_detected"] is False and row["face_detected"] is False
    assert row["error"]


# --- fusion and models -----------------------------------------------------------


def test_fusion_layout_and_frame_mismatch() -> None:
    frames = 7
    face = np.random.rand(frames, 478, 3).astype(np.float32)
    face[2] = 0.0  # a frame with no face
    hand = np.random.rand(frames, 132).astype(np.float32)
    pose = np.random.rand(frames, 32).astype(np.float32)

    fused = fuse_arrays(face, hand, pose)
    assert fused.shape == (frames, 1598)
    assert np.array_equal(fused[:, config.CUSTOM10_RAW_FACE_SLICE], face.reshape(frames, -1))
    assert np.array_equal(fused[:, config.CUSTOM10_HAND_SLICE], hand)
    assert np.array_equal(fused[:, config.CUSTOM10_HAND_POSE_SLICE], np.concatenate([hand, pose], axis=1))
    assert not fused[2, config.CUSTOM10_RAW_FACE_SLICE].any(), "a missing face frame must stay zero"

    with pytest.raises(ValueError, match="frame count mismatch"):
        fuse_arrays(face, hand[:-1], pose)


@pytest.mark.parametrize("mode", model_factory.MODES)
def test_every_mode_outputs_ten_finite_logits_even_with_missing_modalities(mode: str) -> None:
    torch.manual_seed(0)
    model = model_factory.build_model(mode, num_classes=len(vocabulary.TARGET_WORDS), max_len=21).eval()
    features = torch.rand(3, 20, config.CUSTOM10_FEATURE_DIM)
    features[0, :, config.CUSTOM10_RAW_FACE_SLICE] = 0.0  # sample with no face at all
    features[1, :, config.CUSTOM10_HAND_POSE_SLICE] = 0.0  # sample with no hand/pose at all
    mask = torch.ones(3, 20, dtype=torch.bool)
    mask[2, 12:] = False  # padded sample

    with torch.no_grad():
        logits = model(features, mask)
    assert logits.shape == (3, 10)
    assert torch.isfinite(logits).all()


# --- production predictor ----------------------------------------------------------


def _predictor():
    from src.inference import CUSTOM10_CHECKPOINT, SignPredictor

    if not CUSTOM10_CHECKPOINT.exists():
        pytest.skip(f"no trained custom10 checkpoint at {CUSTOM10_CHECKPOINT}")
    return SignPredictor(profile="custom10")


def test_predictor_returns_a_target_word_and_reports_both_detection_rates() -> None:
    predictor = _predictor()
    result = predictor.predict_video(_real_clip(), top_k=10)

    assert [p.gloss for p in result.predictions] != []
    assert sorted(p.gloss for p in result.predictions) == sorted(vocabulary.TARGET_WORDS)
    assert abs(sum(p.confidence for p in result.predictions) - 1.0) < 1e-4
    assert result.top1.display == vocabulary.DISPLAY_NAMES[result.top1.gloss]
    assert result.hand_detection_rate > 0
    assert result.face_detection_rate is not None and result.face_detection_rate > 0
    assert result.both_detected_frames <= min(result.hand_detected_frames, result.face_detected_frames)


def test_predictor_warns_instead_of_crashing_when_nothing_is_detected() -> None:
    predictor = _predictor()
    blank_frames = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(10)]
    result = predictor.predict_frames(blank_frames)

    assert result.num_frames == 10
    assert result.hand_detected_frames == 0
    assert result.face_detected_frames == 0
    assert result.warning, "a prediction made with no detected hand must carry a warning"

    empty = predictor.predict_frames([])
    assert empty.num_frames == 0 and empty.warning


def test_wlasl300_profile_fails_with_a_clear_message_when_its_metadata_is_gone() -> None:
    from src.inference import PredictorLoadError, SignPredictor

    if config.WLASL300_SEQUENCE_STATS_PATH.exists():
        pytest.skip("WLASL300 metadata is present")
    with pytest.raises(PredictorLoadError, match="WLASL300 metadata not found"):
        SignPredictor(profile="wlasl300")

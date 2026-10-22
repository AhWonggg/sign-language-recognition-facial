"""Integrity of the real custom10 data on disk, and train/inference
consistency. Skipped (not failed) on a checkout without the local dataset.

* every fused training tensor/mask/label triple obeys the documented layout
  (src/custom10.py::check_fused_tensors)
* the split table, sample table and label maps agree, with no signer in two splits
* the production predictor's feature extraction reproduces the stored
  training tensor for a real test clip (no train/inference skew)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src import config, custom10, vocabulary

pytestmark = pytest.mark.skipif(
    not (config.CUSTOM10_SPLIT_PATH.exists() and config.CUSTOM10_RAW_FACE_HAND_POSE_DIR.exists()),
    reason="custom10 dataset/tensors not built on this machine",
)


@pytest.fixture(scope="module")
def split() -> pd.DataFrame:
    return pd.read_csv(config.CUSTOM10_SPLIT_PATH, dtype={"video_id": str, "signer_id": str})


@pytest.fixture(scope="module")
def target_length() -> int:
    return json.loads(config.CUSTOM10_SEQUENCE_STATS_PATH.read_text(encoding="utf-8"))["target_length"]


def test_every_training_tensor_mask_and_label_is_consistent(split, target_length) -> None:
    assert custom10.check_fused_tensors(split, target_length) == []


def test_split_is_signer_independent_and_matches_the_documented_counts(split) -> None:
    inc = split[split["split"] != "excluded"]
    keys = inc["source"] + ":" + inc["signer_id"]
    assert (inc.assign(k=keys).groupby("k")["split"].nunique() == 1).all()
    assert inc["split"].value_counts().to_dict() == {"train": 185, "test": 126, "val": 46}
    assert (split["split"] == "excluded").sum() == 6
    assert set(inc["gloss"]) == set(vocabulary.TARGET_WORDS)
    assert (inc["class_id"] == inc["gloss"].map(vocabulary.LABEL_TO_ID)).all()


def test_split_table_and_sample_table_agree(split) -> None:
    samples = custom10.load_samples().set_index("video_id")
    s = split.set_index("video_id")
    assert set(s.index) == set(samples.index)
    assert (s["split"] == samples.loc[s.index, "split"]).all()
    inc = s[s["split"] != "excluded"]  # excluded rows carry no gloss in either table
    assert (inc["gloss"] == samples.loc[inc.index, "gloss"]).all()
    assert (inc["class_id"] == samples.loc[inc.index, "class_id"]).all()


def test_check_detects_a_corrupted_tensor(split, target_length, tmp_path, monkeypatch) -> None:
    """The checker must actually fail on bad data, not just pass on good data."""
    row = split[split["split"] == "test"].iloc[[0]]
    vid = row["video_id"].iloc[0]
    for name, src_dir in (("feat", config.CUSTOM10_RAW_FACE_HAND_POSE_DIR), ("mask", config.CUSTOM10_MASKS_DIR), ("lab", config.CUSTOM10_LABELS_DIR)):
        (tmp_path / name).mkdir()
        suffix = ".json" if name == "lab" else ".npy"
        (tmp_path / name / f"{vid}{suffix}").write_bytes((src_dir / f"{vid}{suffix}").read_bytes())
    monkeypatch.setattr(config, "CUSTOM10_RAW_FACE_HAND_POSE_DIR", tmp_path / "feat")
    monkeypatch.setattr(config, "CUSTOM10_MASKS_DIR", tmp_path / "mask")
    monkeypatch.setattr(config, "CUSTOM10_LABELS_DIR", tmp_path / "lab")
    assert custom10.check_fused_tensors(row, target_length) == []

    x = np.load(tmp_path / "feat" / f"{vid}.npy")
    x[-1, 0] = np.nan  # last row: padding for a short clip, or a real frame for a long one
    np.save(tmp_path / "feat" / f"{vid}.npy", x)
    problems = custom10.check_fused_tensors(row, target_length)
    assert problems and all(vid in p for p in problems)


def test_inference_features_match_the_stored_training_tensor(split, target_length) -> None:
    """Runs the production extractor (all three detectors) on a raw test video
    and compares with the tensor the models were trained/evaluated on."""
    from src.inference import PredictorLoadError, SignPredictor

    run = config.CUSTOM10_MODELS_OUTPUT_DIR / "face_hand_pose_joint_transformer" / "checkpoint.pt"
    try:
        predictor = SignPredictor(checkpoint_path=run)
    except PredictorLoadError as exc:
        pytest.skip(str(exc))

    test_rows = split[split["split"] == "test"].sort_values("video_id")
    vid = test_rows["video_id"].iloc[0]
    video = custom10.video_path_for(vid)
    if not video.exists():
        pytest.skip(f"{video} missing")

    import cv2

    cap = cv2.VideoCapture(str(video))
    frames, ts = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        ts.append(int(cap.get(cv2.CAP_PROP_POS_MSEC)))
    cap.release()

    live, _, _ = predictor._extract_features(frames, ts)
    live_padded, live_mask = predictor._pad_or_truncate(live)
    stored = np.load(config.CUSTOM10_RAW_FACE_HAND_POSE_DIR / f"{vid}.npy")
    stored_mask = np.load(config.CUSTOM10_MASKS_DIR / f"{vid}.npy")

    assert predictor.target_length == target_length
    assert np.array_equal(live_mask, stored_mask)
    for name, sl in (("face", config.CUSTOM10_RAW_FACE_SLICE), ("hand", config.CUSTOM10_HAND_SLICE), ("pose", slice(config.CUSTOM10_HAND_SLICE.stop, config.CUSTOM10_FEATURE_DIM))):
        np.testing.assert_allclose(live_padded[:, sl], stored[:, sl], atol=1e-4, err_msg=f"{name} features drifted")

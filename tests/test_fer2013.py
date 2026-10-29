"""FER-2013 affect pilot: label mapping, duplicate policy, preprocessing,
augmentation, metrics, and train/resume/reload of scripts/train_fer2013.py
on a tiny synthetic data file (everything written under tmp_path)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.utils.class_weight import compute_class_weight

from src import facial_analysis, fer2013_data, fer_affect, fer_labels

ROOT = Path(__file__).resolve().parent.parent


def _load_train_script():
    spec = importlib.util.spec_from_file_location("train_fer2013", ROOT / "scripts" / "train_fer2013.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_label_mapping_keeps_five_classes_and_excludes_fear_disgust() -> None:
    assert fer_labels.AFFECT_LABELS == ("angry", "happy", "neutral", "sad", "surprise")
    assert [fer_labels.source_class_to_id(c) for c in ("Angry", "Happy", "Neutral", "Sad", "Surprise")] == [0, 1, 2, 3, 4]
    assert fer_labels.source_class_to_label("Fear") is None and fer_labels.source_class_to_label("Disgust") is None
    with pytest.raises(ValueError):
        fer_labels.source_class_to_label("Contempt")


def test_facial_affect_status_is_still_unavailable() -> None:
    """The registered default stays 'unavailable': the experimental FER-2013
    entry replaces it only per result, when SLR_FACIAL_AFFECT=1."""
    assert facial_analysis.FACIAL_TASKS["affect"].available is False
    assert facial_analysis.FACIAL_TASKS["affect"].validated is False


def _rows(*rows: tuple[str, str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"relpath": f"{split}/{cls}/{i}.png", "split": split, "source_class": cls, "sha256": sha, "excluded_reason": ""} for i, (split, cls, sha) in enumerate(rows)]
    )


def test_duplicate_policy_never_touches_test_and_drops_lower_split_copies() -> None:
    df = fer2013_data.apply_duplicate_policy(_rows(
        ("test", "Happy", "a"), ("test", "Happy", "a"),  # within-test copies: reported only
        ("val", "Happy", "a"), ("train", "Sad", "a"),     # copies of a test image
        ("val", "Angry", "b"), ("train", "Angry", "b"),   # train copy of a val image
        ("train", "Sad", "c"),                            # unique
    ))
    reasons = df["excluded_reason"].tolist()
    assert reasons == ["", "", "duplicate_of_test", "duplicate_of_test", "", "duplicate_of_val", ""]
    assert df.loc[6, "dup_group"] == -1 and df.loc[0, "dup_group"] == df.loc[3, "dup_group"] >= 0


def test_duplicate_policy_within_train_keeps_one_agreeing_copy_and_drops_conflicts() -> None:
    df = fer2013_data.apply_duplicate_policy(_rows(
        ("train", "Surprise", "s"), ("train", "Surprise", "s"),
        ("train", "Angry", "x"), ("train", "Happy", "x"),
    ))
    assert df["excluded_reason"].tolist() == ["", "duplicate_within_split", "conflicting_duplicate", "conflicting_duplicate"]


def test_duplicate_policy_keeps_existing_reasons_and_matches_excluded_classes() -> None:
    rows = _rows(("test", "Fear", "f"), ("train", "Happy", "f"))
    rows.loc[0, "excluded_reason"] = "excluded_class"
    df = fer2013_data.apply_duplicate_policy(rows)
    assert df["excluded_reason"].tolist() == ["excluded_class", "duplicate_of_test"]


def test_pixel_hash_depends_on_pixels_only() -> None:
    a = np.arange(48 * 48, dtype=np.uint8).reshape(48, 48)
    assert fer2013_data.pixel_sha256(a) == fer2013_data.pixel_sha256(a.copy())
    b = a.copy()
    b[0, 0] ^= 1
    assert fer2013_data.pixel_sha256(a) != fer2013_data.pixel_sha256(b)


@pytest.mark.parametrize("arch, shape", [("small_cnn", (4, 1, 48, 48)), ("resnet18", (4, 3, 112, 112))])
def test_model_input_shape_and_model_output(arch: str, shape: tuple[int, ...]) -> None:
    images = torch.randint(0, 256, (4, 48, 48), dtype=torch.uint8)
    x = fer_affect.to_model_input(fer_affect.to_unit_float(images), arch)
    assert x.shape == shape and torch.isfinite(x).all()
    model = fer_affect.build_model(arch, fer_labels.NUM_CLASSES).eval()
    with torch.no_grad():
        assert model(x).shape == (4, fer_labels.NUM_CLASSES)


def test_augmentation_is_seeded_bounded_and_keeps_shape() -> None:
    images = fer_affect.to_unit_float(torch.randint(0, 256, (8, 48, 48), dtype=torch.uint8))
    a = fer_affect.augment(images, torch.Generator().manual_seed(0))
    b = fer_affect.augment(images, torch.Generator().manual_seed(0))
    c = fer_affect.augment(images, torch.Generator().manual_seed(1))
    assert a.shape == images.shape and torch.equal(a, b) and not torch.equal(a, c)
    assert float(a.min()) >= 0.0 and float(a.max()) <= 1.0


def test_metrics_match_sklearn() -> None:
    rng = np.random.default_rng(0)
    y_true, y_pred = rng.integers(0, 5, 300), rng.integers(0, 5, 300)
    y_pred[y_pred == 4] = 3  # one class never predicted -> precision 0
    m = fer_affect.classification_metrics(y_true, y_pred, fer_labels.AFFECT_LABELS)
    assert m["macro_f1"] == pytest.approx(f1_score(y_true, y_pred, average="macro", labels=range(5), zero_division=0))
    assert [m["per_class"][n]["recall"] for n in fer_labels.AFFECT_LABELS] == pytest.approx(recall_score(y_true, y_pred, average=None, labels=range(5), zero_division=0))
    assert m["confusion_matrix"] == confusion_matrix(y_true, y_pred, labels=range(5)).tolist()


def test_class_weights_match_sklearn_balanced() -> None:
    labels = np.array([0, 0, 0, 1, 2, 3, 4, 4])
    w = fer_affect.class_weights(labels, 5)
    assert w == pytest.approx(compute_class_weight("balanced", classes=np.arange(5), y=labels))
    assert w[labels].mean() == pytest.approx(1.0) and w[0] < w[1]
    with pytest.raises(ValueError):
        fer_affect.class_weights(np.array([0, 1, 2, 3]), 5)


def _synthetic_npz(path: Path, splits: tuple[str, ...] = ("train", "val")) -> Path:
    rng = np.random.default_rng(0)
    n = 40 * len(splits)
    np.savez_compressed(
        path,
        images=rng.integers(0, 256, (n, 48, 48), dtype=np.uint8),
        labels=np.tile(np.arange(5), n // 5).astype(np.int64),
        splits=np.repeat(np.array(splits, dtype="U5"), 40),
        relpaths=np.array([f"x/{i}.png" for i in range(n)], dtype="U64"),
        sha256=np.array(["0" * 64] * n, dtype="U64"),
        label_names=np.array(fer_labels.AFFECT_LABELS, dtype="U16"),
    )
    return path


def test_training_refuses_a_data_file_with_test_images(tmp_path: Path) -> None:
    train = _load_train_script()
    data = _synthetic_npz(tmp_path / "d.npz", ("train", "val", "test"))
    with pytest.raises(SystemExit, match="train and val"):
        train.main(["--data", str(data), "--arch", "small_cnn", "--seeds", "1", "--output-root", str(tmp_path / "runs"), "--device", "cpu"])


def test_interrupted_run_resumes_to_the_same_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    train = _load_train_script()
    data = _synthetic_npz(tmp_path / "d.npz")
    common = ["--data", str(data), "--arch", "small_cnn", "--seeds", "7", "--device", "cpu", "--max-epochs", "3", "--patience", "3", "--batch-size", "16"]

    reference = train.main([*common, "--output-root", str(tmp_path / "a")])[0]

    real_save, saves = train.atomic_torch_save, []

    def crash_after_first_epoch(obj: dict, path: Path) -> None:
        real_save(obj, path)
        if path.name == "last.pt":
            saves.append(path)
            raise KeyboardInterrupt

    monkeypatch.setattr(train, "atomic_torch_save", crash_after_first_epoch)
    with pytest.raises(KeyboardInterrupt):
        train.main([*common, "--output-root", str(tmp_path / "b")])
    monkeypatch.setattr(train, "atomic_torch_save", real_save)
    run_b = tmp_path / "b" / "small_cnn" / "seed7"
    assert len(saves) == 1 and not (run_b / "val_metrics.json").exists()

    resumed = train.main([*common, "--output-root", str(tmp_path / "b")])[0]
    assert resumed["epochs_run"] == reference["epochs_run"] == 3
    assert resumed["confusion_matrix"] == reference["confusion_matrix"]
    assert resumed["macro_f1"] == pytest.approx(reference["macro_f1"])
    history = [json.loads(line) for line in (run_b / "history.jsonl").read_text().splitlines()]
    assert [h["epoch"] for h in history] == [1, 2, 3]

    best = torch.load(run_b / "best.pt", map_location="cpu", weights_only=True)
    assert best["label_names"] == list(fer_labels.AFFECT_LABELS) and best["arch"] == "small_cnn"
    model = fer_affect.build_model("small_cnn", fer_labels.NUM_CLASSES)
    model.load_state_dict(best["model"])

    # A finished run is skipped, not retrained.
    assert train.main([*common, "--output-root", str(tmp_path / "b")])[0]["macro_f1"] == resumed["macro_f1"]


# --- F5: experimental affect stage ------------------------------------------------


def test_facial_outputs_default_is_unchanged_and_affect_entry_replaces_only_affect() -> None:
    default = facial_analysis.facial_outputs()
    assert default["affect"]["status"] == "not_available" and default["affect"]["prediction"] is None
    entry = facial_analysis.experimental_affect_output({"angry": 0.7, "happy": 0.1, "neutral": 0.1, "sad": 0.05, "surprise": 0.05}, 16, 12, "m", 0.1)
    out = facial_analysis.facial_outputs(affect=entry)
    assert out["question"] == default["question"]
    assert out["affect"]["prediction"] == "angry" and out["affect"]["status"] == "experimental"
    assert out["affect"]["validated"] is False and out["affect"]["evaluation_report"] == "docs/fer2013_results.md"
    assert tuple(out["affect"]["label_set"]) == fer_labels.AFFECT_LABELS
    assert facial_analysis.experimental_affect_output(None, 16, 0, "m", 0.1)["prediction"] is None
    assert facial_analysis.affect_unavailable_output("why")["reason"] == "why"


def test_crop_face_gives_a_48px_square_even_at_the_frame_edge() -> None:
    from src import facial_affect

    frame = np.random.default_rng(0).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    centre = np.array([[0.4, 0.3], [0.6, 0.3], [0.5, 0.6]], dtype=np.float32)
    assert facial_affect.crop_face(frame, centre).shape == (48, 48)
    edge = np.array([[0.0, 0.0], [0.15, 0.0], [0.05, 0.2]], dtype=np.float32)  # box partly outside the frame
    crop = facial_affect.crop_face(frame, edge)
    assert crop.shape == (48, 48) and crop.dtype == np.uint8
    with pytest.raises(ValueError):
        facial_affect.crop_face(frame, np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float32))


def test_affect_predictor_reports_a_missing_selection(tmp_path: Path) -> None:
    from src import facial_affect

    with pytest.raises(facial_affect.AffectLoadError, match="select"):
        facial_affect.AffectPredictor(selection_path=tmp_path / "selection.json")


def _selected_checkpoint_present() -> bool:
    from src import config

    path = config.FACIAL_AFFECT_SELECTION_PATH
    return path.exists() and (config.PROJECT_ROOT / json.loads(path.read_text(encoding="utf-8"))["selected_checkpoint"]).exists()


@pytest.mark.skipif(not _selected_checkpoint_present(), reason="selected FER-2013 checkpoint not unpacked (git-ignored)")
def test_affect_predictor_without_a_face_returns_no_label() -> None:
    from src import facial_affect

    predictor = facial_affect.AffectPredictor()
    try:
        out = predictor.predict([np.zeros((120, 160, 3), dtype=np.uint8)] * 5)
    finally:
        predictor.close()
    assert out["status"] == "experimental" and out["prediction"] is None
    assert out["frames_sampled"] == 5 and out["frames_with_face"] == 0

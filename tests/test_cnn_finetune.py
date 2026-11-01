"""Fine-tuned CNN comparison (docs/cnn_finetune_protocol.md): preprocessing
parity, frozen BatchNorm, exact micro-batch accumulation, clip-consistent
augmentation, metric definitions, the selection rule and a CPU smoke run of
scripts/train_custom10_cnn_finetune.py on synthetic frames."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, top_k_accuracy_score
from torch import nn

from src import tuning
from src.models import cnn_baseline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import train_custom10_cnn_finetune as finetune  # noqa: E402

HPARAMS = {"d_model": 32, "nhead": 2, "num_layers": 1, "dropout": 0.0}


def _weights_cached() -> bool:
    return any((Path(torch.hub.get_dir()) / "checkpoints").glob("mobilenet_v3_small-*.pth"))


needs_weights = pytest.mark.skipif(not _weights_cached(), reason="MobileNetV3-Small ImageNet weights not in the torch hub cache")


@pytest.fixture(autouse=True)
def _restore_global_torch_flags():
    """The trainer turns on deterministic algorithms process-wide; keep that
    from leaking into other test modules."""
    yield
    torch.use_deterministic_algorithms(False)


def test_uint8_path_matches_cpu_inference_preprocessing_exactly() -> None:
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, (240, 320, 3), dtype=np.uint8) for _ in range(3)]
    reference = cnn_baseline.preprocess_frames(frames)
    stored = torch.from_numpy(cnn_baseline.resize_frames_uint8(frames))
    assert stored.dtype == torch.uint8 and stored.shape == (3, 224, 224, 3)
    assert torch.equal(cnn_baseline.normalize_uint8_frames(stored), reference)
    x, tmask = cnn_baseline.model_input(stored.unsqueeze(0))
    assert tmask is None and torch.equal(x[0], reference)


@needs_weights
def test_finetunable_encoder_trains_weights_but_keeps_batchnorm_statistics() -> None:
    enc = cnn_baseline.FineTunableFrameEncoder().train()
    bns = [m for m in enc.modules() if isinstance(m, nn.BatchNorm2d)]
    assert bns and all(not m.training for m in bns)
    assert all(p.requires_grad for p in enc.parameters())
    before = [m.running_mean.clone() for m in bns]
    enc(torch.randn(4, 3, 64, 64)).sum().backward()
    assert all(torch.equal(b, m.running_mean) for b, m in zip(before, bns))
    assert enc.features[0][0].weight.grad is not None and enc.features[0][0].weight.grad.abs().sum() > 0


@needs_weights
def test_micro_batch_accumulation_equals_full_batch_gradient() -> None:
    torch.manual_seed(0)
    model = cnn_baseline.FineTunedCNN(cnn_baseline.FineTunableFrameEncoder(), cnn_baseline.build_head(10, **HPARAMS)).train()
    x = torch.randn(6, 3, 3, 64, 64)
    y = torch.tensor([0, 1, 1, 3, 5, 9])
    w = torch.rand(10) + 0.5
    mean_loss = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    per_sample = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1, reduction="none")

    mean_loss(model(x), y).backward()
    full = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    total_weight = w[y].sum()
    for m in range(0, 6, 2):
        (per_sample(model(x[m : m + 2]), y[m : m + 2]).sum() / total_weight).backward()
    for g_full, p in zip(full, model.parameters()):
        assert torch.allclose(g_full, p.grad, atol=1e-6, rtol=1e-4)


def test_augmentation_is_clip_consistent_reproducible_and_never_flips() -> None:
    rng = np.random.default_rng(1)
    clip = torch.from_numpy(rng.integers(0, 256, (1, 48, 64, 3), dtype=np.uint8))
    frames = clip.expand(3, 5, 48, 64, 3).contiguous()  # 3 clips x 5 identical frames
    aug = cnn_baseline.ClipAugmentor(time_mask_prob=0.0)
    x1, mask = cnn_baseline.model_input(frames, aug, torch.Generator().manual_seed(7))
    x2, _ = cnn_baseline.model_input(frames, aug, torch.Generator().manual_seed(7))
    assert x1.shape == (3, 5, 3, 48, 64) and torch.equal(x1, x2)
    assert not mask.any()
    for b in range(3):  # one transform per clip: identical frames stay identical
        assert all(torch.equal(x1[b, 0], x1[b, t]) for t in range(1, 5))
    assert not torch.equal(x1[0, 0], x1[1, 0]), "different clips get different draws"

    identity = cnn_baseline.ClipAugmentor(crop_scale=(1.0, 1.0), brightness=(1.0, 1.0), contrast=(1.0, 1.0), time_mask_prob=0.0)
    x_id, _ = cnn_baseline.model_input(frames, identity, torch.Generator().manual_seed(0))
    x_plain, _ = cnn_baseline.model_input(frames)
    assert torch.allclose(x_id, x_plain, atol=1e-4), "no-op settings must reproduce the plain input (no flip, no shift)"


def test_time_mask_masks_one_or_two_consecutive_steps() -> None:
    aug = cnn_baseline.ClipAugmentor(time_mask_prob=1.0)
    mask = aug.time_mask(200, 32, torch.Generator().manual_seed(0), torch.device("cpu"))
    lengths = mask.sum(1)
    assert lengths.min() >= 1 and lengths.max() <= 2 and (lengths == 2).any()
    for row in mask:
        idx = torch.nonzero(row).flatten()
        assert idx.max() - idx.min() + 1 == len(idx)
    none = cnn_baseline.ClipAugmentor(time_mask_prob=0.0).time_mask(50, 32, torch.Generator().manual_seed(0), torch.device("cpu"))
    assert not none.any()


def test_numpy_metrics_match_scikit_learn() -> None:
    rng = np.random.default_rng(3)
    probs = rng.dirichlet(np.ones(10), size=60)
    y = rng.integers(0, 10, 60)
    y[:5] = 9  # make sure some classes are never predicted / never present
    m = finetune.classification_metrics(y, probs, 10)
    pred = probs.argmax(1)
    labels = list(range(10))
    assert m["accuracy"] == pytest.approx(accuracy_score(y, pred))
    assert m["top5_accuracy"] == pytest.approx(top_k_accuracy_score(y, probs, k=5, labels=labels))
    for key, fn in (("macro_f1", f1_score), ("macro_precision", precision_score), ("macro_recall", recall_score)):
        assert m[key] == pytest.approx(fn(y, pred, labels=labels, average="macro", zero_division=0))


def test_selection_keeps_default_unless_clearly_beaten() -> None:
    names = [tuning.config_name(*c) for c in tuning.grid()]
    default = tuning.config_name(*tuning.DEFAULT_CONFIG)
    assert default in names and len(names) == 4
    other = next(n for n in names if n != default)
    close = {n: [0.80] * 5 for n in names} | {other: [0.805] * 5}
    result = tuning.select(close)
    assert result.best_by_mean == other and result.selected == default
    clear = {n: [0.80] * 5 for n in names} | {other: [0.83] * 5}
    assert tuning.select(clear).selected == other
    with pytest.raises(ValueError):
        tuning.select({n: [0.8] * 4 for n in names})
    with pytest.raises(ValueError):
        tuning.select({n: [0.8] * 5 for n in names[:3]})


def _synthetic_frames(tmp_path: Path, splits: list[str]) -> Path:
    rng = np.random.default_rng(0)
    n = len(splits)
    path = tmp_path / "frames_trainval.npy"
    np.save(path, rng.integers(0, 256, (n, 4, 32, 32, 3), dtype=np.uint8))
    meta = {
        "video_ids": [f"clip {i}" for i in range(n)], "class_ids": [i % 10 for i in range(n)], "splits": splits,
        "label_names": [f"w{i}" for i in range(10)], "sha256": "synthetic",
    }
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    return path


def test_trainer_refuses_data_containing_test_clips(tmp_path: Path) -> None:
    path = _synthetic_frames(tmp_path, ["train"] * 4 + ["val"] * 2 + ["test"])
    with pytest.raises(SystemExit):
        finetune.load_frames(path, None)


@needs_weights
def test_trainer_smoke_run_writes_outputs_and_resumes(tmp_path: Path) -> None:
    data = _synthetic_frames(tmp_path, ["train"] * 10 + ["val"] * 4)
    argv = [
        "--data", str(data), "--lrs", "1e-3", "--wds", "1e-3", "--seeds", "42", "--device", "cpu",
        "--max-epochs", "2", "--no-early-stop", "--batch-size", "4", "--micro-batch", "2", "--output-root", str(tmp_path / "runs"),
    ]
    [result] = finetune.main(argv)
    run = tmp_path / "runs" / "lr0.001_wd0.001" / "seed42"
    assert result["epochs_run"] == 2 and result["split"] == "val" and result["config"]["micro_batch"] == 2
    history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
    assert len(history) == 2 and all(h["train_seconds"] > 0 for h in history)
    assert (run / "best.pt").exists() and (run / "last.pt").exists()
    preds = (run / "val_predictions.csv").read_text(encoding="utf-8").splitlines()
    assert len(preds) == 5 and preds[1].startswith("clip 10,")

    (run / "val_metrics.json").unlink()  # interrupted after the last epoch: resume, no extra epoch
    [again] = finetune.main(argv)
    assert again["epochs_run"] == 2 and len((run / "history.jsonl").read_text().splitlines()) == 2

    clf = cnn_baseline.load_finetuned_classifier(run / "best.pt", 10, result["config"]["hparams"])
    frames = torch.from_numpy(np.load(data)[10])
    logits = clf(cnn_baseline.normalize_uint8_frames(frames))
    p = torch.softmax(logits, 1)[0].numpy()
    first = preds[1].split(",")
    assert np.allclose(p, np.array(first[3:], dtype=float), atol=1e-6), "inference model must reproduce the trainer's val predictions"

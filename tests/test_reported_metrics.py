"""Reported numbers must be reproducible from saved predictions.

For every multi-seed and CNN run on disk, recomputes test top-1, top-5,
macro-precision/recall/F1 and per-class F1 from test_predictions.csv (labels
+ class probabilities) and compares them with metrics.json; then checks the
aggregated tables in outputs/custom10/analysis/ against the per-run values.
Skipped on a checkout without the run outputs.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, top_k_accuracy_score

from src import config, vocabulary

LABELS = list(range(len(vocabulary.TARGET_WORDS)))
RUN_DIRS = sorted(
    p.parent
    for root in (config.CUSTOM10_MODELS_OUTPUT_DIR / "seeds", config.CUSTOM10_MODELS_OUTPUT_DIR / "cnn")
    if root.exists()
    for p in root.glob("*/seed*/test_predictions.csv")
)


@pytest.mark.skipif(not RUN_DIRS, reason="no multi-seed runs on disk")
@pytest.mark.parametrize("run", RUN_DIRS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_metrics_json_is_reproducible_from_saved_predictions(run) -> None:
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["test"]
    per_class = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["test_per_class"]
    p = pd.read_csv(run / "test_predictions.csv", dtype={"video_id": str})

    split = pd.read_csv(config.CUSTOM10_SPLIT_PATH, dtype={"video_id": str})
    assert sorted(p["video_id"]) == sorted(split[split["split"] == "test"]["video_id"]), "not the fixed test split"
    assert (p["y_true"] == p["true_label"].map(vocabulary.LABEL_TO_ID)).all()

    probs = p[[f"p_{w}" for w in vocabulary.TARGET_WORDS]].to_numpy()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    assert (probs.argmax(axis=1) == p["y_pred"]).all(), "saved prediction is not the arg-max of saved probabilities"

    y, yhat = p["y_true"], p["y_pred"]
    recomputed = {
        "accuracy": accuracy_score(y, yhat),
        "top5_accuracy": top_k_accuracy_score(y, probs, k=5, labels=LABELS),
        "macro_precision": precision_score(y, yhat, labels=LABELS, average="macro", zero_division=0),
        "macro_recall": recall_score(y, yhat, labels=LABELS, average="macro", zero_division=0),
        "macro_f1": f1_score(y, yhat, labels=LABELS, average="macro", zero_division=0),
    }
    for key, value in recomputed.items():
        assert metrics[key] == pytest.approx(value, abs=1e-6), key
    f1 = f1_score(y, yhat, labels=LABELS, average=None, zero_division=0)
    for word, value in zip(vocabulary.TARGET_WORDS, f1):
        assert per_class[word]["f1-score"] == pytest.approx(value, abs=1e-9), word


ANALYSIS = config.CUSTOM10_REPORTS_DIR / "analysis"


@pytest.mark.skipif(not (ANALYSIS / "seed_runs.csv").exists(), reason="analysis not generated")
def test_aggregated_tables_match_the_individual_runs() -> None:
    runs = pd.read_csv(ANALYSIS / "seed_runs.csv")
    summary = pd.read_csv(ANALYSIS / "summary.csv").set_index("group")
    for group, g in runs.groupby("group"):
        assert summary.at[group, "n_seeds"] == len(g)
        for col in ("test_accuracy", "test_macro_f1", "test_top5_accuracy"):
            assert summary.at[group, f"{col}_mean"] == pytest.approx(g[col].mean(), abs=1e-12)
            assert summary.at[group, f"{col}_sd"] == pytest.approx(g[col].std(ddof=1), abs=1e-12)
        family, name = group.split(":")
        sub = "seeds" if family == "transformer" else "cnn"
        for row in g.itertuples():
            m = json.loads((config.CUSTOM10_MODELS_OUTPUT_DIR / sub / name / f"seed{row.seed}" / "metrics.json").read_text(encoding="utf-8"))
            assert row.test_accuracy == pytest.approx(m["test"]["accuracy"], abs=1e-12)

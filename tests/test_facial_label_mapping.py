"""Milestone 3: unit tests for src/preprocessing/prepare_facial_labels.py.

Covers deterministic label encoding, feature-label mapping correctness, and
saving/reloading the label encoder JSON files - using small synthetic
manifests rather than the full dataset.

Run directly for a printed summary, or under pytest:
    pytest tests/test_facial_label_mapping.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.preprocessing.prepare_facial_labels import (
    build_feature_label_mapping,
    build_label_encoder,
    clean_label_text,
)


def test_label_encoding_is_deterministic():
    labels = pd.Series(["QUESTION", "NEUTRAL", "POSITIVE", "NEGATIVE", "NEUTRAL"])
    encoder_a, _ = build_label_encoder(labels)
    encoder_b, _ = build_label_encoder(labels.sample(frac=1, random_state=1))  # shuffled input
    assert encoder_a == encoder_b, "Encoding must not depend on row order"


def test_label_encoding_uses_sorted_unique_order():
    labels = pd.Series(["QUESTION", "NEUTRAL", "POSITIVE", "NEGATIVE"])
    label_to_id, id_to_label = build_label_encoder(labels)
    assert label_to_id == {"NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2, "QUESTION": 3}
    assert id_to_label == {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE", 3: "QUESTION"}


def test_same_label_always_gets_same_integer():
    labels = pd.Series(["A", "B", "A", "C", "B", "A"])
    label_to_id, _ = build_label_encoder(labels)
    ids = labels.map(label_to_id)
    assert (ids[labels == "A"] == label_to_id["A"]).all()
    assert (ids[labels == "B"] == label_to_id["B"]).all()


def test_clean_label_text_trims_and_upcases():
    assert clean_label_text("  question ") == "QUESTION"
    assert clean_label_text("Neutral") == "NEUTRAL"
    assert clean_label_text("POSITIVE") == "POSITIVE"


def test_feature_label_mapping_preserves_original_and_clean_label():
    manifest = pd.DataFrame(
        {
            "sample_id": ["a", "b"],
            "feature_file": ["a.npy", "b.npy"],
            "label_text": ["  question", "NEUTRAL"],
            "expression_category": ["unknown_or_unlabelled"] * 2,
            "expression_category_id": [13, 13],
            "heuristic_expression_category": ["neutral", "blink"],
        }
    )
    manifest["clean_label"] = manifest["label_text"].apply(clean_label_text)
    label_to_id, _ = build_label_encoder(manifest["clean_label"])
    manifest["encoded_label"] = manifest["clean_label"].map(label_to_id)

    mapping = build_feature_label_mapping(manifest, label_to_id)
    assert list(mapping["original_label"]) == ["  question", "NEUTRAL"]
    assert list(mapping["clean_label"]) == ["QUESTION", "NEUTRAL"]
    assert mapping.loc[0, "encoded_label"] == label_to_id["QUESTION"]
    assert mapping.loc[1, "encoded_label"] == label_to_id["NEUTRAL"]


def test_unknown_label_at_inference_does_not_get_a_valid_class_id():
    labels = pd.Series(["QUESTION", "NEUTRAL"])
    label_to_id, _ = build_label_encoder(labels)
    assert "SARCASM" not in label_to_id
    # Simulates inference-time lookup with .get() + reserved unknown id, the
    # same pattern prepare_facial_labels.main() uses via config.UNKNOWN_LABEL_ID.
    UNKNOWN_LABEL_ID = -1
    encoded = label_to_id.get("SARCASM", UNKNOWN_LABEL_ID)
    assert encoded == UNKNOWN_LABEL_ID
    assert encoded not in label_to_id.values()


def test_label_encoder_json_round_trip(tmp_path):
    labels = pd.Series(["QUESTION", "NEUTRAL", "POSITIVE", "NEGATIVE"])
    label_to_id, id_to_label = build_label_encoder(labels)

    label_to_id_path = tmp_path / "label_to_id.json"
    id_to_label_path = tmp_path / "id_to_label.json"
    label_to_id_path.write_text(json.dumps(label_to_id, sort_keys=True), encoding="utf-8")
    id_to_label_path.write_text(json.dumps({str(k): v for k, v in id_to_label.items()}), encoding="utf-8")

    reloaded_label_to_id = json.loads(label_to_id_path.read_text(encoding="utf-8"))
    reloaded_id_to_label = json.loads(id_to_label_path.read_text(encoding="utf-8"))

    assert reloaded_label_to_id == label_to_id
    assert {int(k): v for k, v in reloaded_id_to_label.items()} == id_to_label


def run_all() -> None:
    import inspect

    tests = [obj for name, obj in globals().items() if name.startswith("test_") and callable(obj)]
    for test in tests:
        sig = inspect.signature(test)
        if "tmp_path" in sig.parameters:
            import tempfile

            with tempfile.TemporaryDirectory() as tmp:
                test(Path(tmp))
        else:
            test()
        print(f"  ok: {test.__name__}")
    print(f"All {len(tests)} label mapping tests passed")


if __name__ == "__main__":
    run_all()

"""Unit tests for the ten-sign vocabulary, its source-annotation mapping and
the dataset builder's row logic - no video I/O, no MediaPipe, no files
written.

    pytest tests/test_custom10_vocabulary.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import build_custom10_dataset as builder

from src import config, custom10, vocabulary

EXPECTED_WORDS = ["sorry", "what", "really", "ok", "fine", "wow", "no", "stop", "come", "go"]


def test_vocabulary_is_exactly_the_ten_target_words() -> None:
    assert list(vocabulary.TARGET_WORDS) == EXPECTED_WORDS
    assert vocabulary.LABEL_TO_ID == {word: i for i, word in enumerate(EXPECTED_WORDS)}
    assert vocabulary.ID_TO_LABEL == {str(i): word for i, word in enumerate(EXPECTED_WORDS)}
    assert set(vocabulary.DISPLAY_NAMES) == set(EXPECTED_WORDS)
    assert vocabulary.display_name("ok") == "Okay"


def test_every_rule_targets_a_vocabulary_word_and_every_word_has_both_sources() -> None:
    for rules in (vocabulary.WLASL_RULES, vocabulary.ASL_CITIZEN_RULES):
        assert {rule.target for rule in rules.values()} == set(EXPECTED_WORDS)


def test_supported_annotations_map() -> None:
    assert vocabulary.map_annotation("WLASL", "sorry", "0") == ("sorry", "")
    assert vocabulary.map_annotation("ASL_Citizen", "OK", "F_03_080") == ("ok", "")
    assert vocabulary.map_annotation("ASL_Citizen", "WHAT1", "D_02_094") == ("what", "")


def test_other_variants_and_related_glosses_are_refused_with_a_reason() -> None:
    cases = [
        ("WLASL", "what", "1"),  # different sign under the same gloss
        ("WLASL", "fine", "1"),
        ("WLASL", "what", None),  # variant unknown
        ("ASL_Citizen", "WHAT2", "D_02_084"),
        ("ASL_Citizen", "FINE2", "D_02_067"),
        ("ASL_Citizen", "COMEHERE", "H_02_074"),
        ("ASL_Citizen", "GOAHEAD", "J_01_041"),
        ("ASL_Citizen", "SORRY", "X_00_000"),  # right gloss, wrong ASL-LEX code
        ("WLASL", "come here", "0"),
        ("WLASL", "okay", "0"),  # WLASL has no such gloss
        ("BSL_Corpus", "sorry", "0"),  # another sign language's dataset is never accepted
    ]
    for source, gloss, variant in cases:
        target, reason = vocabulary.map_annotation(source, gloss, variant)
        assert target is None, (source, gloss, variant)
        assert reason


def _sample(video_id: str, gloss: str, signer: str, split: str, sha1: str, source: str = "WLASL") -> dict:
    return {
        "video_id": video_id,
        "source": source,
        "source_gloss": gloss,
        "source_variant": "0",
        "gloss": gloss,
        "class_id": vocabulary.LABEL_TO_ID[gloss],
        "signer_id": signer,
        "signer_key": f"{source}:{signer}",
        "original_split": split,
        "split": split,
        "video_path": f"dataset/videos/{video_id}.mp4",
        "exists": True,
        "sha1": sha1,
        "included": True,
        "exclusion_reason": "",
    }


def _clean_table() -> pd.DataFrame:
    rows = []
    for split_index, split in enumerate(("train", "val", "test")):
        for word_index, word in enumerate(EXPECTED_WORDS):
            video_id = f"{split}_{word}"
            rows.append(_sample(video_id, word, f"signer{split_index}", split, sha1=f"{split_index}{word_index:02d}"))
    return pd.DataFrame(rows)


def test_verify_accepts_a_clean_table() -> None:
    table = _clean_table()
    assert builder.verify(table, list(table["video_id"])) == []


def test_verify_catches_signer_leakage_across_splits() -> None:
    table = _clean_table()
    table.loc[table["video_id"] == "test_go", "signer_key"] = "WLASL:signer0"  # also a train signer
    failures = builder.verify(table, list(table["video_id"]))
    assert any("more than one split" in f for f in failures)


def test_verify_catches_wrong_class_id_and_missing_class() -> None:
    table = _clean_table()
    table.loc[table["video_id"] == "train_go", "class_id"] = 0
    assert any("class_id" in f for f in builder.verify(table, list(table["video_id"])))

    table = _clean_table()
    table = table[table["video_id"] != "val_wow"]
    assert any("val split has no sample" in f for f in builder.verify(table, list(table["video_id"])))


def test_byte_identical_clips_are_excluded_not_kept_twice() -> None:
    table = _clean_table()
    table.loc[table["video_id"] == "test_sorry", "sha1"] = table.loc[table["video_id"] == "train_sorry", "sha1"].iloc[0]
    deduped = builder.exclude_duplicates(table)
    duplicate = deduped[deduped["video_id"] == "test_sorry"].iloc[0]
    assert not duplicate["included"]
    assert duplicate["split"] == "excluded"
    assert "duplicate of train_sorry" in duplicate["exclusion_reason"]


def test_self_recorded_dataset_is_off_and_reported_as_unavailable() -> None:
    assert config.SELF_RECORDED_ENABLED is False
    status = custom10.self_recorded_status()
    assert status["available"] is False
    assert status["clips"] == 0
    assert custom10.load_self_recorded_rows() == []
    # Its split name can never be selected by the training Dataset.
    from src.dataset import VALID_SPLITS

    assert custom10.SELF_RECORDED_SPLIT not in VALID_SPLITS

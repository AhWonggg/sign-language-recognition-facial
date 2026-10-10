"""Sample-table access for the custom 10-word dataset (WLASL + ASL Citizen).

dataset/metadata/custom10_samples.csv is the single authoritative table: one
row per clip in dataset/manifest.csv, with the source annotation it was
mapped from, whether it is included, and why not if it isn't. It is written
by scripts/build_custom10_dataset.py; everything else only reads it.

Also holds the one place that decides whether the (not yet collected)
self-recorded dataset is in play - see self_recorded_status().
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import config, vocabulary

SAMPLE_COLUMNS = [
    "video_id",
    "source",
    "source_gloss",
    "source_variant",  # WLASL variation_id / ASL Citizen ASL-LEX code
    "gloss",  # target word, empty when not mapped
    "class_id",  # -1 when not mapped
    "signer_id",
    "signer_key",  # "<source>:<signer_id>", unique across sources
    "original_split",
    "split",  # train | val | test | excluded
    "video_path",
    "exists",
    "sha1",
    "included",
    "exclusion_reason",
]

_STR_COLUMNS = {col: str for col in SAMPLE_COLUMNS if col not in ("class_id", "exists", "included")}

# Split value given to self-recorded clips. Deliberately not one of
# src.dataset.VALID_SPLITS, so they can never be drawn into training,
# validation or the open-data test set by accident.
SELF_RECORDED_SPLIT = "self_recorded"


def load_samples(path: Path = config.CUSTOM10_SAMPLES_PATH) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found - run `python scripts/build_custom10_dataset.py` first.")
    df = pd.read_csv(path, dtype=_STR_COLUMNS, keep_default_na=False)
    df["class_id"] = df["class_id"].astype(int)
    for col in ("exists", "included"):
        df[col] = df[col].astype(str).str.lower() == "true"
    return df


def load_included(path: Path = config.CUSTOM10_SAMPLES_PATH) -> pd.DataFrame:
    df = load_samples(path)
    return df[df["included"]].reset_index(drop=True)


def video_path_for(video_id: str) -> Path:
    return config.DATA_VIDEOS_DIR / f"{video_id}.mp4"


def self_recorded_status() -> dict:
    """Reports the state of the self-recorded dataset without assuming it
    exists. `available` is True only when the flag is on AND the manifest and
    at least one listed clip are really on disk."""
    enabled = config.SELF_RECORDED_ENABLED
    manifest = config.SELF_RECORDED_MANIFEST_PATH
    status = {
        "enabled": enabled,
        "manifest_path": str(manifest),
        "manifest_exists": manifest.exists(),
        "available": False,
        "clips": 0,
        "message": "",
    }
    if not enabled:
        status["message"] = "disabled (config.SELF_RECORDED_ENABLED is False); self-recorded data is not used"
        return status
    if not manifest.exists():
        status["message"] = f"enabled, but {manifest} does not exist - no self-recorded data has been uploaded"
        return status
    rows = load_self_recorded_rows()
    status["clips"] = len(rows)
    status["available"] = len(rows) > 0
    status["message"] = f"{len(rows)} self-recorded clip(s) found" if rows else "manifest present but lists no usable clip"
    return status


def load_self_recorded_rows() -> list[dict]:
    """Returns sample rows for self-recorded clips, or [] when the dataset is
    disabled or absent. Rows whose word is not one of the ten targets, or
    whose file is missing, are dropped rather than guessed at."""
    if not config.SELF_RECORDED_ENABLED or not config.SELF_RECORDED_MANIFEST_PATH.exists():
        return []
    manifest = pd.read_csv(config.SELF_RECORDED_MANIFEST_PATH, dtype=str, keep_default_na=False)
    required = {"video_id", "word", "signer_id", "video_path"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"{config.SELF_RECORDED_MANIFEST_PATH} is missing columns: {sorted(missing)}")

    rows = []
    for record in manifest.to_dict("records"):
        word = record["word"].strip().lower()
        word = "ok" if word == "okay" else word
        path = config.PROJECT_ROOT / record["video_path"]
        if word not in vocabulary.LABEL_TO_ID or not path.exists():
            continue
        rows.append(
            {
                "video_id": record["video_id"],
                "source": vocabulary.SOURCE_SELF_RECORDED,
                "gloss": word,
                "class_id": vocabulary.LABEL_TO_ID[word],
                "signer_id": record["signer_id"],
                "video_path": str(path),
                "split": SELF_RECORDED_SPLIT,
            }
        )
    return rows

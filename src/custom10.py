"""Sample-table access for the custom 10-word dataset (WLASL + ASL Citizen).

dataset/metadata/custom10_samples.csv is the single authoritative table: one
row per clip in dataset/manifest.csv, with the source annotation it was
mapped from, whether it is included, and why not if it isn't. It is written
by scripts/build_custom10_dataset.py; everything else only reads it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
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


def check_fused_tensors(split_df: pd.DataFrame, target_length: int) -> list[str]:
    """Opens every training tensor, mask and label file listed in split_df
    (non-excluded rows) and returns a list of problems - empty when all hold:

    * features exist, are (target_length, CUSTOM10_FEATURE_DIM) float32, finite
    * mask is (target_length,) bool with min(frames, target_length) leading
      True values and nothing after them
    * padded rows (mask False) are exactly zero
    * label JSON agrees with the split table on gloss, class_id and split,
      and its class_id matches src/vocabulary.py
    """
    problems = []
    rows = split_df[split_df["split"] != "excluded"]
    for row in rows.itertuples(index=False):
        vid = row.video_id
        paths = {
            "features": config.CUSTOM10_RAW_FACE_HAND_POSE_DIR / f"{vid}.npy",
            "mask": config.CUSTOM10_MASKS_DIR / f"{vid}.npy",
            "label": config.CUSTOM10_LABELS_DIR / f"{vid}.json",
        }
        missing = [k for k, p in paths.items() if not p.exists()]
        if missing:
            problems.append(f"{vid}: missing {missing}")
            continue
        x = np.load(paths["features"])
        m = np.load(paths["mask"])
        label = json.loads(paths["label"].read_text(encoding="utf-8"))
        if x.shape != (target_length, config.CUSTOM10_FEATURE_DIM) or x.dtype != np.float32:
            problems.append(f"{vid}: features {x.shape} {x.dtype}")
            continue
        if not np.isfinite(x).all():
            problems.append(f"{vid}: non-finite feature values")
        if m.shape != (target_length,) or m.dtype != bool:
            problems.append(f"{vid}: mask {m.shape} {m.dtype}")
            continue
        valid = min(int(label["frames"]), target_length)
        if not (m[:valid].all() and not m[valid:].any()):
            problems.append(f"{vid}: mask does not mark exactly the first {valid} frames")
        if x[~m].any():
            problems.append(f"{vid}: padded frames are not zero")
        if (label["gloss"], int(label["class_id"]), label["split"]) != (row.gloss, int(row.class_id), row.split):
            problems.append(f"{vid}: label file {label['gloss']}/{label['class_id']}/{label['split']} disagrees with split table")
        if vocabulary.LABEL_TO_ID.get(label["gloss"]) != int(label["class_id"]):
            problems.append(f"{vid}: class_id {label['class_id']} is not the vocabulary id of {label['gloss']!r}")
    return problems

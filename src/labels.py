"""WLASL gloss label lookup.

Replaces the How2Sign Milestone 3 label system (sentence/category text
parsed from How2Sign's CSV annotations, see the old project's
src/preprocessing/prepare_facial_labels.py) with a lookup against WLASL's
own metadata: video_id -> gloss.

Reads dataset/metadata/wlasl_metadata.csv (built by build_wlasl_metadata.py
from start_kit/WLASL_v0.3.json) rather than re-parsing the JSON directly, so
this always matches whatever the rest of the pipeline treats as the
authoritative video/gloss/split mapping.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from . import config


@dataclass(frozen=True)
class VideoLabel:
    video_id: str
    gloss: str
    signer_id: str
    split: str


def load_label_map(metadata_csv: Path = config.WLASL_METADATA_CSV) -> dict[str, VideoLabel]:
    """Loads dataset/metadata/wlasl_metadata.csv into a video_id -> VideoLabel
    map. Later rows win if a video_id appears more than once."""
    label_map: dict[str, VideoLabel] = {}
    with open(metadata_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            video_id = row["video_id"]
            label_map[video_id] = VideoLabel(
                video_id=video_id,
                gloss=row["gloss"],
                signer_id=row["signer_id"],
                split=row["split"],
            )
    return label_map


def get_label(video_id: str, metadata_csv: Path = config.WLASL_METADATA_CSV) -> VideoLabel:
    """Looks up a single video_id's gloss label. Raises KeyError if the
    video_id isn't present in the metadata CSV."""
    label_map = load_label_map(metadata_csv)
    if video_id not in label_map:
        raise KeyError(f"video_id {video_id!r} not found in {metadata_csv}")
    return label_map[video_id]

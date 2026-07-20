"""Copies WLASL300 video files from the SOURCE repo
(<external WLASL source repo>/dataset/videos) into this repo's
dataset/videos/, and writes dataset/metadata/dataset_version.json.

Only copies files not already present here (the WLASL100 subset - classes
0-99 - was already copied over in an earlier milestone and is left
untouched; this only adds the new classes 100-299 videos). Does not delete
or modify anything in the source repo, and does not touch WLASL100 processed
features/reports.

Usage:
    python scripts/copy_wlasl300_assets.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

# Points to a local clone of the external WLASL source repo (dxli94/WLASL),
# not part of this repository. Override with the WLASL_SOURCE_ROOT env var.
SOURCE_VIDEOS_DIR = Path(os.environ.get("WLASL_SOURCE_ROOT", "../WLASL")) / "dataset" / "videos"
METADATA_CSV = config.DATA_METADATA_DIR / "wlasl300_metadata.csv"
DATASET_VERSION_JSON = config.DATA_METADATA_DIR / "dataset_version.json"


def main() -> None:
    meta = pd.read_csv(METADATA_CSV, dtype=str)
    video_ids = meta["video_id"].tolist()

    copied = skipped_already_present = missing_at_source = 0

    config.DATA_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    for video_id in video_ids:
        dest = config.DATA_VIDEOS_DIR / f"{video_id}.mp4"
        if dest.exists():
            skipped_already_present += 1
            continue

        src = SOURCE_VIDEOS_DIR / f"{video_id}.mp4"
        if not src.exists():
            missing_at_source += 1
            continue

        shutil.copy2(src, dest)
        copied += 1

    # Refresh exists against the target repo now that files have been copied.
    meta["exists"] = meta["video_id"].apply(lambda vid: (config.DATA_VIDEOS_DIR / f"{vid}.mp4").is_file())
    meta.to_csv(METADATA_CSV, index=False)

    total_present = int(meta["exists"].sum())
    unique_classes_present = meta.loc[meta["exists"], "class_id"].nunique()

    version_info = {
        "dataset": "WLASL300",
        "classes": 300,
        "classes_with_data": unique_classes_present,
        "source": "WLASL",
        "date": date.today().isoformat(),
        "total_instances_in_metadata": len(meta),
        "videos_present": total_present,
    }
    DATASET_VERSION_JSON.write_text(json.dumps(version_info, indent=2), encoding="utf-8")

    print("=" * 60)
    print("WLASL300 ASSET COPY (SOURCE -> target repo dataset/videos)")
    print("=" * 60)
    print(f"Newly copied:            {copied}")
    print(f"Already present:         {skipped_already_present}")
    print(f"Missing at source:       {missing_at_source}")
    print(f"Total videos present:    {total_present} / {len(meta)}")
    print(f"Classes with >=1 video:  {unique_classes_present}")
    print("=" * 60)
    print(f"Updated metadata: {METADATA_CSV}")
    print(f"Dataset version:  {DATASET_VERSION_JSON}")


if __name__ == "__main__":
    main()

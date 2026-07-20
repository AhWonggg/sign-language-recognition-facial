"""Builds dataset/metadata/wlasl300_metadata.csv - the WLASL300 dataset
manifest (Milestone: WLASL100 -> WLASL300 scale-up).

WLASL300 is defined as classes 0-299 of the canonical WLASL benchmark
ordering (<WLASL source repo>/code/I3D/preprocess/wlasl_class_list.txt,
the same ordering nslt_300.json uses), NOT an arbitrary "first 300 glosses"
cut - this keeps the subset reproducible and comparable to published WLASL
benchmarks. Classes 0-99 are exactly the existing WLASL100 subset, so
WLASL300 is a strict superset (this script does not touch WLASL100 data).

Each row preserves the original WLASL video_id, gloss, signer_id and the
dataset's own train/val/test split (kept only for reference - Milestone
Phase 7 builds a separate signer-safe split for actual training) plus a
yt-dlp source url for reproducibility. `exists` is checked live against the
video directory - re-run this script any time after downloading more videos
to refresh it.

Usage:
    python scripts/build_wlasl300_metadata.py
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Points to a local clone of the external WLASL source repo (dxli94/WLASL),
# not part of this repository. Override with the WLASL_SOURCE_ROOT env var.
SOURCE_ROOT = Path(os.environ.get("WLASL_SOURCE_ROOT", "../WLASL"))

CLASS_LIST_PATH = SOURCE_ROOT / "code" / "I3D" / "preprocess" / "wlasl_class_list.txt"
WLASL_JSON_PATH = SOURCE_ROOT / "start_kit" / "WLASL_v0.3.json"

TARGET_CLASSES = 300

# Checked against the SOURCE videos dir (where downloads land first, per the
# migration plan's Phase 3->Phase 5 flow). Re-run after Phase 5 copies files
# into dataset/videos/ here to refresh `exists` against the target repo instead.
VIDEOS_DIR_FOR_EXISTS_CHECK = SOURCE_ROOT / "dataset" / "videos"

OUTPUT_CSV = PROJECT_ROOT / "dataset" / "metadata" / "wlasl300_metadata.csv"


def load_class_list() -> dict[str, int]:
    class_of_gloss: dict[str, int] = {}
    with open(CLASS_LIST_PATH, encoding="utf-8") as f:
        for line in f:
            cid_str, gloss = line.rstrip("\n").split("\t")
            class_of_gloss[gloss] = int(cid_str)
    return class_of_gloss


def main() -> None:
    class_of_gloss = load_class_list()
    target_glosses = {g for g, cid in class_of_gloss.items() if cid < TARGET_CLASSES}

    with open(WLASL_JSON_PATH, encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for item in data:
        gloss = item["gloss"]
        if gloss not in target_glosses:
            continue
        class_id = class_of_gloss[gloss]

        for instance in item["instances"]:
            video_id = instance["video_id"]
            video_path = VIDEOS_DIR_FOR_EXISTS_CHECK / f"{video_id}.mp4"
            rows.append({
                "video_id": video_id,
                "gloss": gloss,
                "class_id": class_id,
                "signer_id": instance.get("signer_id"),
                "wlasl_original_split": instance.get("split"),
                "url": instance.get("url"),
                "video_path": f"dataset/videos/{video_id}.mp4",
                "exists": video_path.is_file(),
                "dataset_version": "WLASL300",
            })

    rows.sort(key=lambda r: (r["class_id"], r["video_id"]))

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    downloaded = sum(1 for r in rows if r["exists"])
    unique_classes = len({r["class_id"] for r in rows})
    unique_signers = len({r["signer_id"] for r in rows})

    print("=" * 60)
    print("WLASL300 METADATA BUILD")
    print("=" * 60)
    print(f"Classes:            {unique_classes} (target {TARGET_CLASSES})")
    print(f"Total instances:    {total}")
    print(f"Downloaded so far:  {downloaded} ({downloaded / total:.1%})")
    print(f"Missing:            {total - downloaded}")
    print(f"Unique signers:     {unique_signers}")
    print(f"Saved: {OUTPUT_CSV}")
    print("=" * 60)


if __name__ == "__main__":
    main()

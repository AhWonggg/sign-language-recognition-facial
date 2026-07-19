"""Regenerates the `exists` column in dataset/metadata/wlasl_metadata.csv from
actual filesystem state.

The current CSV's `exists` column was computed before downloads finished (it
reads True for only 1 row out of 21,083 - see the note in
scripts/validate_subset_extraction.py, sample_video_ids()) and no longer
reflects which videos are actually present in dataset/videos/. This script
does not trust that stale value: for every row it checks `video_path` on
disk directly and writes a fresh exists column.

Does not modify wlasl_metadata.csv in place - writes a new file so the
original stays available for comparison.

Usage:
    python scripts/update_wlasl_metadata_exists.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

OUTPUT_CSV = config.DATA_METADATA_DIR / "wlasl_metadata_updated.csv"


def main() -> None:
    df = pd.read_csv(config.WLASL_METADATA_CSV, dtype=str)

    stale_true = int((df["exists"] == "True").sum())

    def check_exists(video_path: str) -> bool:
        path = config.PROJECT_ROOT / Path(video_path.replace("\\", "/"))
        return path.is_file()

    df["exists"] = df["video_path"].apply(check_exists)

    total_rows = len(df)
    downloaded = int(df["exists"].sum())
    missing = total_rows - downloaded

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    print("=" * 60)
    print("WLASL METADATA exists COLUMN UPDATE")
    print("=" * 60)
    print(f"Total metadata rows:  {total_rows}")
    print(f"Downloaded videos:    {downloaded}")
    print(f"Missing videos:       {missing}")
    print(f"(stale CSV previously reported {stale_true} row(s) as exists=True)")
    print("=" * 60)
    print(f"Saved: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()

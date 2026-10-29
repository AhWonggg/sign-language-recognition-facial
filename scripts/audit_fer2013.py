"""F1/F2 of the FER-2013 affect pilot: inventory, integrity check, duplicate
detection and the authoritative per-image manifest.

Reads every image under FER2013_ROOT (--root) and never writes there. Writes
to outputs/fer2013/:
* manifest.csv        - one row per image: relpath, split, source_class,
                        label, label_id (-1 = excluded class), width, height,
                        mode, sha256 (of decoded pixels), dup_group,
                        excluded_reason ("" = used by the pilot)
* inventory.csv       - counts per split x class: files, unreadable,
                        excluded class, duplicates removed, kept
* duplicates.csv      - every image that shares its pixels with another
* near_duplicates.csv - images with equal difference hashes but different
                        pixels across splits (report only - nothing dropped)
* audit_report.json   - totals, split-size check, image formats, duplicate
                        and blank-image statistics

Label mapping: src/fer_labels.py. Duplicate policy: src/fer2013_data.py.

Usage:
    FER2013_ROOT="<path to FER-2013 Dataset>" python scripts/audit_fer2013.py
    python scripts/audit_fer2013.py --root "<path to FER-2013 Dataset>"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from tqdm import tqdm

from src import config, fer2013_data, fer_labels

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Sizes of the original fer2013.csv Usage splits (Training / PublicTest /
# PrivateTest). Matching them is consistent with train/val/test being those
# splits; without the original csv it can't be proven image by image.
ORIGINAL_SPLIT_SIZES = {"train": 28709, "val": 3589, "test": 3589}
BLANK_STD_THRESHOLD = 2.0  # pixel std below this = (near-)uniform image

MANIFEST_COLUMNS = [
    "relpath", "split", "source_class", "label", "label_id",
    "width", "height", "mode", "sha256", "dup_group", "excluded_reason",
]


def scan(root: Path) -> pd.DataFrame:
    for split in fer_labels.SPLITS:
        found = sorted(p.name for p in (root / split).iterdir() if p.is_dir())
        if tuple(found) != fer_labels.SOURCE_CLASSES:
            raise SystemExit(f"{root / split}: expected class folders {fer_labels.SOURCE_CLASSES}, found {found}")
    paths = sorted(p for split in fer_labels.SPLITS for p in (root / split).glob("*/*") if p.is_file())
    rows = []
    for path in tqdm(paths, desc="Reading images"):
        split, source_class = path.parent.parent.name, path.parent.name
        label = fer_labels.source_class_to_label(source_class)
        row = {
            "relpath": path.relative_to(root).as_posix(),
            "split": split,
            "source_class": source_class,
            "label": label or "",
            "label_id": fer_labels.LABEL_TO_ID[label] if label else -1,
            "width": 0, "height": 0, "mode": "", "sha256": "",
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "dhash": "", "pixel_std": float("nan"),
            "excluded_reason": "",
        }
        try:
            pixels, mode = fer2013_data.load_greyscale(path)
        except Exception as exc:  # corrupt / not an image
            row["excluded_reason"] = "unreadable"
            logger.warning("Unreadable %s: %s", row["relpath"], exc)
            rows.append(row)
            continue
        row.update(
            height=pixels.shape[0], width=pixels.shape[1], mode=mode,
            sha256=fer2013_data.pixel_sha256(pixels), dhash=fer2013_data.dhash(pixels),
            pixel_std=float(pixels.std()),
        )
        if (row["width"], row["height"]) != fer2013_data.EXPECTED_SIZE:
            row["excluded_reason"] = "bad_shape"
        elif label is None:
            row["excluded_reason"] = "excluded_class"
        rows.append(row)
    return pd.DataFrame(rows)


def near_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose dhash matches an image with different pixels in another split."""
    hashed = df[df["dhash"] != ""]
    groups = hashed.groupby("dhash").filter(lambda g: g["sha256"].nunique() > 1 and g["split"].nunique() > 1)
    return groups.sort_values(["dhash", "split", "relpath"])[["dhash", "relpath", "split", "source_class", "sha256", "pixel_std"]]


def build_report(df: pd.DataFrame, near: pd.DataFrame, root: Path) -> dict:
    split_sizes = df["split"].value_counts().to_dict()
    dups = df[df["dup_group"] >= 0]
    by_group = dups.groupby("dup_group")
    blank = df[df["pixel_std"] < BLANK_STD_THRESHOLD]
    kept = df[df["excluded_reason"] == ""]
    return {
        "dataset_root_name": root.name,
        "total_files": len(df),
        "split_sizes": split_sizes,
        "matches_original_split_sizes": split_sizes == ORIGINAL_SPLIT_SIZES,
        "original_split_sizes": ORIGINAL_SPLIT_SIZES,
        "image_formats": {f"{w}x{h} {m}": n for (w, h, m), n in Counter(zip(df["width"], df["height"], df["mode"])).items()},
        "unreadable": int((df["excluded_reason"] == "unreadable").sum()),
        "duplicates": {
            "groups": int(dups["dup_group"].nunique()),
            "images_in_groups": len(dups),
            "groups_spanning_splits": int((by_group["split"].nunique() > 1).sum()),
            "groups_with_conflicting_classes": int((by_group["source_class"].nunique() > 1).sum()),
            "groups_pixel_equal_but_bytes_differ": int((by_group["file_sha256"].nunique() > 1).sum()),
            "within_test_groups": int((dups[dups["split"] == "test"].groupby("dup_group").size() > 1).sum()),
        },
        "near_duplicate_rows_across_splits": len(near),
        "blank_images": {
            "std_threshold": BLANK_STD_THRESHOLD,
            "count_by_split": blank["split"].value_counts().to_dict(),
            "examples": blank["relpath"].head(10).tolist(),
            "note": "Reported only; not removed (no approved policy for non-face images).",
        },
        "excluded_by_reason_and_split": {
            reason: g["split"].value_counts().to_dict() for reason, g in df[df["excluded_reason"] != ""].groupby("excluded_reason")
        },
        "kept_by_split_and_label": {split: g["label"].value_counts().sort_index().to_dict() for split, g in kept.groupby("split")},
        "label_set": list(fer_labels.AFFECT_LABELS),
        "excluded_classes": list(fer_labels.EXCLUDED_SOURCE_CLASSES),
    }


def inventory(df: pd.DataFrame) -> pd.DataFrame:
    reason = df["excluded_reason"]
    table = df.assign(
        unreadable=reason.eq("unreadable"),
        excluded_class=reason.eq("excluded_class"),
        duplicates_removed=reason.str.contains("duplicate"),
        kept=reason.eq(""),
    ).groupby(["split", "source_class"], sort=False).agg(
        files=("relpath", "size"), unreadable=("unreadable", "sum"), excluded_class=("excluded_class", "sum"),
        duplicates_removed=("duplicates_removed", "sum"), kept=("kept", "sum"),
    ).reset_index()
    table["split"] = pd.Categorical(table["split"], fer_labels.SPLITS, ordered=True)
    return table.sort_values(["split", "source_class"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=config.FER2013_ROOT)
    parser.add_argument("--output-dir", type=Path, default=config.FER2013_OUTPUT_DIR)
    args = parser.parse_args()
    if not (args.root / "train").is_dir():
        raise SystemExit(f"FER-2013 not found at {args.root} - pass --root or set FER2013_ROOT.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = fer2013_data.apply_duplicate_policy(scan(args.root))
    near = near_duplicates(df)
    report = build_report(df, near, args.root)

    df[MANIFEST_COLUMNS].to_csv(args.output_dir / "manifest.csv", index=False)
    inventory(df).to_csv(args.output_dir / "inventory.csv", index=False)
    df[df["dup_group"] >= 0].sort_values(["dup_group", "split", "relpath"])[
        ["dup_group", "sha256", "relpath", "split", "source_class", "excluded_reason"]
    ].to_csv(args.output_dir / "duplicates.csv", index=False)
    near.to_csv(args.output_dir / "near_duplicates.csv", index=False)
    (args.output_dir / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info("Split sizes %s (original sizes match: %s)", report["split_sizes"], report["matches_original_split_sizes"])
    logger.info("Duplicates: %s", report["duplicates"])
    logger.info("Excluded: %s", report["excluded_by_reason_and_split"])
    logger.info("Kept: %s", report["kept_by_split_and_label"])
    logger.info("Wrote manifest, inventory and reports to %s", args.output_dir)


if __name__ == "__main__":
    main()

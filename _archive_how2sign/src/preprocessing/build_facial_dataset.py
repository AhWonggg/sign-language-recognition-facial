"""Milestone 3, Phase 2: builds the single authoritative Milestone 3 dataset
manifest by joining every manifest Milestones 1-2 already produced.

Input:  data/metadata/clip_manifest.csv            (VIDEO_ID, SENTENCE, CATEGORY, clip_path)
        data/metadata/facial_landmark_manifest.csv (detection_rate, total_frames)
        data/metadata/facial_feature_manifest.csv  (feature extraction status)
        data/metadata/facial_clean_feature_manifest.csv (final (frames, 20) files)
Output: data/metadata/facial_dataset_manifest.csv
        reports/preprocessing/facial_dataset_manifest_summary.txt

This is the *master* manifest: later Milestone 3 stages (validation, label
mapping, splitting) load it, add their own columns, and save it back in
place - so there is always exactly one authoritative Milestone 3 manifest,
never a set of forked, drifting copies.

Label note: `label_text` is How2Sign's CATEGORY column - a *heuristic*,
keyword-based sentence-type label (QUESTION/NEGATIVE/POSITIVE/NEUTRAL)
assigned by src/preprocessing/filter_how2sign.py from the English sentence
text during Milestone 1 dataset curation. It is NOT a manually annotated
sign-language gloss and NOT a ground-truth facial-expression label - see
docs/facial_expression_label_definition.md and the Milestone 3 report for
the full label-source discussion. `original_sentence` (SENTENCE) is kept for
reference only: it is near-unique per clip and unsuitable as a
classification target (see prepare_facial_labels.py).

No signer_id field exists anywhere in the source data, and How2Sign's VIDEO_ID
is NOT a verified signer identity - it is only a source-recording grouping
key (clips cut from the same original video). `video_group_id` (= VIDEO_ID)
is named accordingly and is the grouping key the dataset split (Phase 11)
uses to prevent clips from the same source video crossing a split boundary.
This prevents source-video leakage; it does NOT prevent signer-level
leakage, since the same signer could in principle appear across multiple
different VIDEO_IDs with no way to detect that from this repository's data
(see Milestone 3 audit report, Finding 3).

Usage:
    python -m src.preprocessing.build_facial_dataset
"""

from __future__ import annotations

import argparse
import datetime
import logging
from pathlib import Path

import pandas as pd

from src import config

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Column order for the master manifest. Populated incrementally: this module
# fills through `original_sentence`/`label_text`; later phases fill the rest.
MASTER_MANIFEST_COLUMNS = [
    "sample_id",
    "clip_id",
    "video_id",
    "source_video_id",
    "video_group_id",
    "clip_path",
    "landmark_path",
    "feature_file",
    "feature_path",
    "number_of_frames",
    "number_of_features",
    "face_detected_frames",
    "missing_face_frames",
    "detection_rate",
    "original_sentence",
    "label_text",
    "clean_label",
    "encoded_label",
    "expression_category",
    "expression_category_id",
    "heuristic_expression_category",
    "split",
    "quality_status",
    "exclusion_reason",
]

_DEFAULTS = {
    "clean_label": "",
    "encoded_label": -1,
    "expression_category": "unknown_or_unlabelled",
    "expression_category_id": -1,
    "heuristic_expression_category": "",
    "split": "unassigned",
    "quality_status": "pending_validation",
    "exclusion_reason": "",
}


def _clip_id_from_path(clip_path: str) -> str:
    """clip_manifest.csv rows don't carry a clip_id column directly - the
    clip filename stem (e.g. "-0FA6OhxZSE_74.77_78.05") is authoritative
    instead of reformatting VIDEO_ID/START_TIME/END_TIME ourselves, since the
    on-disk filenames use zero-padded seconds (e.g. "27.60") that don't
    always match the raw CSV float (27.6)."""
    return Path(clip_path).stem


def load_clip_manifest(path: Path = config.CLIP_MANIFEST_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Clip manifest not found: {path}")
    df = pd.read_csv(path)
    df["clip_id"] = df["clip_path"].apply(_clip_id_from_path)
    return df


def load_csv_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    return pd.read_csv(path)


def build_master_manifest(
    clip_manifest_path: Path = config.CLIP_MANIFEST_PATH,
    landmark_manifest_path: Path = config.FACIAL_LANDMARK_MANIFEST_PATH,
    feature_manifest_path: Path = config.FACIAL_FEATURE_MANIFEST_PATH,
    clean_manifest_path: Path = config.FACIAL_CLEAN_FEATURE_MANIFEST_PATH,
) -> tuple[pd.DataFrame, dict]:
    """Joins the four Milestone 1/2 manifests on clip_id and returns the
    master Milestone 3 manifest plus a diagnostics dict describing matched /
    unmatched / duplicate records (Phase 2 requirements)."""
    clips = load_clip_manifest(clip_manifest_path)
    landmarks = load_csv_manifest(landmark_manifest_path)
    features = load_csv_manifest(feature_manifest_path)
    clean = load_csv_manifest(clean_manifest_path)

    diagnostics: dict = {}

    diagnostics["duplicate_clip_ids_in_clip_manifest"] = int(clips["clip_id"].duplicated().sum())
    diagnostics["duplicate_clip_ids_in_clean_manifest"] = int(clean["clip_id"].duplicated().sum())
    diagnostics["duplicate_clean_feature_paths"] = int(clean["clean_feature_path"].duplicated().sum())

    clip_ids_in_clips = set(clips["clip_id"])
    clip_ids_in_clean = set(clean["clip_id"])
    clean_dir_clip_ids = {p.stem for p in Path(config.FACIAL_CLEAN_FEATURES_DIR).glob("*.npy")}

    diagnostics["clips_without_clean_feature_record"] = sorted(clip_ids_in_clips - clip_ids_in_clean)
    diagnostics["clean_records_without_clip_manifest_row"] = sorted(clip_ids_in_clean - clip_ids_in_clips)
    diagnostics["clean_feature_files_without_manifest_record"] = sorted(clean_dir_clip_ids - clip_ids_in_clean)
    diagnostics["clean_manifest_records_without_feature_file"] = sorted(clip_ids_in_clean - clean_dir_clip_ids)

    landmarks_slim = landmarks[["clip_id", "total_frames", "detected_frames", "detection_rate"]].rename(
        columns={"total_frames": "lm_total_frames", "detected_frames": "lm_detected_frames"}
    )
    features_slim = features[["clip_id", "status"]].rename(columns={"status": "feature_extraction_status"})
    clean_slim = clean[
        ["clip_id", "clean_feature_path", "number_of_frames", "number_of_features", "status"]
    ].rename(columns={"status": "cleaning_status"})

    merged = clips.merge(clean_slim, on="clip_id", how="inner")
    merged = merged.merge(landmarks_slim, on="clip_id", how="left")
    merged = merged.merge(features_slim, on="clip_id", how="left")

    merged["face_detected_frames"] = merged["lm_detected_frames"]
    merged["missing_face_frames"] = merged["lm_total_frames"] - merged["lm_detected_frames"]

    out = pd.DataFrame()
    out["sample_id"] = merged["clip_id"]
    out["clip_id"] = merged["clip_id"]
    out["video_id"] = merged["VIDEO_ID"]
    out["source_video_id"] = merged["VIDEO_ID"]
    out["video_group_id"] = merged["VIDEO_ID"]
    out["clip_path"] = merged["clip_path"]
    out["landmark_path"] = merged["clip_id"].apply(lambda c: str(config.FACIAL_LANDMARKS_DIR / f"{c}.npy"))
    out["feature_file"] = merged["clean_feature_path"].apply(lambda p: Path(p).name)
    out["feature_path"] = merged["clean_feature_path"]
    out["number_of_frames"] = merged["number_of_frames"]
    out["number_of_features"] = merged["number_of_features"]
    out["face_detected_frames"] = merged["face_detected_frames"]
    out["missing_face_frames"] = merged["missing_face_frames"]
    out["detection_rate"] = merged["detection_rate"]
    out["original_sentence"] = merged["SENTENCE"]
    out["label_text"] = merged["CATEGORY"]

    for col, default in _DEFAULTS.items():
        out[col] = default

    out = out[MASTER_MANIFEST_COLUMNS].sort_values("clip_id").reset_index(drop=True)

    diagnostics["total_clip_manifest_rows"] = len(clips)
    diagnostics["total_clean_manifest_rows"] = len(clean)
    diagnostics["matched_rows"] = len(out)
    diagnostics["missing_label"] = int(out["label_text"].isna().sum() + (out["label_text"] == "").sum())
    diagnostics["missing_detection_rate"] = int(out["detection_rate"].isna().sum())

    return out, diagnostics


def save_master_manifest(df: pd.DataFrame, path: Path = config.FACIAL_DATASET_MANIFEST_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_master_manifest(path: Path = config.FACIAL_DATASET_MANIFEST_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Master manifest not found: {path}\nRun `python -m src.preprocessing.build_facial_dataset` first."
        )
    return pd.read_csv(path)


def write_summary(diagnostics: dict, manifest: pd.DataFrame, summary_path: Path) -> None:
    lines: list[str] = []
    lines.append("=== Milestone 3 Dataset Manifest Summary (Phase 2) ===")
    lines.append(f"Generated: {datetime.datetime.now().isoformat(timespec='seconds')}")
    lines.append("")
    lines.append("--- Source manifests ---")
    lines.append(f"clip_manifest.csv rows: {diagnostics['total_clip_manifest_rows']}")
    lines.append(f"facial_clean_feature_manifest.csv rows: {diagnostics['total_clean_manifest_rows']}")
    lines.append("")
    lines.append("--- Join result ---")
    lines.append(f"Matched samples (in master manifest): {diagnostics['matched_rows']}")
    lines.append(f"Clip-manifest rows with no clean-feature record: {len(diagnostics['clips_without_clean_feature_record'])}")
    lines.append(f"Clean-feature records with no clip-manifest row: {len(diagnostics['clean_records_without_clip_manifest_row'])}")
    lines.append(f"Clean .npy files with no manifest record: {len(diagnostics['clean_feature_files_without_manifest_record'])}")
    lines.append(f"Clean manifest records with no .npy file on disk: {len(diagnostics['clean_manifest_records_without_feature_file'])}")
    lines.append("")
    lines.append("--- Integrity checks ---")
    lines.append(f"Duplicate clip_id in clip_manifest.csv: {diagnostics['duplicate_clip_ids_in_clip_manifest']}")
    lines.append(f"Duplicate clip_id in facial_clean_feature_manifest.csv: {diagnostics['duplicate_clip_ids_in_clean_manifest']}")
    lines.append(f"Duplicate clean_feature_path values: {diagnostics['duplicate_clean_feature_paths']}")
    lines.append(f"Samples missing a usable label_text: {diagnostics['missing_label']}")
    lines.append(f"Samples missing a detection_rate: {diagnostics['missing_detection_rate']}")
    lines.append("")
    for label, key in (
        ("Clip-manifest rows with no clean-feature record", "clips_without_clean_feature_record"),
        ("Clean-feature records with no clip-manifest row", "clean_records_without_clip_manifest_row"),
        ("Clean .npy files with no manifest record", "clean_feature_files_without_manifest_record"),
        ("Clean manifest records with no .npy file on disk", "clean_manifest_records_without_feature_file"),
    ):
        ids = diagnostics[key]
        if not ids:
            continue
        lines.append(f"[{label}]")
        for clip_id in ids:
            lines.append(f"  {clip_id}")
        lines.append("")

    summary_path = Path(summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Milestone 3 master dataset manifest")
    parser.add_argument("--output", default=str(config.FACIAL_DATASET_MANIFEST_PATH))
    parser.add_argument("--summary", default=str(config.DATASET_MANIFEST_SUMMARY_PATH))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest, diagnostics = build_master_manifest()
    save_master_manifest(manifest, Path(args.output))
    write_summary(diagnostics, manifest, Path(args.summary))

    print(f"Master manifest: {len(manifest)} samples -> {args.output}")
    print(
        f"Unmatched: {len(diagnostics['clips_without_clean_feature_record'])} clip rows without features, "
        f"{len(diagnostics['clean_feature_files_without_manifest_record'])} orphan feature files"
    )
    print(f"Summary saved to {args.summary}")


if __name__ == "__main__":
    main()

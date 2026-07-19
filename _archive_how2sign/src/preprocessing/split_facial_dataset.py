"""Milestone 3, Phase 11: reproducible, leakage-free train/validation/test split.

Splitting strategy (documented, see module docstring requirements):
  1. Excluded samples (quality_status == "excluded") are never split - they
     are dropped from all three manifests entirely (Phase 3 already
     documented why each was excluded).
  2. Every remaining sample is grouped by `video_group_id` (How2Sign
     VIDEO_ID - the source-recording each clip was cut from; no signer_id
     field exists in this repository's source data, and VIDEO_ID is NOT a
     verified signer identity - see build_facial_dataset.py). A whole group
     is assigned to exactly one split, so no source video ever crosses a
     split boundary. This prevents SOURCE-VIDEO leakage. It does not and
     cannot prevent signer-level leakage (the same signer could appear in
     more than one VIDEO_ID with no way to detect that here) - see the
     Milestone 3 audit report, Finding 3, for the full caveat.
  3. Within that constraint, groups are assigned with a greedy deficit-filling
     heuristic that tries to match each split's target class distribution
     (label_text / encoded_label) as closely as group-level granularity
     allows - a full per-sample stratified split isn't possible without
     breaking the group constraint. This is a reproducible group-aware
     *approximate* stratified split, not an exact one; see
     dataset_split_summary.csv for how close the achieved ratios land.

random_seed = 42 (config.RANDOM_SEED), ratios 70/15/15 (config.TRAIN_RATIO /
VALIDATION_RATIO / TEST_RATIO) unless overridden on the CLI.

Input:  data/metadata/facial_dataset_manifest.csv (must already have
        quality_status and clean_label/encoded_label populated - run
        validate_facial_dataset.py and prepare_facial_labels.py first)
Output: data/metadata/train_manifest.csv
        data/metadata/validation_manifest.csv
        data/metadata/test_manifest.csv
        data/metadata/dataset_split_summary.csv
        data/metadata/facial_dataset_manifest.csv rewritten in place with the
        `split` column filled in ("train"/"validation"/"test"/"excluded").

Usage:
    python -m src.preprocessing.split_facial_dataset
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.preprocessing.build_facial_dataset import load_master_manifest, save_master_manifest

SPLIT_EXCLUDED = "excluded"


def group_stratified_split(
    df: pd.DataFrame,
    group_col: str,
    label_col: str,
    ratios: dict[str, float],
    seed: int = config.RANDOM_SEED,
) -> dict[str, str]:
    """Assigns every value of `group_col` to exactly one split key from
    `ratios`, greedily filling whichever split is furthest below its target
    count for the group's label composition. Deterministic given `seed`.
    Returns {group_value: split_name}."""
    rng = np.random.RandomState(seed)
    groups = df.groupby(group_col)
    group_ids = list(groups.groups.keys())
    order = rng.permutation(len(group_ids))
    group_ids = [group_ids[i] for i in order]
    # Largest groups first so big video groups get first pick of the split
    # that needs them most; remaining shuffle order breaks ties.
    group_ids.sort(key=lambda g: -len(groups.get_group(g)))

    labels = sorted(df[label_col].unique())
    total_counts = df[label_col].value_counts()
    targets = {split: {lbl: total_counts.get(lbl, 0) * ratio for lbl in labels} for split, ratio in ratios.items()}
    current = {split: dict.fromkeys(labels, 0) for split in ratios}
    size_targets = {split: len(df) * ratio for split, ratio in ratios.items()}
    current_size = dict.fromkeys(ratios, 0)

    assignment: dict[str, str] = {}
    for g in group_ids:
        gdf = groups.get_group(g)
        cat_counts = gdf[label_col].value_counts()
        best_split, best_score = None, None
        for split in ratios:
            label_deficit = sum(targets[split].get(lbl, 0) - current[split].get(lbl, 0) for lbl in cat_counts.index)
            size_deficit = size_targets[split] - current_size[split]
            score = label_deficit + 0.1 * size_deficit
            if best_score is None or score > best_score:
                best_score, best_split = score, split
        assignment[g] = best_split
        for lbl, cnt in cat_counts.items():
            current[best_split][lbl] = current[best_split].get(lbl, 0) + cnt
        current_size[best_split] += len(gdf)

    return assignment


def assign_splits(
    manifest: pd.DataFrame,
    train_ratio: float = config.TRAIN_RATIO,
    validation_ratio: float = config.VALIDATION_RATIO,
    test_ratio: float = config.TEST_RATIO,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    total_ratio = train_ratio + validation_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    manifest = manifest.copy()
    accepted = manifest[manifest["quality_status"] != "excluded"].copy()

    ratios = {"train": train_ratio, "validation": validation_ratio, "test": test_ratio}
    group_assignment = group_stratified_split(accepted, "video_group_id", "clean_label", ratios, seed=seed)

    manifest["split"] = SPLIT_EXCLUDED
    accepted_split = accepted["video_group_id"].map(group_assignment)
    manifest.loc[accepted.index, "split"] = accepted_split.values
    return manifest


def verify_no_leakage(manifest: pd.DataFrame) -> None:
    """Raises if any video_group_id group or sample_id appears in more than
    one non-excluded split - the hard requirement Phase 11 exists to satisfy."""
    accepted = manifest[manifest["split"] != SPLIT_EXCLUDED]

    dup_samples = accepted["sample_id"].duplicated().sum()
    if dup_samples:
        raise AssertionError(f"{dup_samples} sample_id(s) appear more than once in the split manifests")

    group_split_counts = accepted.groupby("video_group_id")["split"].nunique()
    leaking_groups = group_split_counts[group_split_counts > 1]
    if not leaking_groups.empty:
        raise AssertionError(
            f"{len(leaking_groups)} video_group_id group(s) span more than one split: "
            f"{list(leaking_groups.index)}"
        )


def build_split_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    accepted = manifest[manifest["split"] != SPLIT_EXCLUDED]
    labels = sorted(accepted["clean_label"].unique())
    rows = []
    for split in ("train", "validation", "test"):
        subset = accepted[accepted["split"] == split]
        row = {
            "split": split,
            "num_samples": len(subset),
            "num_groups": subset["video_group_id"].nunique(),
            "pct_of_accepted": len(subset) / len(accepted) if len(accepted) else 0.0,
        }
        for label in labels:
            row[f"class_{label}"] = int((subset["clean_label"] == label).sum())
        rows.append(row)
    df = pd.DataFrame(rows)

    absent_classes = []
    for split in ("train", "validation", "test"):
        row = df[df["split"] == split].iloc[0]
        for label in labels:
            if row[f"class_{label}"] == 0:
                absent_classes.append((split, label))
    df.attrs["absent_classes"] = absent_classes
    df.attrs["excluded_samples"] = int((manifest["split"] == SPLIT_EXCLUDED).sum())
    return df


def save_split_manifests(manifest: pd.DataFrame) -> None:
    for split, path in (
        ("train", config.TRAIN_MANIFEST_PATH),
        ("validation", config.VALIDATION_MANIFEST_PATH),
        ("test", config.TEST_MANIFEST_PATH),
    ):
        subset = manifest[manifest["split"] == split]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        subset.to_csv(path, index=False)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split the Milestone 3 dataset into train/validation/test")
    parser.add_argument("--manifest", default=str(config.FACIAL_DATASET_MANIFEST_PATH))
    parser.add_argument("--train-ratio", type=float, default=config.TRAIN_RATIO)
    parser.add_argument("--validation-ratio", type=float, default=config.VALIDATION_RATIO)
    parser.add_argument("--test-ratio", type=float, default=config.TEST_RATIO)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = load_master_manifest(Path(args.manifest))

    manifest = assign_splits(
        manifest,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    verify_no_leakage(manifest)

    save_split_manifests(manifest)
    summary_df = build_split_summary(manifest)
    summary_df.to_csv(config.DATASET_SPLIT_SUMMARY_PATH, index=False)

    save_master_manifest(manifest, Path(args.manifest))

    print(summary_df.to_string(index=False))
    absent = summary_df.attrs["absent_classes"]
    if absent:
        print(f"Classes absent from a split: {absent}")
    else:
        print("Every class present in every split.")
    print(f"Excluded samples (no split): {summary_df.attrs['excluded_samples']}")
    print("No sample-ID duplication or source-video (video_group_id) leakage across splits (verified).")
    print(f"Split manifests saved under {config.DATA_METADATA_DIR}")
    print(f"Split summary saved to {config.DATASET_SPLIT_SUMMARY_PATH}")


if __name__ == "__main__":
    main()

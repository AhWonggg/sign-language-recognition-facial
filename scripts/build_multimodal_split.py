"""Builds a new, evaluation-aware train/val/test split over the extracted
WLASL100 corpus (dataset/metadata/full_extraction_log.csv, overall_status in
{ok, ok_face_flagged}) - intentionally NOT a reuse of the original WLASL
train/val/test assignment in dataset/metadata/wlasl_metadata_updated.csv,
which was not built to guarantee per-class val/test representation (see
reports/preprocessing/class_distribution_report.csv: 57/100 classes were
missing a split under the original assignment).

Split policy, per class, keyed on total extracted samples:
  - n <= 2:  "low_data" tier. Excluded from train/val/test entirely and
             flagged low_data_class=True; not counted in final metrics.
  - 3-4:     "train_test" tier. No validation split (too few samples to hold
             one out meaningfully); ~75/25 train/test.
  - >= 5:    "full" tier. 70/15/15 train/val/test, with val and test each
             guaranteed >= 1 sample (exact 70/15/15 only holds asymptotically
             at these small n; see split_summary.csv for achieved ratios).

Signer-leakage avoidance: within each class, every signer's samples are
assigned to exactly one split (a signer never appears in two splits for the
same gloss). Signers are greedily assigned to whichever split has the most
remaining target capacity (largest-remaining-first), then, if that leaves a
required split empty, the smallest suitable signer is moved over from the
most over-filled split. This project's data has enough unique signers per
class for this to fully avoid leakage (verified: 0 classes have fewer unique
signers than required non-empty splits) - the script still detects and flags
the case (signer_leakage_flag) in case that assumption changes with future
data.

Does not touch dataset/videos or dataset/processed, does not normalize
features, does not build tensors, does not train anything - see
the archived WLASL quality policy (docs/PROJECT_DOCUMENTATION.md §12.1) for the upstream quality gate this split
inherits (0 hard-fail / too-short clips in the extracted set).

Usage:
    python scripts/build_multimodal_split.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

NSLT_100_PATH = config.PROJECT_ROOT / "code" / "I3D" / "preprocess" / "nslt_100.json"
EXTRACTION_LOG_CSV = config.DATA_METADATA_DIR / "full_extraction_log.csv"
METADATA_CSV = config.DATA_METADATA_DIR / "wlasl_metadata_updated.csv"

SPLIT_CSV = config.DATA_METADATA_DIR / "multimodal_split.csv"
SUMMARY_CSV = config.DATA_METADATA_DIR / "split_summary.csv"

LOW_DATA_MAX = 2
NO_VAL_MAX = 4
RANDOM_SEED = 42  # only used to break exact ties deterministically


def load_gloss_to_class_id() -> dict[str, int]:
    with open(config.WLASL_JSON_PATH) as f:
        wlasl = json.load(f)
    vid_to_gloss = {
        str(inst["video_id"]).zfill(5): item["gloss"]
        for item in wlasl
        for inst in item["instances"]
    }
    with open(NSLT_100_PATH) as f:
        nslt = json.load(f)
    gloss_to_id: dict[str, int] = {}
    for vid, info in nslt.items():
        gloss = vid_to_gloss.get(vid.zfill(5))
        if gloss is not None:
            gloss_to_id[gloss] = info["action"][0]
    return gloss_to_id


def load_extracted_samples() -> pd.DataFrame:
    ext = pd.read_csv(EXTRACTION_LOG_CSV, dtype={"video_id": str})
    ext["video_id"] = ext["video_id"].str.zfill(5)
    ok = ext[ext["overall_status"].isin(["ok", "ok_face_flagged"])].copy()

    meta = pd.read_csv(METADATA_CSV, dtype={"video_id": str})
    meta["video_id"] = meta["video_id"].str.zfill(5)

    merged = ok.merge(meta[["video_id", "signer_id"]], on="video_id", how="left")
    if merged["signer_id"].isna().any():
        missing = merged.loc[merged["signer_id"].isna(), "video_id"].tolist()
        raise ValueError(f"video_ids missing signer_id after merge: {missing}")
    return merged


def targets_for(n: int) -> tuple[str, dict[str, int]] | tuple[str, None]:
    """Returns (tier, split target counts) for a class with n samples.
    tier in {"low_data", "train_test", "full"}; targets is None for
    low_data (excluded entirely)."""
    if n <= LOW_DATA_MAX:
        return "low_data", None
    if n <= NO_VAL_MAX:
        n_test = max(1, round(n * 0.25))
        return "train_test", {"train": n - n_test, "val": 0, "test": n_test}
    n_val = max(1, round(n * 0.15))
    n_test = max(1, round(n * 0.15))
    return "full", {"train": n - n_val - n_test, "val": n_val, "test": n_test}


def assign_signers_to_splits(
    signer_counts: pd.Series, targets: dict[str, int]
) -> tuple[dict, bool]:
    """Greedily assigns whole signers to splits (largest-remaining-target
    first), then patches any required split left empty by moving the
    smallest suitable signer over from the most over-filled split. Returns
    (signer -> split mapping, leakage_flag). leakage_flag is True only if
    even the patch step could not avoid splitting a single signer's samples
    across splits (not expected to trigger on this dataset - see module
    docstring - but checked explicitly rather than assumed)."""
    active_splits = [s for s, t in targets.items() if t > 0]
    signer_counts = signer_counts.sort_values(ascending=False, kind="stable")

    remaining = dict(targets)
    assignment: dict[str, str] = {}
    for signer, cnt in signer_counts.items():
        best_split = max(active_splits, key=lambda s: remaining[s])
        assignment[signer] = best_split
        remaining[best_split] -= cnt

    leakage = False
    missing = [s for s in active_splits if s not in set(assignment.values())]
    for ms in missing:
        by_split: dict[str, list[str]] = {}
        for sg, sp in assignment.items():
            by_split.setdefault(sp, []).append(sg)

        donors = [sp for sp in by_split if sp != ms and len(by_split[sp]) > 1]
        if donors:
            donor_split = max(donors, key=lambda sp: len(by_split[sp]))
            move_signer = min(by_split[donor_split], key=lambda sg: signer_counts[sg])
            assignment[move_signer] = ms
        else:
            # Not enough distinct signers to give every required split its
            # own signer without splitting one signer's rows. Not observed
            # in this dataset (see module docstring); flagged if it ever is.
            leakage = True

    return assignment, leakage


def build_split(samples: pd.DataFrame, gloss_to_id: dict[str, int]) -> pd.DataFrame:
    rows = []
    for gloss, grp in samples.groupby("gloss"):
        n = len(grp)
        tier, targets = targets_for(n)
        signer_counts = grp.groupby("signer_id").size()

        if tier == "low_data":
            for _, r in grp.iterrows():
                rows.append(
                    {
                        "video_id": r["video_id"],
                        "gloss": gloss,
                        "class_id": gloss_to_id[gloss],
                        "signer_id": r["signer_id"],
                        "total_class_samples": n,
                        "tier": tier,
                        "split": "excluded",
                        "low_data_class": True,
                        "signer_leakage_flag": False,
                    }
                )
            continue

        assignment, leakage = assign_signers_to_splits(signer_counts, targets)
        for _, r in grp.iterrows():
            rows.append(
                {
                    "video_id": r["video_id"],
                    "gloss": gloss,
                    "class_id": gloss_to_id[gloss],
                    "signer_id": r["signer_id"],
                    "total_class_samples": n,
                    "tier": tier,
                    "split": assignment[r["signer_id"]],
                    "low_data_class": False,
                    "signer_leakage_flag": leakage,
                }
            )

    df = pd.DataFrame(rows).sort_values(["class_id", "split", "signer_id"]).reset_index(drop=True)
    return df


def verify_no_leakage(df: pd.DataFrame) -> None:
    """Hard check: for every (gloss, signer) pair, samples must fall in
    exactly one split (excluded rows are not part of any split so are
    ignored)."""
    active = df[df["split"] != "excluded"]
    offenders = (
        active.groupby(["gloss", "signer_id"])["split"].nunique().loc[lambda s: s > 1]
    )
    if len(offenders):
        raise AssertionError(f"Signer leakage detected:\n{offenders}")


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    all_classes = df[["gloss", "class_id"]].drop_duplicates().set_index("gloss")
    rows = []

    for split in ["train", "val", "test", "excluded"]:
        sub = df[df["split"] == split]
        rows.append(
            {"metric": "class_count", "split": split, "gloss": "", "class_id": "",
             "value": sub["gloss"].nunique()}
        )
        rows.append(
            {"metric": "video_count", "split": split, "gloss": "", "class_id": "",
             "value": len(sub)}
        )

    low_data = df[df["low_data_class"]][["gloss", "class_id", "total_class_samples"]].drop_duplicates()
    for _, r in low_data.iterrows():
        rows.append(
            {"metric": "low_data_class", "split": "excluded", "gloss": r["gloss"],
             "class_id": r["class_id"], "value": r["total_class_samples"]}
        )

    non_excluded = df[df["split"] != "excluded"]
    tier_by_gloss = non_excluded.drop_duplicates("gloss").set_index("gloss")["tier"]
    required_splits = {
        "train_test": ["train", "test"],
        "full": ["train", "val", "test"],
    }
    for split in ["train", "val", "test"]:
        present = set(non_excluded.loc[non_excluded["split"] == split, "gloss"])
        # Only classes whose tier actually targets this split count as "missing"
        # if absent - train_test-tier classes never target val by design.
        expected = {g for g, tier in tier_by_gloss.items() if split in required_splits[tier]}
        missing = sorted(expected - present)
        for gloss in missing:
            rows.append(
                {"metric": "missing_class_in_split", "split": split, "gloss": gloss,
                 "class_id": all_classes.loc[gloss, "class_id"], "value": 1}
            )

    leaking = df[df["signer_leakage_flag"]][["gloss", "class_id"]].drop_duplicates()
    for _, r in leaking.iterrows():
        rows.append(
            {"metric": "signer_leakage_flag", "split": "", "gloss": r["gloss"],
             "class_id": r["class_id"], "value": 1}
        )

    return pd.DataFrame(rows)


def main() -> None:
    gloss_to_id = load_gloss_to_class_id()
    samples = load_extracted_samples()
    df = build_split(samples, gloss_to_id)
    verify_no_leakage(df)

    SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SPLIT_CSV, index=False)

    summary = build_summary(df)
    summary.to_csv(SUMMARY_CSV, index=False)

    print("=" * 60)
    print("MULTIMODAL SPLIT (evaluation-aware, not WLASL original)")
    print("=" * 60)
    for split in ["train", "val", "test", "excluded"]:
        sub = df[df["split"] == split]
        print(f"{split:10s} classes={sub['gloss'].nunique():3d}  videos={len(sub):4d}")
    n_leak = df["signer_leakage_flag"].sum()
    print(f"Signer leakage flagged rows: {n_leak}")
    print("=" * 60)
    print(f"Split:   {SPLIT_CSV}")
    print(f"Summary: {SUMMARY_CSV}")


if __name__ == "__main__":
    main()

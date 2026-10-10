"""Builds the sample table, split and label maps for the custom 10-word
dataset (WLASL + ASL Citizen) from dataset/manifest.csv.

For every clip in the manifest it looks up the clip's own source annotation
(WLASL_v0.3.json for WLASL, the ASL Citizen split CSVs for ASL Citizen) and
maps it to one of the ten target words through src/vocabulary.py. A clip is
included only when its source annotation supports the mapping; otherwise it
is kept in the table with split="excluded" and a reason.

Checks performed (the script exits non-zero if any fails):
  * every manifest clip exists on disk and is accounted for in the table
  * manifest gloss / signer agree with the source annotation
  * no two clips have identical bytes (SHA-1), within or across sources
  * no signer appears in more than one of train / val / test
  * the label map is exactly the ten target words, in vocabulary order

The train/val/test assignment is taken from the manifest's `split` column
(the signer-independent split made when the clips were assembled) and is
verified here, not re-drawn, so re-running this never reshuffles the data.

Inputs:
    dataset/manifest.csv
    WLASL index       config.WLASL_INDEX_JSON_PATH   (env WLASL_INDEX_JSON)
    ASL Citizen root  config.ASL_CITIZEN_ROOT        (env ASL_CITIZEN_ROOT, the
                      folder containing splits/train.csv, val.csv, test.csv)
Outputs:
    dataset/metadata/custom10_samples.csv
    dataset/metadata/custom10_split.csv
    dataset/metadata/custom10_label_to_id.json / custom10_id_to_label.json
    outputs/custom10/dataset_report.json

Usage:
    python scripts/build_custom10_dataset.py --wlasl-index <WLASL_v0.3.json> --asl-citizen-root <ASL_Citizen>
    python scripts/build_custom10_dataset.py --check     # re-verify the existing table, no external files needed
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import config, custom10, vocabulary

ASL_CITIZEN_ID_PREFIX = "asl_citizen_"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wlasl-index", type=Path, default=config.WLASL_INDEX_JSON_PATH)
    parser.add_argument("--asl-citizen-root", type=Path, default=config.ASL_CITIZEN_ROOT)
    parser.add_argument("--check", action="store_true", help="Only re-verify the existing sample table")
    return parser.parse_args()


def load_wlasl_index(path: Path) -> dict[str, dict]:
    """video_id -> {gloss, variation_id, signer_id, split}."""
    entries = json.loads(path.read_text(encoding="utf-8"))
    return {
        inst["video_id"]: {
            "gloss": entry["gloss"],
            "variation_id": str(inst["variation_id"]),
            "signer_id": str(inst["signer_id"]),
            "split": inst["split"],
        }
        for entry in entries
        for inst in entry["instances"]
    }


def load_asl_citizen_index(root: Path) -> dict[tuple[str, str], list[dict]]:
    """(participant_id, video file stem) -> every annotation row for it. A
    list, because the same file can be listed under more than one gloss."""
    index: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for split in ("train", "val", "test"):
        with open(root / "splits" / f"{split}.csv", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (row["Participant ID"], Path(row["Video file"]).stem)
                index[key].append({"gloss": row["Gloss"], "asl_lex_code": row["ASL-LEX Code"], "split": split})
    return index


def sha1_of(path: Path) -> str:
    digest = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def annotate_row(row: dict, wlasl: dict, asl_citizen: dict) -> dict:
    """Resolves one manifest row against its source annotation."""
    video_id = row["video_id"]
    source = row["source"]
    out = {col: "" for col in custom10.SAMPLE_COLUMNS}
    out.update(
        video_id=video_id,
        source=source,
        signer_id=row["signer_id"],
        signer_key=f"{source}:{row['signer_id']}",
        video_path=row["clip_path"],
        class_id=-1,
        included=False,
    )
    problems: list[str] = []

    if source == vocabulary.SOURCE_WLASL:
        ann = wlasl.get(video_id)
        if ann is None:
            problems.append("video_id not found in the WLASL index")
        else:
            out.update(source_gloss=ann["gloss"], source_variant=ann["variation_id"], original_split=ann["split"])
            if ann["signer_id"] != row["signer_id"]:
                problems.append(f"signer mismatch: manifest {row['signer_id']} vs index {ann['signer_id']}")
            if ann["gloss"] != row["word"]:
                problems.append(f"gloss mismatch: manifest {row['word']!r} vs index {ann['gloss']!r}")
    elif source == vocabulary.SOURCE_ASL_CITIZEN:
        participant = row["participant_id"]
        stem = video_id[len(f"{ASL_CITIZEN_ID_PREFIX}{participant}_") :]
        annotations = asl_citizen.get((participant, stem), [])
        glosses = {a["gloss"] for a in annotations}
        if not annotations:
            problems.append("clip not found in the ASL Citizen split files")
        elif len(glosses) > 1:
            out.update(source_gloss="|".join(sorted(glosses)))
            problems.append(f"ambiguous: the same file is annotated with several glosses {sorted(glosses)}")
        else:
            ann = annotations[0]
            out.update(source_gloss=ann["gloss"], source_variant=ann["asl_lex_code"], original_split=ann["split"])
            if ann["gloss"] != row["gloss"]:
                problems.append(f"gloss mismatch: manifest {row['gloss']!r} vs split file {ann['gloss']!r}")
    else:
        problems.append(f"unknown source {source!r}")

    path = config.PROJECT_ROOT / row["clip_path"]
    out["exists"] = path.exists()
    if not out["exists"]:
        problems.append("clip file is missing")
    else:
        out["sha1"] = sha1_of(path)

    target = None
    if not problems:
        target, reason = vocabulary.map_annotation(source, out["source_gloss"], out["source_variant"])
        if target is None:
            problems.append(reason)
        elif target != row["word"]:
            problems.append(f"manifest lists this clip under {row['word']!r} but its annotation maps to {target!r}")
            target = None

    if target is not None and row["split"] not in ("train", "val", "test"):
        problems.append(f"manifest split {row['split']!r} is not train/val/test")
        target = None

    if target is None:
        out.update(split="excluded", exclusion_reason="; ".join(problems))
    else:
        out.update(gloss=target, class_id=vocabulary.LABEL_TO_ID[target], split=row["split"], included=True)
    return out


def exclude_duplicates(samples: pd.DataFrame) -> pd.DataFrame:
    """Byte-identical clips: keep the first, exclude the rest, so the same
    video can never sit on both sides of a split."""
    seen: dict[str, str] = {}
    for idx, row in samples.iterrows():
        if not row["included"] or not row["sha1"]:
            continue
        if row["sha1"] in seen:
            samples.loc[idx, ["included", "split", "gloss", "class_id", "exclusion_reason"]] = [
                False,
                "excluded",
                "",
                -1,
                f"byte-identical duplicate of {seen[row['sha1']]}",
            ]
        else:
            seen[row["sha1"]] = row["video_id"]
    return samples


def verify(samples: pd.DataFrame, manifest_ids: list[str]) -> list[str]:
    """Returns a list of integrity failures (empty = all checks pass)."""
    failures: list[str] = []
    included = samples[samples["included"]]

    if sorted(samples["video_id"]) != sorted(manifest_ids):
        failures.append("sample table does not list exactly the manifest's clips")
    if samples["video_id"].duplicated().any():
        failures.append("duplicate video_id in the sample table")
    if not included["exists"].all():
        failures.append("an included clip is missing on disk")
    if included["sha1"].duplicated().any():
        failures.append("byte-identical clips are both included")

    signer_splits = included.groupby("signer_key")["split"].nunique()
    leaking = signer_splits[signer_splits > 1]
    if len(leaking):
        failures.append(f"signers present in more than one split: {sorted(leaking.index)}")

    if set(included["gloss"]) != set(vocabulary.TARGET_WORDS):
        failures.append(f"included classes {sorted(set(included['gloss']))} != the ten target words")
    wrong_ids = included[included.apply(lambda r: vocabulary.LABEL_TO_ID.get(r["gloss"]) != r["class_id"], axis=1)]
    if len(wrong_ids):
        failures.append("class_id does not match vocabulary.LABEL_TO_ID for some rows")
    for split in ("train", "val", "test"):
        absent = set(vocabulary.TARGET_WORDS) - set(included[included["split"] == split]["gloss"])
        if absent:
            failures.append(f"{split} split has no sample for: {sorted(absent)}")
    if (samples[~samples["included"]]["exclusion_reason"] == "").any():
        failures.append("an excluded clip has no recorded reason")
    return failures


def build_report(samples: pd.DataFrame, failures: list[str]) -> dict:
    included = samples[samples["included"]]
    excluded = samples[~samples["included"]]
    per_word = {}
    for word in vocabulary.TARGET_WORDS:
        rows = included[included["gloss"] == word]
        per_word[word] = {
            "total": int(len(rows)),
            "by_source": {k: int(v) for k, v in Counter(rows["source"]).items()},
            "by_split": {k: int(v) for k, v in Counter(rows["split"]).items()},
            "signers": int(rows["signer_key"].nunique()),
            "source_annotations": sorted(set(rows["source"] + ":" + rows["source_gloss"] + "/" + rows["source_variant"])),
        }
    return {
        "target_words": list(vocabulary.TARGET_WORDS),
        "display_names": vocabulary.DISPLAY_NAMES,
        "manifest_clips": int(len(samples)),
        "included": int(len(included)),
        "excluded": int(len(excluded)),
        "included_by_source": {k: int(v) for k, v in Counter(included["source"]).items()},
        "included_by_split": {k: int(v) for k, v in Counter(included["split"]).items()},
        "split_by_source": {
            split: {k: int(v) for k, v in Counter(included[included["split"] == split]["source"]).items()}
            for split in ("train", "val", "test")
        },
        "signers_by_split": {
            split: int(included[included["split"] == split]["signer_key"].nunique())
            for split in ("train", "val", "test")
        },
        "per_word": per_word,
        "excluded_clips": excluded[["video_id", "source", "source_gloss", "source_variant", "exclusion_reason"]].to_dict(
            "records"
        ),
        "byte_identical_duplicates": int(samples["sha1"][samples["sha1"] != ""].duplicated().sum()),
        "self_recorded": custom10.self_recorded_status(),
        "integrity_failures": failures,
    }


def write_outputs(samples: pd.DataFrame, report: dict) -> None:
    config.DATA_METADATA_DIR.mkdir(parents=True, exist_ok=True)
    samples[custom10.SAMPLE_COLUMNS].to_csv(config.CUSTOM10_SAMPLES_PATH, index=False)
    split_columns = ["video_id", "gloss", "class_id", "signer_id", "split", "source", "original_split", "source_gloss", "source_variant"]
    samples[split_columns].to_csv(config.CUSTOM10_SPLIT_PATH, index=False)
    config.CUSTOM10_LABEL_TO_ID_PATH.write_text(json.dumps(vocabulary.LABEL_TO_ID, indent=2), encoding="utf-8")
    config.CUSTOM10_ID_TO_LABEL_PATH.write_text(json.dumps(vocabulary.ID_TO_LABEL, indent=2), encoding="utf-8")
    config.CUSTOM10_DATASET_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.CUSTOM10_DATASET_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")


def print_summary(report: dict) -> None:
    print(f"Manifest clips: {report['manifest_clips']}  included: {report['included']}  excluded: {report['excluded']}")
    print(f"By source: {report['included_by_source']}")
    print(f"By split:  {report['included_by_split']}  signers: {report['signers_by_split']}")
    for word, info in report["per_word"].items():
        print(f"  {word:<7} total={info['total']:<3} {info['by_split']}  {info['by_source']}  {info['source_annotations']}")
    for clip in report["excluded_clips"]:
        print(f"  EXCLUDED {clip['video_id']}: {clip['exclusion_reason']}")
    print(f"Self-recorded dataset: {report['self_recorded']['message']}")
    if report["integrity_failures"]:
        print("INTEGRITY FAILURES:")
        for failure in report["integrity_failures"]:
            print(f"  - {failure}")
    else:
        print("All integrity checks passed.")


def main() -> None:
    args = parse_args()
    manifest = pd.read_csv(config.CUSTOM10_MANIFEST_PATH, dtype=str, keep_default_na=False)
    manifest_ids = list(manifest["video_id"])

    if args.check:
        samples = custom10.load_samples()
    else:
        missing = [p for p in (args.wlasl_index, args.asl_citizen_root / "splits" / "train.csv") if not p.exists()]
        if missing:
            raise SystemExit(
                "Source annotation files not found:\n  "
                + "\n  ".join(str(p) for p in missing)
                + "\nPass --wlasl-index / --asl-citizen-root (or set WLASL_INDEX_JSON / ASL_CITIZEN_ROOT), "
                "or use --check to re-verify the existing table."
            )
        wlasl = load_wlasl_index(args.wlasl_index)
        asl_citizen = load_asl_citizen_index(args.asl_citizen_root)
        samples = pd.DataFrame([annotate_row(row, wlasl, asl_citizen) for row in manifest.to_dict("records")])
        samples = exclude_duplicates(samples)

    failures = verify(samples, manifest_ids)
    report = build_report(samples, failures)
    if not args.check:
        write_outputs(samples, report)
    print_summary(report)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Independent Phase 1 audit of the custom10 dataset, re-derived from the
files on disk rather than trusted from earlier reports.

Checks (written to outputs/custom10/dataset_audit.json + .md):
* label maps on disk vs src/vocabulary.py; every target word present in
  every split; class balance per split
* signer leakage: no signer key in more than one of train/val/test
* exact duplicates: identical file SHA-1 in more than one split
* near-duplicates: a perceptual signature per clip (8x8 average hash of 8
  uniformly sampled grey frames = 512 bits); clip pairs from *different*
  splits closer than --hamming bits are listed for manual review. A re-encoded
  or re-uploaded copy of the same recording lands well under the threshold;
  two different recordings of the same sign by the same person usually do not.
* detection coverage per split and per word from detection_report.csv:
  frame-level hand/face rates and the share of clips with hands in at least
  half of their frames - the honest version of "MediaPipe ran on every clip"

Usage:
    python scripts/audit_custom10_dataset.py
    python scripts/audit_custom10_dataset.py --hamming 60
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src import config, custom10, vocabulary

OUT_JSON = config.CUSTOM10_REPORTS_DIR / "dataset_audit.json"
OUT_MD = config.CUSTOM10_REPORTS_DIR / "dataset_audit.md"
SPLITS = ("train", "val", "test")
HASH_FRAMES = 8


def video_signature(path: Path) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (8, 8), interpolation=cv2.INTER_AREA))
    cap.release()
    if not frames:
        return None
    idx = np.linspace(0, len(frames) - 1, HASH_FRAMES).round().astype(int)
    bits = [(frames[i] > frames[i].mean()).ravel() for i in idx]
    return np.concatenate(bits)


def coverage(rows: pd.DataFrame) -> dict:
    frames = rows["frames"].sum()
    return {
        "clips": int(len(rows)),
        "frames": int(frames),
        "hand_frame_pct": round(100 * rows["hand_frames"].sum() / frames, 2),
        "face_frame_pct": round(100 * rows["face_frames"].sum() / frames, 2),
        "pose_frame_pct": round(100 * rows["pose_frames"].sum() / frames, 2),
        "clips_hand_in_ge_50pct_frames_pct": round(100 * (rows["hand_rate"] >= 0.5).mean(), 2),
        "clips_hand_in_lt_20pct_frames": int((rows["hand_rate"] < 0.2).sum()),
        "clips_with_zero_hand_frames": int((rows["hand_frames"] == 0).sum()),
        "clips_with_zero_face_frames": int((rows["face_frames"] == 0).sum()),
        "median_clip_hand_rate": round(float(rows["hand_rate"].median()), 4),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # report tables use ±, −, ≤
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hamming", type=int, default=48, help="Near-duplicate threshold in bits (of 512)")
    args = parser.parse_args()

    samples = custom10.load_samples()
    inc = samples[samples["included"]].reset_index(drop=True)
    audit: dict = {"label_maps_match_vocabulary": None, "problems": []}

    l2i = json.loads(config.CUSTOM10_LABEL_TO_ID_PATH.read_text(encoding="utf-8"))
    i2l = json.loads(config.CUSTOM10_ID_TO_LABEL_PATH.read_text(encoding="utf-8"))
    audit["label_maps_match_vocabulary"] = l2i == vocabulary.LABEL_TO_ID and i2l == vocabulary.ID_TO_LABEL
    bad_ids = inc[inc["class_id"] != inc["gloss"].map(vocabulary.LABEL_TO_ID)]
    if len(bad_ids):
        audit["problems"].append(f"{len(bad_ids)} rows whose class_id disagrees with their gloss")

    counts = pd.crosstab(inc["gloss"], inc["split"]).reindex(index=list(vocabulary.TARGET_WORDS), columns=list(SPLITS), fill_value=0)
    audit["class_counts"] = counts.to_dict()
    if (counts == 0).any().any():
        audit["problems"].append("a target word is missing from a split")
    audit["class_balance_ratio_max_min"] = {s: round(counts[s].max() / max(counts[s].min(), 1), 2) for s in SPLITS}
    audit["by_source_split"] = pd.crosstab(inc["source"], inc["split"]).to_dict()
    audit["excluded"] = samples[~samples["included"]][["video_id", "source", "source_gloss", "source_variant", "exclusion_reason"]].to_dict("records")

    leaking = inc.groupby("signer_key")["split"].nunique()
    audit["signers_per_split"] = {s: int(inc[inc["split"] == s]["signer_key"].nunique()) for s in SPLITS}
    audit["signers_in_more_than_one_split"] = sorted(leaking[leaking > 1].index)
    if audit["signers_in_more_than_one_split"]:
        audit["problems"].append("signer leakage across splits")

    sha = inc.groupby("sha1")["split"].agg(lambda s: sorted(set(s)))
    exact = inc[inc["sha1"].isin(sha[sha.map(len) > 1].index)]
    audit["exact_duplicates_across_splits"] = exact[["video_id", "split", "sha1"]].to_dict("records")
    audit["exact_duplicate_files_any_split"] = int(inc["sha1"].duplicated(keep=False).sum())

    sigs = {}
    for vid in tqdm(inc["video_id"], desc="perceptual hashes"):
        s = video_signature(custom10.video_path_for(vid))
        if s is None:
            audit["problems"].append(f"{vid}: no decodable frame")
        else:
            sigs[vid] = s
    meta = inc.set_index("video_id")
    near, nearest_cross = [], []
    for a, b in combinations(sigs, 2):
        if meta.at[a, "split"] == meta.at[b, "split"]:
            continue
        d = int((sigs[a] != sigs[b]).sum())
        nearest_cross.append(d)
        if d <= args.hamming:
            near.append(
                {"a": a, "b": b, "hamming_bits": d, "split_a": meta.at[a, "split"], "split_b": meta.at[b, "split"],
                 "gloss_a": meta.at[a, "gloss"], "gloss_b": meta.at[b, "gloss"], "signer_a": meta.at[a, "signer_key"], "signer_b": meta.at[b, "signer_key"]}
            )
    audit["near_duplicate_threshold_bits"] = args.hamming
    audit["near_duplicate_pairs_across_splits"] = sorted(near, key=lambda r: r["hamming_bits"])
    audit["cross_split_hamming_distribution"] = {
        "pairs": len(nearest_cross),
        "min": int(min(nearest_cross)),
        "p1": float(np.percentile(nearest_cross, 1)),
        "median": float(np.median(nearest_cross)),
    }
    if near:
        audit["problems"].append(f"{len(near)} cross-split clip pairs under the near-duplicate threshold - review them")

    det = pd.read_csv(config.CUSTOM10_DETECTION_REPORT_PATH, dtype={"video_id": str})
    det = det[det["video_id"].isin(inc["video_id"])].merge(inc[["video_id"]], on="video_id")
    det["split"] = det["video_id"].map(meta["split"])
    audit["detection_coverage"] = {
        "all_included": coverage(det),
        "by_split": {s: coverage(det[det["split"] == s]) for s in SPLITS},
        "by_word": {w: coverage(det[det["gloss"] == w]) for w in vocabulary.TARGET_WORDS},
        "by_source": {s: coverage(g) for s, g in det.groupby("source")},
    }

    OUT_JSON.write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    cov = audit["detection_coverage"]
    md = [
        "# Custom10 dataset audit (generated by scripts/audit_custom10_dataset.py)",
        "",
        f"- Label maps match src/vocabulary.py: **{audit['label_maps_match_vocabulary']}**",
        f"- Included clips: {len(inc)} (excluded {len(audit['excluded'])}); signers per split: {audit['signers_per_split']}",
        f"- Signers in more than one split: {len(audit['signers_in_more_than_one_split'])}",
        f"- Exact duplicate files across splits: {len(audit['exact_duplicates_across_splits'])} (any split: {audit['exact_duplicate_files_any_split']})",
        f"- Near-duplicate cross-split pairs (≤ {args.hamming}/512 bits): {len(near)}; closest cross-split pair: {audit['cross_split_hamming_distribution']['min']} bits, median {audit['cross_split_hamming_distribution']['median']:.0f}",
        f"- Problems: {audit['problems'] or 'none'}",
        "",
        "## Class counts",
        "",
        "| Word | " + " | ".join(SPLITS) + " |",
        "|---|" + "---|" * len(SPLITS),
        *[f"| {vocabulary.display_name(w)} | " + " | ".join(str(counts.at[w, s]) for s in SPLITS) + " |" for w in vocabulary.TARGET_WORDS],
        "",
        "## Detection coverage (frame level)",
        "",
        "| Subset | Clips | Hand frames % | Face frames % | Pose frames % | Clips with hands in ≥50% of frames | Clips with hands in <20% |",
        "|---|---|---|---|---|---|---|",
    ]
    rows = [("all included", cov["all_included"])] + [(s, cov["by_split"][s]) for s in SPLITS] + list(cov["by_source"].items()) + [
        (vocabulary.display_name(w), cov["by_word"][w]) for w in vocabulary.TARGET_WORDS
    ]
    for name, c in rows:
        md.append(
            f"| {name} | {c['clips']} | {c['hand_frame_pct']} | {c['face_frame_pct']} | {c['pose_frame_pct']} | "
            f"{c['clips_hand_in_ge_50pct_frames_pct']}% | {c['clips_hand_in_lt_20pct_frames']} |"
        )
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

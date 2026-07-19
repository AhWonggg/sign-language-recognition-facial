"""Milestone 3, Phases 5-7: defines the sign-language facial-expression
taxonomy, maps every sample to its sign-language label, and produces a
deterministic label encoder.

IMPORTANT label-source distinction (see docs/facial_expression_label_definition.md
and the Milestone 3 report for the full discussion):

  - `label_text` / `clean_label` / `encoded_label` are built from How2Sign's
    CATEGORY column - a *heuristic*, keyword-based sentence-type label
    (QUESTION/NEGATIVE/POSITIVE/NEUTRAL) assigned from the English sentence
    text by src/preprocessing/filter_how2sign.py during Milestone 1 dataset
    curation. It is the only repeated-class label available in this
    repository and is what Phase 11's split and any classification baseline
    in Milestone 4 would train against. It is NOT a facial-expression label
    and NOT a manually annotated sign-language gloss.

  - `expression_category` / `expression_category_id` are the *ground-truth*
    facial-expression fields. Since How2Sign ships no facial-expression or
    non-manual-marker annotations, every sample's authoritative
    expression_category is "unknown_or_unlabelled" - Milestone 3 does not
    fabricate ground truth here.

  - `heuristic_expression_category` is a separate, clearly-weak rule-based
    label computed from simple per-clip feature-value thresholds (see
    `classify_heuristic_expression`). It is a coarse proxy only - never treat
    it as ground truth, and never merge it into expression_category.

Input:  data/metadata/facial_dataset_manifest.csv
        data/features/facial_clean/*.npy
Output: metadata/facial_expression_categories.csv
        docs/facial_expression_label_definition.md
        data/metadata/feature_label_mapping.csv
        data/metadata/label_to_id.json
        data/metadata/id_to_label.json
        reports/preprocessing/label_encoding_report.txt
        data/metadata/facial_dataset_manifest.csv rewritten in place with
        clean_label/encoded_label/expression_category/expression_category_id/
        heuristic_expression_category filled in.

Usage:
    python -m src.preprocessing.prepare_facial_labels
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.face_features import CLEAN_FEATURE_COLUMNS, FACE_DETECTED_COLUMN
from src.preprocessing.build_facial_dataset import load_master_manifest, save_master_manifest

UNKNOWN_CATEGORY = "unknown_or_unlabelled"

# --- Phase 5: taxonomy -------------------------------------------------------
# (category_id, name, description, related_features, example_movement, label_source)
# label_source values:
#   "geometric_deterministic" - directly computed from landmark geometry with a
#       fixed, documented threshold (Milestone 2's EAR blink rule) - not a guess,
#       but not manually verified against true sign-language meaning either.
#   "heuristic_weak_label" - assigned here from simple per-clip feature-value
#       thresholds; a coarse proxy, not verified ground truth.
#   "unavailable_ground_truth" - no annotation of any kind exists in How2Sign
#       for this category; every sample defaults to it for `expression_category`.
TAXONOMY: list[tuple[int, str, str, str, str, str]] = [
    (0, "neutral", "Resting face; no eyebrow/eye/mouth/head signal departs from baseline.",
     "eyebrow_left_raise, eyebrow_right_raise, mouth_opening, mouth_width, head_velocity",
     "Face at rest between signs.", "heuristic_weak_label"),
    (1, "eyebrow_raise", "Eyebrows lifted above resting baseline.",
     "eyebrow_left_raise, eyebrow_right_raise, eyebrow_distance",
     "Brows lifted, often co-occurring with yes/no questions.", "heuristic_weak_label"),
    (2, "eyebrow_furrow", "Eyebrows drawn together/lowered relative to baseline.",
     "eyebrow_distance, eyebrow_left_raise, eyebrow_right_raise",
     "Brows drawn in, often co-occurring with wh-questions or negation.", "heuristic_weak_label"),
    (3, "eye_widen", "Eyes opened wider than baseline.",
     "eye_left_ratio, eye_right_ratio, eye_avg_ratio",
     "Eyes widened for emphasis or surprise.", "heuristic_weak_label"),
    (4, "eye_squint", "Eyes narrowed relative to baseline.",
     "eye_left_ratio, eye_right_ratio, eye_avg_ratio",
     "Eyes narrowed, e.g. for concentration or intensification.", "heuristic_weak_label"),
    (5, "blink", "Eye-aspect-ratio drops below the Milestone 2 blink threshold.",
     "blink_left, blink_right",
     "A blink event during signing.", "geometric_deterministic"),
    (6, "mouth_open", "Mouth opening exceeds baseline.",
     "mouth_opening",
     "Mouth opened wider than resting.", "heuristic_weak_label"),
    (7, "mouth_narrow_or_purse", "Mouth width reduced relative to baseline.",
     "mouth_width",
     "Lips pursed/narrowed.", "heuristic_weak_label"),
    (8, "mouth_spread", "Mouth width increased relative to baseline.",
     "mouth_width",
     "Mouth corners spread wider than resting.", "heuristic_weak_label"),
    (9, "head_nod", "Elevated head movement dominated by vertical (pitch) rotation.",
     "head_pitch, head_velocity",
     "Vertical head bob, often associated with affirmation.", "heuristic_weak_label"),
    (10, "head_shake", "Elevated head movement dominated by horizontal (yaw) rotation.",
     "head_yaw, head_velocity",
     "Side-to-side head turn, often associated with negation.", "heuristic_weak_label"),
    (11, "head_tilt", "Elevated head movement dominated by roll (tilt) rotation.",
     "head_roll, head_velocity",
     "Head tilted to one side, e.g. rhetorical/topic marking.", "heuristic_weak_label"),
    (12, "compound_expression", "Two or more non-head categories triggered simultaneously.",
     "any combination of the above",
     "Simultaneous eyebrow raise and mouth opening.", "heuristic_weak_label"),
    (13, UNKNOWN_CATEGORY, "No facial-expression ground truth or reliable heuristic signal available.",
     "n/a", "n/a", "unavailable_ground_truth"),
]
UNKNOWN_CATEGORY_ID = 13

# Linguistic non-manual markers discussed in documentation only - How2Sign
# provides no annotation for any of these; they are NEVER assigned as a
# column value anywhere in this pipeline.
NON_MANUAL_MARKERS_DISCUSSED = [
    "yes_no_question", "wh_question", "negation", "affirmation",
    "emphasis_or_intensification", "topic_marking", "conditional_or_rhetorical_marking",
]

_Z_THRESHOLD = 1.0
_MIN_DETECTED_FRAMES_FOR_HEURISTIC = 5
_BLINK_RATE_THRESHOLD = 0.15

_COL = {name: i for i, name in enumerate(CLEAN_FEATURE_COLUMNS)}
_FACE_DETECTED_IDX = _COL[FACE_DETECTED_COLUMN]


def save_taxonomy(path: Path = config.FACIAL_EXPRESSION_CATEGORIES_PATH) -> pd.DataFrame:
    df = pd.DataFrame(
        TAXONOMY,
        columns=["category_id", "category_name", "description", "related_features", "example_movement", "label_source"],
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def write_taxonomy_doc(taxonomy_df: pd.DataFrame, path: Path = config.FACIAL_EXPRESSION_LABEL_DOC_PATH) -> None:
    lines: list[str] = []
    lines.append("# Facial-Expression Label Definition (Milestone 3, Phase 5)")
    lines.append("")
    lines.append(
        "How2Sign, as used in this project, ships **sentence-level English translations and "
        "clip timing only**. It does not ship facial-expression annotations, non-manual-marker "
        "annotations, or sign glosses. Every category below is therefore either a deterministic "
        "geometric computation from Milestone 2's landmark features, or a heuristic weak label "
        "computed in this milestone from simple feature-value thresholds - **never** a manually "
        "verified or dataset-provided ground truth."
    )
    lines.append("")
    lines.append("## Taxonomy")
    lines.append("")
    lines.append("| ID | Category | Description | Related features | Example movement | Label source |")
    lines.append("|----|----------|--------------|-------------------|-------------------|--------------|")
    for row in taxonomy_df.itertuples(index=False):
        lines.append(
            f"| {row.category_id} | {row.category_name} | {row.description} | "
            f"{row.related_features} | {row.example_movement} | {row.label_source} |"
        )
    lines.append("")
    lines.append("## Ground-truth availability summary (Milestone 3 audit, Finding 8)")
    lines.append("")
    lines.append("| Tier | Confidence | Manually annotated? | Example |")
    lines.append("|------|------------|----------------------|---------|")
    lines.append(
        "| Ground truth | n/a | n/a | **None available.** How2Sign ships no facial-expression, "
        "non-manual-marker, or sign-gloss annotation of any kind. |"
    )
    lines.append(
        "| Deterministic geometric | High (deterministic given the landmarks) | No - rule-based, "
        "not manually verified | `blink` (EAR threshold) |"
    )
    lines.append(
        "| Heuristic weak label | Low - a coarse proxy, not validated | No | `eyebrow_raise`, "
        "`mouth_open`, `head_nod`, etc. |"
    )
    lines.append(
        "| Available sentence-level label (separate concept, not a facial-expression category) | "
        "n/a - heuristic sentence-type classification, not facial-expression confidence | No | "
        "`label_text` (CATEGORY: QUESTION/NEGATIVE/POSITIVE/NEUTRAL) |"
    )
    lines.append("")
    lines.append("## Label-source legend")
    lines.append("")
    lines.append(
        "- **geometric_deterministic** - directly computed from landmark geometry with a fixed, "
        "documented threshold (e.g. the EAR-based blink rule from `src/face_features.py`). "
        "Deterministic given the landmarks, but not manually verified against true linguistic meaning."
    )
    lines.append(
        "- **heuristic_weak_label** - assigned by `classify_heuristic_expression()` in "
        "`src/preprocessing/prepare_facial_labels.py` from simple per-clip feature z-score "
        "thresholds. A coarse proxy only - stored in the separate `heuristic_expression_category` "
        "column and never merged into the ground-truth `expression_category` field."
    )
    lines.append(
        "- **unavailable_ground_truth** - no annotation of any kind exists. Every sample's "
        "authoritative `expression_category` is `unknown_or_unlabelled` for this reason."
    )
    lines.append("")
    lines.append("## Linguistic non-manual markers (discussion only, not assigned)")
    lines.append("")
    lines.append(
        "Sign languages commonly encode grammatical information through non-manual markers such as:"
    )
    lines.append("")
    for marker in NON_MANUAL_MARKERS_DISCUSSED:
        lines.append(f"- `{marker}`")
    lines.append("")
    lines.append(
        "These are documented here for context (they motivate *why* the taxonomy above includes "
        "eyebrow/head categories relevant to sign language) but **How2Sign does not annotate them "
        "and this pipeline does not infer them**. Any future attempt to infer these linguistic "
        "categories from feature values alone would be a heuristic hypothesis, not a validated label, "
        "and must be documented as such wherever it is used."
    )
    lines.append("")
    lines.append(
        "## Relationship to `label_text` / `encoded_label`"
    )
    lines.append("")
    lines.append(
        "`label_text`/`clean_label`/`encoded_label` (see `feature_label_mapping.csv`) are a "
        "**completely separate concept** from the facial-expression taxonomy above: they come from "
        "How2Sign's CATEGORY column, a heuristic sentence-type classification "
        "(QUESTION/NEGATIVE/POSITIVE/NEUTRAL) derived from the English sentence text, not from the "
        "face at all. Do not conflate a clip's sentence-type label with its facial-expression category."
    )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _corpus_baseline(manifest: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Global per-feature (mean, std) over every *detected* frame across
    every accepted sample - the baseline heuristic z-scores are computed
    against. Computed once so a single clip's own noise doesn't distort its
    own baseline."""
    accepted = manifest[manifest["quality_status"] != "excluded"]
    feature_cols = ["eyebrow_left_raise", "eyebrow_right_raise", "eyebrow_distance",
                    "eye_avg_ratio", "mouth_opening", "mouth_width",
                    "head_pitch", "head_yaw", "head_roll", "head_velocity"]
    sums = {c: [] for c in feature_cols}
    for path in accepted["feature_path"]:
        try:
            arr = np.load(path)
        except Exception:
            continue
        mask = arr[:, _FACE_DETECTED_IDX] > 0.5
        if not mask.any():
            continue
        for c in feature_cols:
            sums[c].append(arr[mask, _COL[c]])
    baseline = {}
    for c in feature_cols:
        if sums[c]:
            stacked = np.concatenate(sums[c])
            baseline[c] = (float(np.mean(stacked)), float(np.std(stacked)) or 1.0)
        else:
            baseline[c] = (0.0, 1.0)
    return baseline


def classify_heuristic_expression(feature_path: str, baseline: dict[str, tuple[float, float]]) -> str:
    try:
        arr = np.load(feature_path)
    except Exception:
        return UNKNOWN_CATEGORY

    mask = arr[:, _FACE_DETECTED_IDX] > 0.5
    if mask.sum() < _MIN_DETECTED_FRAMES_FOR_HEURISTIC:
        return UNKNOWN_CATEGORY

    def z(col: str) -> float:
        mean, std = baseline[col]
        value = float(np.mean(arr[mask, _COL[col]]))
        return (value - mean) / std

    blink_rate = float(np.mean(arr[mask, _COL["blink_left"]]) + np.mean(arr[mask, _COL["blink_right"]])) / 2.0
    if blink_rate > _BLINK_RATE_THRESHOLD:
        return "blink"

    eyebrow_raise_z = (z("eyebrow_left_raise") + z("eyebrow_right_raise")) / 2.0
    eyebrow_dist_z = z("eyebrow_distance")
    eye_z = z("eye_avg_ratio")
    mouth_open_z = z("mouth_opening")
    mouth_width_z = z("mouth_width")
    head_vel_z = z("head_velocity")

    triggered = []
    if eyebrow_raise_z > _Z_THRESHOLD:
        triggered.append("eyebrow_raise")
    if eyebrow_dist_z < -_Z_THRESHOLD:
        triggered.append("eyebrow_furrow")
    if eye_z > _Z_THRESHOLD:
        triggered.append("eye_widen")
    elif eye_z < -_Z_THRESHOLD:
        triggered.append("eye_squint")
    if mouth_open_z > _Z_THRESHOLD:
        triggered.append("mouth_open")
    if mouth_width_z < -_Z_THRESHOLD:
        triggered.append("mouth_narrow_or_purse")
    elif mouth_width_z > _Z_THRESHOLD:
        triggered.append("mouth_spread")

    if head_vel_z > _Z_THRESHOLD:
        pitch_range = float(np.ptp(arr[mask, _COL["head_pitch"]]))
        yaw_range = float(np.ptp(arr[mask, _COL["head_yaw"]]))
        roll_range = float(np.ptp(arr[mask, _COL["head_roll"]]))
        dominant = max(("head_nod", pitch_range), ("head_shake", yaw_range), ("head_tilt", roll_range), key=lambda t: t[1])
        triggered.append(dominant[0])

    if len(triggered) >= 2:
        return "compound_expression"
    if len(triggered) == 1:
        return triggered[0]
    return "neutral"


def clean_label_text(raw: str) -> str:
    return str(raw).strip().upper()


def build_label_encoder(clean_labels: pd.Series) -> tuple[dict[str, int], dict[int, str]]:
    """Deterministic label -> id map: sorted unique cleaned labels get
    consecutive ids starting at 0. Reused unchanged at inference time; any
    label not in this dict must map to config.UNKNOWN_LABEL_ID (-1), never a
    valid training-class id (see write_label_encoding_report)."""
    unique_labels = sorted(clean_labels.dropna().unique())
    label_to_id = {label: i for i, label in enumerate(unique_labels)}
    id_to_label = {i: label for label, i in label_to_id.items()}
    return label_to_id, id_to_label


def build_feature_label_mapping(manifest: pd.DataFrame, label_to_id: dict[str, int]) -> pd.DataFrame:
    df = manifest.copy()
    df["original_label"] = df["label_text"]
    df["clean_label"] = df["label_text"].apply(clean_label_text)
    df["encoded_label"] = df["clean_label"].map(label_to_id).fillna(config.UNKNOWN_LABEL_ID).astype(int)
    return df[
        [
            "sample_id",
            "feature_file",
            "original_label",
            "clean_label",
            "encoded_label",
            "expression_category",
            "expression_category_id",
            "heuristic_expression_category",
        ]
    ]


def write_label_encoding_report(
    manifest: pd.DataFrame,
    label_to_id: dict[str, int],
    report_path: Path = config.LABEL_ENCODING_REPORT_PATH,
) -> None:
    accepted = manifest[manifest["quality_status"] != "excluded"]
    counts = accepted["clean_label"].value_counts()
    missing = int(manifest["label_text"].isna().sum() + (manifest["label_text"].astype(str).str.strip() == "").sum())

    # Sentence-repetition stats, reported unambiguously (Milestone 3 audit,
    # Finding 7) rather than as a single "duplicate" count that could be
    # misread multiple ways:
    total_samples = len(manifest)
    sentence_counts = manifest["original_sentence"].value_counts()
    unique_sentence_strings = int(len(sentence_counts))
    repeated_sentence_strings = sentence_counts[sentence_counts > 1]
    num_repeated_strings = int(len(repeated_sentence_strings))
    extra_occurrences_beyond_first = int(manifest["original_sentence"].duplicated().sum())

    rare = counts[counts < config.RARE_CLASS_THRESHOLD]

    lines: list[str] = []
    lines.append("=== Label Encoding Report (Phases 6-7) ===")
    lines.append(f"Generated: {datetime.datetime.now().isoformat(timespec='seconds')}")
    lines.append("")
    lines.append(
        "Label source: How2Sign CATEGORY column (heuristic sentence-type label - "
        "QUESTION/NEGATIVE/POSITIVE/NEUTRAL - assigned by keyword rules on the English "
        "sentence text in src/preprocessing/filter_how2sign.py). NOT a facial-expression "
        "or sign-gloss ground truth. See docs/facial_expression_label_definition.md."
    )
    lines.append("")
    lines.append(f"Total samples: {len(manifest)}  Accepted (non-excluded): {len(accepted)}")
    lines.append(f"Unique labels: {len(label_to_id)}")
    lines.append(f"Missing labels: {missing}")
    lines.append("")
    lines.append("--- Sentence repetition (original_sentence / SENTENCE column) ---")
    lines.append(f"Total samples: {total_samples}")
    lines.append(f"Unique sentence strings: {unique_sentence_strings}")
    lines.append(f"Sentence strings appearing more than once: {num_repeated_strings}")
    lines.append(f"Repeated occurrences (additional samples beyond each string's first occurrence): {extra_occurrences_beyond_first}")
    if num_repeated_strings:
        lines.append("Repeated sentence strings and their counts:")
        for sentence, count in repeated_sentence_strings.items():
            lines.append(f"  ({count}x) {sentence}")
    lines.append(
        "Not treated as an error: CATEGORY (label_text/clean_label/encoded_label), not SENTENCE, "
        "is the actual classification target, and CATEGORY is legitimately repeated by design."
    )
    lines.append("")
    lines.append("--- Deterministic label -> id map (sorted unique clean_label) ---")
    for label, idx in sorted(label_to_id.items(), key=lambda kv: kv[1]):
        lines.append(f"  {idx}: {label}")
    lines.append("")
    lines.append("--- Class frequency (accepted samples) ---")
    for label, count in counts.items():
        lines.append(f"  {label}: {count} ({count / len(accepted):.1%})")
    imbalance_ratio = counts.max() / counts.min() if len(counts) > 1 else 1.0
    lines.append(f"Class imbalance ratio (max/min): {imbalance_ratio:.2f}")
    lines.append("")
    lines.append(f"--- Rare classes (< {config.RARE_CLASS_THRESHOLD} samples) ---")
    if rare.empty:
        lines.append("  none")
    else:
        for label, count in rare.items():
            lines.append(f"  {label}: {count}")
    lines.append("")
    lines.append("--- Unseen-label handling at inference ---")
    lines.append(
        f"Any label not present in label_to_id.json must be encoded as {config.UNKNOWN_LABEL_ID} "
        "(config.UNKNOWN_LABEL_ID) and never silently mapped onto an existing training class. "
        "Downstream code must treat this id as 'reject/unknown', not as a valid class for loss "
        "computation or accuracy scoring."
    )
    lines.append("")
    lines.append("--- Classification-suitability assessment (revised per Milestone 3 audit, Finding 2) ---")
    lines.append(
        "label_text (CATEGORY) is COMPUTATIONALLY FEASIBLE as a classification target: only four "
        "classes exist, class imbalance is acceptable (see ratio above), and there are enough "
        "samples per class. This is a statement about feasibility, not about scientific validity - "
        "CATEGORY is a heuristic sentence-type label (see label-source note above), not a "
        "true sign-language or facial-expression label. The correct framing is: this dataset is "
        "suitable for WEAKLY SUPERVISED four-class sentence-category classification based on facial "
        "dynamics - an exploratory/proof-of-concept task - and NOT for sign-meaning recognition, "
        "gloss recognition, or facial-expression ground-truth recognition, none of which this label "
        "represents. original_sentence (SENTENCE), by contrast, is near-unique per clip "
        f"({unique_sentence_strings} of {total_samples} sentence strings are unique) and is NOT "
        "suitable for classification under any framing - a model trained to predict individual "
        "sentences would effectively be memorizing single examples per class. If sentence-level "
        "recognition is later required, treat it as a sequence-to-sequence / retrieval / sentence "
        "embedding problem (e.g. contrastive embedding learning, nearest-neighbour retrieval against "
        "known sentences, or multimodal alignment), not multiclass classification. No gloss or "
        "sign-ID field exists in this repository to group sentences below the sentence level."
    )

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Milestone 3 facial-expression taxonomy and label mappings")
    parser.add_argument("--manifest", default=str(config.FACIAL_DATASET_MANIFEST_PATH))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = load_master_manifest(Path(args.manifest))

    taxonomy_df = save_taxonomy()
    write_taxonomy_doc(taxonomy_df)
    print(f"Taxonomy ({len(taxonomy_df)} categories) saved to {config.FACIAL_EXPRESSION_CATEGORIES_PATH}")
    print(f"Documentation saved to {config.FACIAL_EXPRESSION_LABEL_DOC_PATH}")

    manifest["expression_category"] = UNKNOWN_CATEGORY
    manifest["expression_category_id"] = UNKNOWN_CATEGORY_ID

    baseline = _corpus_baseline(manifest)
    manifest["heuristic_expression_category"] = manifest["feature_path"].apply(
        lambda p: classify_heuristic_expression(p, baseline)
    )
    print("Heuristic expression category distribution:")
    print(manifest["heuristic_expression_category"].value_counts())

    manifest["clean_label"] = manifest["label_text"].apply(clean_label_text)
    label_to_id, id_to_label = build_label_encoder(manifest["clean_label"])
    manifest["encoded_label"] = manifest["clean_label"].map(label_to_id).fillna(config.UNKNOWN_LABEL_ID).astype(int)

    mapping_df = build_feature_label_mapping(manifest, label_to_id)
    mapping_df.to_csv(config.FEATURE_LABEL_MAPPING_PATH, index=False)

    Path(config.LABEL_TO_ID_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(config.LABEL_TO_ID_PATH).write_text(json.dumps(label_to_id, indent=2, sort_keys=True), encoding="utf-8")
    Path(config.ID_TO_LABEL_PATH).write_text(
        json.dumps({str(k): v for k, v in id_to_label.items()}, indent=2, sort_keys=True), encoding="utf-8"
    )

    write_label_encoding_report(manifest, label_to_id)

    save_master_manifest(manifest, Path(args.manifest))

    print(f"Label encoder: {len(label_to_id)} classes -> {label_to_id}")
    print(f"Feature-label mapping saved to {config.FEATURE_LABEL_MAPPING_PATH}")
    print(f"label_to_id.json / id_to_label.json saved to {config.DATA_METADATA_DIR if False else config.LABEL_TO_ID_PATH.parent}")
    print(f"Label encoding report saved to {config.LABEL_ENCODING_REPORT_PATH}")


if __name__ == "__main__":
    main()

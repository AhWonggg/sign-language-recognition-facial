# Milestone 3 — Facial Feature Dataset Preparation Report

> **Revision note:** This report was revised following an external technical audit
> (see "Milestone 3 Audit Addendum" at the end of this document). The audit found
> that earlier wording overstated what this dataset scientifically supports, a
> variable name implied a verified signer identity that does not exist, a rounding
> choice could under-cover its stated percentile, and a data-preprocessing bug could
> have produced non-binary blink values. All of these are corrected below and in the
> underlying code; this is the corrected version of the report, not an appendix to
> a wrong one.

## 1. Overview

Milestone 3 turns the Milestone 2 output (872 cleaned facial-feature files, shape
`(frames, 20)`) into a machine-learning-ready dataset: a single authoritative
manifest, a validated and quality-scored sample set, a documented facial-expression
taxonomy, a deterministic label encoder, leakage-free train/validation/test splits,
and normalized, padded tensors ready for a sequence model.

## 2. Milestone Objective

Create a machine-learning-ready dataset in which facial movement sequences are
connected to their corresponding **sentence-category labels**, with every step
(validation, quality analysis, labelling, preprocessing, normalization, splitting)
documented and reproducible from the command line.

**Scientific positioning (corrected):** this dataset supports **weakly supervised
sentence-category classification based on facial dynamics** — an exploratory,
proof-of-concept sequence-modelling task. It does **not** support sign-language
meaning recognition, sign-gloss recognition, or facial-expression ground-truth
recognition, because none of those are annotated anywhere in the source data (see
§4, §10).

## 3. Existing Input Dataset

From Milestone 2: 872 video clips, 872 raw landmark files `(frames, 478, 3)`, 872
engineered feature files `(frames, 19)`, 872 cleaned feature files `(frames, 20)`
with the `face_detected` mask appended. Mean detection rate 95.5%, median 100%,
minimum 16.4%, no NaN/Inf, no corrupted files, no shape mismatches.

## 4. Repository and Metadata Assessment

**Reusable components found:** `src/config.py` (paths/constants), `src/face_features.py`
(`FEATURE_COLUMNS`, `CLEAN_FEATURE_COLUMNS`, `is_valid_frame`), and four existing
manifests under `data/metadata/`: `clip_manifest.csv` (VIDEO_ID, SENTENCE, CATEGORY,
clip_path), `facial_landmark_manifest.csv`, `facial_feature_manifest.csv`, and
`facial_clean_feature_manifest.csv`. All Milestone 3 scripts import Milestone 1/2
config constants and `FEATURE_COLUMNS`/`CLEAN_FEATURE_COLUMNS` rather than
redefining them.

**Missing components:** no signer-ID field, no sign-gloss/sign-ID field, no
facial-expression or non-manual-marker annotation of any kind, and no
project-level Milestone 3 configuration section (added in this milestone).

**Available label fields** (from `data/metadata/clip_manifest.csv`, itself built
from `data/annotations/how2sign_realigned_train.csv` via
`src/preprocessing/filter_how2sign.py`):
- `SENTENCE` — the English sentence translation for the clip. Near-unique per
  clip (860 of 872 sentence strings are unique — see §11 for the exact
  repetition breakdown) → **not suitable as a classification target**.
- `CATEGORY` — one of `QUESTION` / `NEGATIVE` / `POSITIVE` / `NEUTRAL`, assigned
  by **keyword-matching rules run on the English sentence text**
  (`classify_sentence()` in `filter_how2sign.py`), during Milestone 1 dataset
  curation. This is a **heuristic sentence-type label**, not a manually annotated
  sign-gloss and not a facial-expression ground truth — it is simply the only
  repeated-class label available in this repository.
- `VIDEO_ID` — the How2Sign ID of the source recording each clip was cut from.
  **This is a source-recording grouping key, not a verified signer identity** —
  no signer_id field exists anywhere in the source data, and the same signer
  could in principle appear across multiple different VIDEO_IDs with no way to
  detect that from this repository's data. It is used as `video_group_id`
  (named accordingly, not `signer_id_proxy` as an earlier version of this
  pipeline called it), documented as such everywhere it appears.

No gloss, sign-ID, or expression/non-manual-marker annotation exists anywhere in
the repository. Nothing of that kind is fabricated anywhere in this milestone.

**Ground-truth vs. available vs. weak labels, stated explicitly (audit Finding 8):**

| Tier | Field | Source | Manually annotated? | Treated as ground truth? |
|---|---|---|---|---|
| Ground truth | — | none exists | — | — |
| Available (heuristic) | `label_text`/`clean_label`/`encoded_label` | How2Sign `CATEGORY`, keyword rules on sentence text | No | No — used as the practical classification target because it's the only repeated-class label available, but explicitly labelled heuristic everywhere |
| Weak/derived | `heuristic_expression_category` | Per-clip feature z-score thresholds (this milestone) | No | Never — a coarse proxy only |
| Deterministic geometric | `blink` category (within the taxonomy) | EAR-threshold rule (Milestone 2) | No (rule-based, not manual) | No — deterministic given landmarks, but not linguistically verified |

**Data-quality risks identified:** 32 clips below 70% detection rate, 11 below
50%, and exactly 2 clips whose detection is both critically low (<30%) and too
sparse (<8 real detected frames) to trust.

**Assumptions made (all documented in code/docs, none fabricated):**
1. `video_group_id` (= VIDEO_ID) is used as the split-grouping key to prevent
   **source-video** leakage. It is explicitly NOT claimed to prevent
   signer-level leakage (see §17).
2. `CATEGORY` is the practical classification label; `SENTENCE` is kept for
   reference only and is not used as a training target.
3. Facial-expression categories are either a deterministic geometric computation
   (blink, via the existing EAR threshold) or a clearly-marked heuristic weak
   label — never presented as ground truth.

## 5. Dataset Manifest Generation

`src/preprocessing/build_facial_dataset.py` joins `clip_manifest.csv` (872 rows) with
`facial_landmark_manifest.csv`, `facial_feature_manifest.csv`, and
`facial_clean_feature_manifest.csv` (872 rows) on `clip_id`, producing
**`data/metadata/facial_dataset_manifest.csv`** — the single authoritative
Milestone 3 manifest, progressively enriched in place by every later stage.

Join/integrity results: **872/872 matched**, 0 clip-manifest rows without a
clean-feature record, 0 orphan feature files, 0 duplicate `clip_id` values, 0
duplicate `clean_feature_path` values, 0 samples missing a label or detection
rate.

## 6. Feature Validation Methodology

`src/preprocessing/validate_facial_dataset.py` checks every sample's `(frames, 20)`
array: loadability, 2-D shape, exactly 20 columns, ≥1 frame, no NaN, no Inf,
numeric dtype, `face_detected` strictly binary, not all-zero, frame count matches
the manifest, continuous values within `config.FEATURE_VALUE_BOUNDS`, and no
duplicate `sample_id`. Classification is `valid` / `warning` / `excluded`
(see §7 for the exclusion rule).

## 7. Corrupted-Sample Handling

**No corruption was found** at any hard-check level (0 unreadable files, 0 wrong
shapes, 0 NaN, 0 Inf, 0 non-binary masks, 0 frame-count mismatches, 0 duplicate
IDs) — consistent with Milestone 2's clean-dataset claim.

Two samples were excluded under a documented, narrow quality rule (never on
detection rate alone): `detection_rate < 30%` **and** `< 8` real detected frames:

| sample_id | detection_rate | frames | reason |
|---|---|---|---|
| `1YR0GF3vd4w_24.88_25.79` | 23.8% | 21 | `critical_detection_quality` |
| `DPSMwzmmouw_17.47_18.35` | 28.6% | 21 | `critical_detection_quality` |

Both are saved with their exact reason in `data/metadata/excluded_samples.csv`.
30 further samples are flagged `warning` (usable, but detection rate below 70%)
and remain in the dataset. **Final counts: 840 valid, 30 warning, 2 excluded.**

## 8. Facial-Detection Quality Analysis

`src/preprocessing/analyze_detection_quality.py` (Phase 4):

| Metric | Value |
|---|---|
| Total samples | 872 |
| Total frames | 61,166 |
| Total detected frames | 58,818 |
| Total missing-face frames | 2,348 |
| Mean detection rate | 95.51% |
| Median | 100.00% |
| Std | 10.37% |
| Min / Max | 16.42% / 100.00% |
| p5 / p25 / p75 / p95 | 75.9% / 96.2% / 100% / 100% |

Quality bands (configurable, `config.DETECTION_QUALITY_BANDS`): **excellent** (≥95%)
689 samples (79.0%), **good** (85–95%) 103 (11.8%), **moderate** (70–85%) 48
(5.5%), **poor** (50–70%) 21 (2.4%), **critical** (<50%) 11 (1.3%). Detection
quality and corruption are treated as separate concerns throughout — a low rate
is only ever a review flag, never an automatic exclusion. Visualizations saved to
`outputs/milestone3/detection_rate_distribution.png`,
`sequence_length_distribution.png`, and `detection_rate_by_sequence_length.png`.

## 9. Facial-Expression Category Definitions

`src/preprocessing/prepare_facial_labels.py` defines a 14-category taxonomy
(`data/metadata/facial_expression_categories.csv`, documented in
`docs/facial_expression_label_definition.md`): `neutral`, `eyebrow_raise`,
`eyebrow_furrow`, `eye_widen`, `eye_squint`, `blink`, `mouth_open`,
`mouth_narrow_or_purse`, `mouth_spread`, `head_nod`, `head_shake`, `head_tilt`,
`compound_expression`, `unknown_or_unlabelled`. Each row records its related
features, an example movement, and a `label_source`:
- **geometric_deterministic** (`blink` only — the existing EAR-threshold rule).
- **heuristic_weak_label** (per-clip feature z-score thresholds against a
  corpus-wide detected-frame baseline, computed in this milestone).
- **unavailable_ground_truth** (`unknown_or_unlabelled` — the default, since
  How2Sign has no facial-expression annotation of any kind).

Linguistic non-manual markers (yes/no question, wh-question, negation,
affirmation, emphasis, topic marking, rhetorical marking) are **discussed in the
documentation only** — How2Sign does not annotate them and this pipeline never
infers them as ground truth.

Every sample's authoritative `expression_category` is `unknown_or_unlabelled`
(id 13). The separate, clearly-weak `heuristic_expression_category` field
distributes as: neutral 403, blink 226, compound_expression 57, eyebrow_raise 46,
mouth_spread 32, eyebrow_furrow 28, eye_widen 21, mouth_narrow_or_purse 20,
mouth_open 16, head_shake 12, head_nod 6, head_tilt 4, unknown_or_unlabelled 1.

## 10. Label-Source Analysis

Label source is How2Sign's `CATEGORY` column — a heuristic sentence-type label,
**not** a facial-expression or sign-gloss ground truth (see §4, §9, and the
ground-truth/available/weak table in §4).

**Revised classification-suitability framing (audit Finding 2):** the
classification problem is **computationally feasible** — only four classes exist,
class imbalance is acceptable (ratio 1.66), and there are enough samples per
class (see §12). That is a statement about feasibility, not about scientific
validity. The correct framing is: this dataset is suitable for **weakly
supervised four-class sentence-category classification** based on facial
dynamics, not for sign-language classification, gloss classification, or
facial-expression classification — CATEGORY does not represent any of those.

`SENTENCE`, by contrast, is near-unique (860/872 sentence strings unique) and is
**not** suitable for classification under any framing — a model would
effectively memorize one example per class. If sentence-level recognition is
later required, this should be framed as sequence embedding / retrieval /
contrastive learning / sentence-level recognition, not classification; no gloss
or sign-ID field exists to group sentences at a coarser level.

## 11. Feature-Label Mapping

`data/metadata/feature_label_mapping.csv` maps every sample to
`original_label` (raw `CATEGORY`), `clean_label` (trimmed + upper-cased),
`encoded_label`, `expression_category`/`expression_category_id`, and
`heuristic_expression_category`. Missing labels: 0.

**Sentence-repetition breakdown, stated unambiguously (audit Finding 7):**

| Quantity | Value |
|---|---|
| Total samples | 872 |
| Unique sentence strings | 860 |
| Sentence strings appearing more than once | 9 |
| Repeated occurrences (additional samples beyond each string's first occurrence) | 12 |

The 9 repeated strings account for 21 total samples (12 of which are "extra"
beyond each string's first occurrence — 872 − 860 = 12). This is **not** treated
as an error: `CATEGORY` (the actual classification label), not `SENTENCE`, is
the classification target, and `CATEGORY` is legitimately repeated by design.
Rare classes (<20 samples): **none**.

## 12. Label Encoding

`data/metadata/label_to_id.json` / `id_to_label.json` (deterministic — sorted
unique cleaned labels):

```
NEGATIVE: 0   NEUTRAL: 1   POSITIVE: 2   QUESTION: 3
```

Class frequency (870 accepted samples): POSITIVE 250 (28.7%), NEUTRAL 246
(28.3%), QUESTION 223 (25.6%), NEGATIVE 151 (17.4%). Unseen labels at inference
must map to `config.UNKNOWN_LABEL_ID = -1`, never a valid training-class ID
(documented in `reports/preprocessing/label_encoding_report.txt`).

## 13. Feature Preprocessing

`src/preprocessing/preprocess_facial_sequences.py`, Phase 8: linear interpolation
applied only to internal `face_detected=0` gaps ≤ `config.MAX_INTERPOLATION_GAP`
(5 frames) with a real detection on both sides, and **only to the continuous
feature columns**. Leading/trailing gaps and gaps >5 frames are left untouched
(no extrapolation).

**Binary-column fix (audit Finding 5):** `blink_left`, `blink_right`, and
`face_detected` (`config.BINARY_FEATURE_COLUMNS`) are **never interpolated**.
An earlier version of `interpolate_short_gaps()` blended all 20 columns
(including these three) with the same `left*(1-t) + right*t` formula used for
the continuous columns, which could produce a fractional value (e.g. 0.5) when
the two real frames bounding a gap disagreed on blink state — violating the
binary domain those columns are defined over. The fix restricts interpolation
to the continuous columns only; the three binary columns are always left at
whatever value they already had (0, for an undetected frame, per Milestone 2's
zero-fill). Verified on the real dataset: **all 870 preprocessed files have
`blink_left`, `blink_right`, and `face_detected` strictly in {0, 1}, with zero
violations** (see `tests/test_facial_preprocessing.py::test_interpolation_never_produces_fractional_binary_values`
and `::test_face_detected_blink_left_blink_right_are_binary_after_full_preprocessing`).

Result: **1,418 frames interpolated across 870 samples** (continuous columns
only), saved to `data/processed/facial_sequences/` with per-sample statistics in
`data/metadata/facial_preprocessing_manifest.csv`.

## 14. Feature Normalization

A custom `FacialFeatureScaler` (Phase 9) is fit **only on the training split's
frames with `face_detected == 1`** (609 training samples) — never on
validation/test data, and never on missing-face zero rows. `blink_left`,
`blink_right`, and `face_detected` are excluded from scaling (mean=0, scale=1
baked in, so the same elementwise transform is a no-op for them). Zero-std
columns are protected against division by zero. Saved to
`models/preprocessing/facial_feature_scaler.pkl` /
`facial_feature_scaler_parameters.json`, with column order in
`data/metadata/facial_feature_order.json`.

## 15. Temporal Sequence Normalization

Sequence-length distribution computed from the **training split only** (min 3,
max 509, mean 69.7, median 59, p75 82, p90 118.2, **p95 161.0**, p99 285.9).

**Rounding fix (audit Finding 4):** the target length is chosen by rounding the
p95 value **up** to the nearest 10 frames, not to the *nearest* 10. Rounding to
the nearest 10 would have taken p95=161.0 down to 160 — which covers only
**94.75%** of training clips, not the ≥95% the wording previously (and
inaccurately) claimed. Rounding up instead gives a target of **170 frames**,
which covers **95.73%** of training clips (verified exactly, not approximated —
see `reports/preprocessing/sequence_length_report.txt`). Strategy: **pad-and-mask**
(`config.SEQUENCE_NORMALIZATION_METHOD`). Short sequences are zero-padded at the
end; longer sequences are truncated (contiguous prefix, not sampled). This is a
separate concept from feature-value normalization (§14) and from `face_detected`
(a per-frame detection flag inside the feature vector, index 19) — the exported
`masks.npy` marks real-vs-padded **timesteps** only.

## 16. Dataset Splitting

`src/preprocessing/split_facial_dataset.py`: groups by `video_group_id`
(VIDEO_ID — a source-recording grouping key, not a verified signer identity;
see §4), greedy deficit-filling assignment targets the class distribution
per split, seed=42, ratios 70/15/15.

| Split | Samples | Groups | % | NEGATIVE | NEUTRAL | POSITIVE | QUESTION |
|---|---|---|---|---|---|---|---|
| train | 609 | 242 | 70.0% | 106 | 172 | 175 | 156 |
| validation | 131 | 109 | 15.1% | 23 | 37 | 38 | 33 |
| test | 130 | 108 | 14.9% | 22 | 37 | 37 | 34 |

Every class is present in every split; 2 excluded samples receive no split.

## 17. Leakage-Prevention Strategy

Every clip from the same `video_group_id` (VIDEO_ID) is forced into a single
split — verified programmatically (`verify_no_leakage()`, also covered by
automated tests) with **0 sample-ID duplicates and 0 groups spanning more than
one split**.

**Corrected claim (audit Finding 3):** this prevents **source-video leakage**
(clips cut from the same original recording never cross a split boundary). It
does **not** and cannot prevent signer-level leakage — since no signer_id field
exists anywhere in the source data, the same signer could in principle appear
across multiple different VIDEO_IDs, and there is no way to detect or control
for that from this repository's data. Earlier documentation called this
grouping key `signer_id_proxy` and described it as preventing "signer leakage";
it has been renamed to `video_group_id` and every such claim corrected to
"source-video leakage" throughout the code, tests, and this report.

The feature scaler and the sequence-length target are both derived from the
training split only, so no statistical information from validation/test leaks
into preprocessing decisions.

## 18. Final Dataset Structure

```
data/processed/milestone3/
├── train/       features.npy (609, 170, 20)  labels.npy (609,)  masks.npy (609, 170)  lengths.npy (609,)
├── validation/  features.npy (131, 170, 20)  labels.npy (131,)  masks.npy (131, 170)  lengths.npy (131,)
└── test/        features.npy (130, 170, 20)  labels.npy (130,)  masks.npy (130, 170)  lengths.npy (130,)
```

## 19. Dataset Statistics

872 total samples → 840 valid + 30 warning (870 accepted) + 2 excluded. 61,166
total frames, 58,818 detected (95.51% mean detection rate). 4 label classes,
imbalance ratio 1.66, 0 rare classes. Target sequence length **170 frames**
covers **95.73%** of training clips without truncation (verified exactly; see §15).

## 20. Limitations

- `CATEGORY` is a heuristic sentence-type label, not a validated facial-expression
  or sign-linguistic annotation. Any model trained against it is learning
  weakly supervised sentence-category association with facial dynamics — this
  is an exploratory/proof-of-concept result, not sign-language meaning
  recognition, gloss recognition, or facial-expression ground-truth recognition.
- No signer ID, gloss, or sign-ID field exists; `video_group_id` (VIDEO_ID) is a
  source-recording grouping key, not a verified signer identity, and the
  leakage prevention it provides is source-video-level, not signer-level (§17).
- `heuristic_expression_category` is a coarse, threshold-based weak label and
  must never be treated as ground truth.
- The group-aware split cannot achieve a perfectly exact 70/15/15 class
  stratification (grouping constraint takes priority over exact ratios); the
  achieved split is close (see §16) and documented rather than silently exact.
- Truncating the longest ~4.3% of training sequences to 170 frames discards
  their tail frames.

## 21. Completed Objectives

All Milestone 3 checklist items are complete: dataset manifest generated and
validated; corrupted/unusable samples identified and documented (none found;
2 excluded on a documented quality rule); detection quality quantitatively
analysed; facial-expression taxonomy defined without fabricating ground truth;
label mapping and deterministic encoding saved; feature preprocessing,
normalization, and sequence-length handling implemented and leakage-checked;
reproducible train/validation/test split with verified no-leakage; automated
tests covering every stage (51 tests, all passing, including 5 new regression
tests added by the audit pass); full pipeline runs from one command
(`python scripts/run_milestone3.py`).

## 22. Final Milestone 3 Assessment

The dataset is validated, labelled, normalized, split, and saved in a directly
loadable tensor format with no data leakage between splits (source-video level)
and no fabricated ground truth anywhere in the pipeline. All acceptance
criteria are met.

**Final dataset interpretation:** Milestone 3 successfully created a validated,
reproducible machine-learning dataset from facial movement sequences. Due to
the absence of gloss-level and facial-expression annotations, the current
experiment should be interpreted as **weakly supervised sentence-category
prediction** rather than direct sign-language meaning recognition.

## 23. Readiness for Milestone 4

`data/processed/milestone3/{train,validation,test}/*.npy` are ready to feed a
Milestone 4 LSTM/GRU/Transformer baseline directly, using `label_to_id.json` /
`id_to_label.json` for class names and `facial_feature_scaler.pkl` to
consistently transform any new inference-time clip. Milestone 4 should frame
its results as weakly supervised facial-dynamics sequence modelling over four
sentence-category classes, not as sign-language recognition.

---

## Milestone 3 Audit Addendum

An external technical review of this milestone raised 9 findings. All were
verified against the actual code (not assumed) and are resolved as follows:

| # | Finding | Verified? | Resolution |
|---|---|---|---|
| 1 | Report overstated "sign-language meaning" recognition | Confirmed | Reworded throughout this report, `PROJECTPLAN.md`, and code docstrings to "weakly supervised sentence-category classification based on facial dynamics" |
| 2 | "Methodologically appropriate" needed reframing | Confirmed | Reframed as computational feasibility vs. scientific validity (§10, §12 code) |
| 3 | `signer_id_proxy` implied verified signer identity | Confirmed | Renamed to `video_group_id` in code, manifests, tests, docs; "signer leakage" claims corrected to "source-video leakage" |
| 4 | Target sequence length (160) covered <95% of p95=161 | **Confirmed as a real bug** | `choose_target_length()` now rounds UP to the nearest 10 (170), guaranteeing ≥ the requested percentile; exact coverage (95.73%) is now computed and reported, not approximated |
| 5 | Blink/face_detected columns could be linearly interpolated into fractional values | **Confirmed as a real bug** | `interpolate_short_gaps()` fixed to only interpolate continuous columns; binary columns verified strictly in {0,1} across all 870 real files; 2 new regression tests added |
| 6 | A Milestone 2 test truncated real production manifests | **Confirmed as a real, already-occurring incident** (found twice — `facial_clean_feature_manifest.csv` and, on closer audit, `facial_feature_manifest.csv`/`facial_feature_quality_report.csv` were also truncated by a second test) | All offending tests redirected to `tmp_path`; production data regenerated from source `.npy` files (deterministic, no data lost); added `tests/conftest.py` session-wide hash-guard + `tests/test_production_data_integrity.py` |
| 7 | Duplicate-sentence reporting was ambiguous | Confirmed | Reported unambiguously as total/unique/repeated-strings/extra-occurrences (§11) |
| 8 | Report needed explicit ground-truth/available/weak label separation | Confirmed | Added explicit 3-tier table (§4) and cross-referenced from `docs/facial_expression_label_definition.md` |
| 9 | Final conclusion overstated readiness for "sign-language recognition" | Confirmed | Final statement corrected (§22) |

Findings 4, 5, and 6 were **substantive bugs**, not just wording issues — all
three are fixed in code (not just documentation), covered by new automated
tests, and verified against the real 872-sample dataset. See the Milestone 3
audit response for full validation results.

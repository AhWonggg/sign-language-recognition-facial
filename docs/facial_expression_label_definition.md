# Facial-Expression Label Definition (Milestone 3, Phase 5)

How2Sign, as used in this project, ships **sentence-level English translations and clip timing only**. It does not ship facial-expression annotations, non-manual-marker annotations, or sign glosses. Every category below is therefore either a deterministic geometric computation from Milestone 2's landmark features, or a heuristic weak label computed in this milestone from simple feature-value thresholds - **never** a manually verified or dataset-provided ground truth.

## Taxonomy

| ID | Category | Description | Related features | Example movement | Label source |
|----|----------|--------------|-------------------|-------------------|--------------|
| 0 | neutral | Resting face; no eyebrow/eye/mouth/head signal departs from baseline. | eyebrow_left_raise, eyebrow_right_raise, mouth_opening, mouth_width, head_velocity | Face at rest between signs. | heuristic_weak_label |
| 1 | eyebrow_raise | Eyebrows lifted above resting baseline. | eyebrow_left_raise, eyebrow_right_raise, eyebrow_distance | Brows lifted, often co-occurring with yes/no questions. | heuristic_weak_label |
| 2 | eyebrow_furrow | Eyebrows drawn together/lowered relative to baseline. | eyebrow_distance, eyebrow_left_raise, eyebrow_right_raise | Brows drawn in, often co-occurring with wh-questions or negation. | heuristic_weak_label |
| 3 | eye_widen | Eyes opened wider than baseline. | eye_left_ratio, eye_right_ratio, eye_avg_ratio | Eyes widened for emphasis or surprise. | heuristic_weak_label |
| 4 | eye_squint | Eyes narrowed relative to baseline. | eye_left_ratio, eye_right_ratio, eye_avg_ratio | Eyes narrowed, e.g. for concentration or intensification. | heuristic_weak_label |
| 5 | blink | Eye-aspect-ratio drops below the Milestone 2 blink threshold. | blink_left, blink_right | A blink event during signing. | geometric_deterministic |
| 6 | mouth_open | Mouth opening exceeds baseline. | mouth_opening | Mouth opened wider than resting. | heuristic_weak_label |
| 7 | mouth_narrow_or_purse | Mouth width reduced relative to baseline. | mouth_width | Lips pursed/narrowed. | heuristic_weak_label |
| 8 | mouth_spread | Mouth width increased relative to baseline. | mouth_width | Mouth corners spread wider than resting. | heuristic_weak_label |
| 9 | head_nod | Elevated head movement dominated by vertical (pitch) rotation. | head_pitch, head_velocity | Vertical head bob, often associated with affirmation. | heuristic_weak_label |
| 10 | head_shake | Elevated head movement dominated by horizontal (yaw) rotation. | head_yaw, head_velocity | Side-to-side head turn, often associated with negation. | heuristic_weak_label |
| 11 | head_tilt | Elevated head movement dominated by roll (tilt) rotation. | head_roll, head_velocity | Head tilted to one side, e.g. rhetorical/topic marking. | heuristic_weak_label |
| 12 | compound_expression | Two or more non-head categories triggered simultaneously. | any combination of the above | Simultaneous eyebrow raise and mouth opening. | heuristic_weak_label |
| 13 | unknown_or_unlabelled | No facial-expression ground truth or reliable heuristic signal available. | n/a | n/a | unavailable_ground_truth |

## Ground-truth availability summary (Milestone 3 audit, Finding 8)

| Tier | Confidence | Manually annotated? | Example |
|------|------------|----------------------|---------|
| Ground truth | n/a | n/a | **None available.** How2Sign ships no facial-expression, non-manual-marker, or sign-gloss annotation of any kind. |
| Deterministic geometric | High (deterministic given the landmarks) | No - rule-based, not manually verified | `blink` (EAR threshold) |
| Heuristic weak label | Low - a coarse proxy, not validated | No | `eyebrow_raise`, `mouth_open`, `head_nod`, etc. |
| Available sentence-level label (separate concept, not a facial-expression category) | n/a - heuristic sentence-type classification, not facial-expression confidence | No | `label_text` (CATEGORY: QUESTION/NEGATIVE/POSITIVE/NEUTRAL) |

## Label-source legend

- **geometric_deterministic** - directly computed from landmark geometry with a fixed, documented threshold (e.g. the EAR-based blink rule from `src/face_features.py`). Deterministic given the landmarks, but not manually verified against true linguistic meaning.
- **heuristic_weak_label** - assigned by `classify_heuristic_expression()` in `src/preprocessing/prepare_facial_labels.py` from simple per-clip feature z-score thresholds. A coarse proxy only - stored in the separate `heuristic_expression_category` column and never merged into the ground-truth `expression_category` field.
- **unavailable_ground_truth** - no annotation of any kind exists. Every sample's authoritative `expression_category` is `unknown_or_unlabelled` for this reason.

## Linguistic non-manual markers (discussion only, not assigned)

Sign languages commonly encode grammatical information through non-manual markers such as:

- `yes_no_question`
- `wh_question`
- `negation`
- `affirmation`
- `emphasis_or_intensification`
- `topic_marking`
- `conditional_or_rhetorical_marking`

These are documented here for context (they motivate *why* the taxonomy above includes eyebrow/head categories relevant to sign language) but **How2Sign does not annotate them and this pipeline does not infer them**. Any future attempt to infer these linguistic categories from feature values alone would be a heuristic hypothesis, not a validated label, and must be documented as such wherever it is used.

## Relationship to `label_text` / `encoded_label`

`label_text`/`clean_label`/`encoded_label` (see `feature_label_mapping.csv`) are a **completely separate concept** from the facial-expression taxonomy above: they come from How2Sign's CATEGORY column, a heuristic sentence-type classification (QUESTION/NEGATIVE/POSITIVE/NEUTRAL) derived from the English sentence text, not from the face at all. Do not conflate a clip's sentence-type label with its facial-expression category.
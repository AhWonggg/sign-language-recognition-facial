# WLASL Dataset Quality Filtering Policy

Defines the quality rules applied to each downloaded clip before it is
included in a full-corpus feature-extraction run. This is a **flagging**
policy, not a deletion policy: clips that fail a rule are recorded and
excluded from the *specific* experiment(s) the rule concerns, never removed
from `dataset/videos/` or `dataset/processed/`. All flags are computed and
recorded per-clip so decisions stay auditable and reversible.

Informed by `reports/preprocessing/subset_validation/subset_quality_report.csv`
(30-clip pilot) and `reports/preprocessing/anomalous_video_review.md`
(manual review of the 3 clips that pilot flagged).

---

## 1. Video-level minimum requirements (hard gate)

A clip must pass all of the following to be eligible for extraction at all.
Failing any of these means the file itself is unusable, not just
low-quality:

| Check | Rule | Rationale |
|---|---|---|
| Readable | `cv2.VideoCapture(path).isOpened()` succeeds | Corrupt/incomplete download |
| Frame count | `frame_count > 0` | Empty or zero-length file |
| Valid FPS | `fps > 0` (and finite) | Corrupt container metadata; downstream duration/velocity features divide by fps |

Clips failing this gate are recorded in a `video_hard_fail` list with the
OpenCV error/condition and excluded from all extraction. This mirrors the
existing `scripts/check_videos.py` `valid` check.

## 2. Face modality — record only, do not auto-reject

Facial contribution to gloss classification is an open research question in
this project, so face-detection quality is **recorded, not gated**. Every
clip gets a `face_detection_rate` (fraction of frames with
`face_detected == 1`, from `src.face_features.CLEAN_FEATURE_COLUMNS`).

- No minimum threshold is enforced automatically.
- Clips with `face_detection_rate == 0.0` are flagged for manual review
  (`face_zero_detection`) rather than excluded outright — as seen with
  video 56556, a 0.0 rate can be a face-landmarker false negative on a
  clip where the face is actually visible, not evidence the sample is
  invalid. See `reports/preprocessing/anomalous_video_review.md` §1.
- Face-fusion experiments should read this column and decide their own
  cutoff (e.g. exclude `face_detection_rate < 0.5`) rather than relying on
  clips having been pre-filtered.

## 3. Hand modality — record detection percentage

Every clip gets a `hand_detection_rate` (fraction of frames where
`is_valid_hand()` is true for either hand, from
`src.hand_pose_features`). No automatic rejection threshold; hands are
central to sign recognition so a low rate is a meaningful per-clip quality
signal to carry into modeling (e.g. as a sample weight or a documented
caveat) rather than a reason to silently drop data before it's been seen at
scale. Recorded for every clip in the corpus quality report.

## 4. Pose modality — record detection percentage

Every clip gets a `pose_detection_rate` (fraction of frames with
`pose_detected == 1`, from `src.hand_pose_features.POSE_FEATURE_COLUMNS`).
Same treatment as hand: record, don't auto-reject. Pilot data shows pose
detection is the most reliable modality (mean 0.9785, min 0.7236 across the
30-clip pilot), so a low pose rate on a full-corpus clip is a stronger
signal of a genuinely bad clip than a low face or hand rate.

## 5. Temporal checks — frame-count flags

Isolated WLASL sign clips are expected to run roughly **50-200 frames**
(consistent with the pilot's median and with WLASL's published clip
lengths). Two flags:

| Flag | Rule | Action |
|---|---|---|
| `too_short` | `frame_count < 8` | Exclude from extraction — not enough frames for temporal features (velocity/window features need multiple consecutive frames); record in exclusion list |
| `too_long` | `frame_count > 300` | Exclude from full-corpus extraction **unless manually approved** — record in a review queue, do not auto-drop from the metadata, but do not run the pipeline on it by default |

`too_long` at 300 frames is intentionally generous relative to the ~50-200
frame norm (roughly 2x the observed max in normal clips) so it catches
genuine outliers without false-flagging slightly-long-but-valid signs. The
pilot's two `too_long` cases (70323: 7332 frames, 70348: 9523 frames) were
manually reviewed (§ anomalous_video_review.md) and confirmed to be
raw/untrimmed multi-minute lesson videos, not isolated signs, i.e. genuine
excludes rather than borderline cases — supporting 300 as a workable cutoff
rather than a threshold that needs raising.

`too_short` at 8 frames is set well below the pilot's observed minimum (23
frames, which passed full pipeline validation) so it only catches clips too
short to be usable at all, not merely short signs.

## 6. Secondary signal: resolution anomaly (recommended, not a hard gate)

Both `too_long` clips found in the pilot (70323, 70348) were also at
626x360, versus the corpus norm of 1280x720. Resolution mismatch alone is
not sufficient to exclude a clip (some legitimate source videos may differ),
but combined with `too_long` it is strong corroborating evidence of a
raw/untrimmed source video rather than a trimmed isolated-sign clip.
Recommendation: record `resolution` for every clip and treat
`too_long AND resolution != mode(resolution)` as a high-confidence
auto-flag for the manual review queue, rather than requiring a human to
open every `too_long` video from scratch.

## 7. What gets excluded automatically vs. what needs manual review

| Condition | Automatic outcome |
|---|---|
| Fails §1 (unreadable / 0 frames / invalid fps) | Excluded from extraction, logged |
| `too_short` (< 8 frames) | Excluded from extraction, logged |
| `too_long` (> 300 frames) | **Not** processed by default; queued for manual review/approval |
| `face_detection_rate == 0.0` | Processed normally (hand/pose); flagged for manual face-modality review |
| Low hand/pose detection rate | Processed normally; rate recorded, no automatic exclusion |

No rule in this policy deletes files from `dataset/videos/` or
`dataset/processed/`. "Excluded" means: not included in the manifest passed
to the training pipeline for the affected modality/experiment, with the
reason recorded in the quality report. Exclusion lists are data (CSV/JSON),
not destructive filesystem operations, so any decision here is reversible
by re-including a video_id.

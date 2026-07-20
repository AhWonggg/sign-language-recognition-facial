# WLASL100 -> WLASL300 Migration Report

Date: 2026-07-20
Source: `<external WLASL source repo>` (raw WLASL corpus, download tooling)
Target: this repo (`sign-language-recognition-facial`)

## Summary

| Metric | Value |
|---|---|
| Target classes | 300 (official `wlasl_class_list.txt` / `nslt_300.json` ordering, classes 0-299) |
| Classes with >=1 video instance in source metadata | 299 (class 163, "student", has 0 instances in `WLASL_v0.3.json` itself - an upstream data gap, not something this migration can fix) |
| Total WLASL300 video instances (metadata) | 5,101 |
| Videos successfully downloaded | 1,872 (36.7%) - 723 already present from the WLASL100 milestone + 1,149 newly downloaded |
| Failed downloads | 3,229 (63.3%), almost entirely dead/removed YouTube links |
| Quality-approved for extraction | 1,551 / 1,872 (0 hard-fail, 0 too-short, 321 too-long and excluded from extraction, not deleted) |
| Feature extraction success | 1,551 / 1,551 (100%) - 1,515 fully ok, 36 `ok_face_flagged` (face detection failed but hand/pose good, kept in-scope) |
| Raw face landmarks (1,434-dim) | 1,551 / 1,551 flattened, padded/truncated to 117 frames (95th percentile) |
| Final split (non-excluded) | train 1,043 videos / 296 classes, val 202 videos / 199 classes, test 300 videos / 296 classes |
| Excluded (low-data tier, <=2 samples) | 6 videos / 3 classes (birthday, live, crazy) |
| Validation | 1,545 / 1,545 pass - 0 NaN, 0 Inf, 0 signer leakage, 0 label-mapping problems |

## Phase 1: Source audit

The source repo (`<external WLASL source repo>`) already contained the full WLASL2000
metadata (`start_kit/WLASL_v0.3.json`, `dataset/metadata/wlasl_metadata_updated.csv`
with 21,083 instances across all 2,000 official classes) as well as the canonical
per-class benchmark ordering used by the original WLASL paper
(`code/I3D/preprocess/wlasl_class_list.txt` and `nslt_300.json`). The existing
WLASL100 dataset in this repo turned out to already be an exact match for the
official top-100 classes (class ids 0-99) by that ordering, so WLASL300 was built
as a strict superset (classes 0-299) rather than an independent or arbitrary cut -
this keeps the two datasets directly comparable and avoids the "do not mix
WLASL100/WLASL300" requirement by construction.

## Phase 2: Metadata

`dataset/metadata/wlasl300_metadata.csv` was built directly from `WLASL_v0.3.json`
+ `wlasl_class_list.txt`, preserving `video_id`, `gloss`, `class_id`, `signer_id`,
the original WLASL `split` field (kept for reference only - Phase 7 builds a
separate signer-safe split for training), the yt-dlp source `url`, and a live
`exists` check. Every row is reproducible from the source repo's own files with
no manual curation.

## Phase 3: Download

`<external WLASL source repo>/scripts/download_wlasl300_subset.py` (new script,
mirrors the existing WLASL100 downloader but runs 12-way concurrent and covers
the full 0-299 class range) was run against the SOURCE repo. It skips any
video already on disk, so the 723 videos already downloaded for WLASL100 were
reused rather than re-fetched. Of the 3,063 net-new instances (classes 100-299),
1,149 downloaded successfully and 1,914 failed - overwhelmingly `yt-dlp`
reporting the source URL as unavailable (removed/private video), a well-known
characteristic of the WLASL dataset given how much time has passed since it was
published. This is the single largest limitation of this migration (see below).

## Phase 4: Quality filtering

`scripts/build_wlasl300_quality_report.py` applied the same policy as the
existing WLASL100 readiness check (`docs/wlasl_quality_policy.md`): unreadable/
zero-frame/invalid-fps videos are hard failures (0 found), clips under 8 frames
are excluded (0 found), clips over 300 frames are excluded pending manual review
(321 found - not deleted, just excluded from the extraction scope via
`exclude_reason` in `reports/preprocessing/wlasl300_quality_report.csv`).

## Phase 5: Copy into this repo

`scripts/copy_wlasl300_assets.py` copied the 1,149 newly-downloaded videos from
the source repo into `dataset/videos/` here (the 723 WLASL100 overlap videos
were already present and were skipped, not duplicated). `dataset/metadata/dataset_version.json`
records `{"dataset": "WLASL300", "classes": 300, "classes_with_data": 299, "source": "WLASL", "date": "2026-07-20", ...}`.
WLASL100's own videos, processed features, and reports were not touched.

## Phase 6: Feature extraction

`scripts/run_wlasl300_extraction.py` runs the same four-stage MediaPipe pipeline
as the existing WLASL100 runner (`scripts/run_full_extraction.py`) - unchanged
feature engineering, unchanged MediaPipe settings - but writes to a fully
separate tree, `dataset/processed/wlasl300/{landmarks/{face,hand,pose},face,hand,pose,raw_face}`,
so none of WLASL100's processed data or manifests were touched or overwritten.

**Bug found and fixed during this run:** the shared module
`src/preprocessing/extract_hand_pose_features.py`'s batch entry point
(`process_clips`) never forwarded its `hand_landmark_dir`/`pose_landmark_dir`
parameters to the per-clip worker (which already supported them) - it silently
read from the hardcoded WLASL100 landmark paths instead. This caused the first
extraction attempt to correctly process only the 611 videos that happened to
overlap with WLASL100's already-extracted landmarks, and fail the other 940
with "missing landmark file". Fixed by adding the two missing passthrough
parameters (backward-compatible: default values unchanged, so
`run_full_extraction.py`'s WLASL100 behavior is unaffected since it never
passed these arguments). After the fix, all 1,551 quality-approved videos
extracted successfully with 0 failures.

Both the engineered 20-dim face features and the raw 478x3 (flattened to 1,434-dim,
padded/truncated to 117 frames) facial landmark arrays were produced for every
video, per the requirement to keep both representations available for future
facial-encoder experiments.

## Phase 7: Signer-safe split

`scripts/build_wlasl300_split.py` reuses WLASL100's split algorithm exactly
(`scripts/build_multimodal_split.py`): per-class tiering by sample count
(`<=2` excluded as low-data, `3-4` train/test only, `>=5` full 70/15/15
train/val/test), with whole-signer assignment to splits (never split a single
signer's samples across train/val/test) and a hard post-hoc leakage check.
Result: 0 signer-leakage rows flagged, 0 classes missing an expected split.

Three classes (birthday, live, crazy) had only 2 downloaded+extracted samples
each and were excluded entirely under the low-data rule, rather than being
force-split.

## Phase 8: Validation

`scripts/validate_wlasl300_dataset.py` checked every non-excluded split row for:
file presence and shape (face `(frames,20)`, hand `(frames,132)`, pose `(frames,32)`,
raw_face `(117,1434)`), NaN/Inf, independent signer-leakage re-verification, and
gloss<->class_id consistency between metadata and split. All 1,545 rows passed
every check.

## Remaining limitations

1. **YouTube link rot dominates dataset size.** Only 36.7% of the official
   WLASL300 instance list is actually downloadable today. This is a property
   of the source dataset's age, not of this pipeline - re-running the same
   download script months from now would likely yield fewer, not more, videos
   as further links die.
2. **Class 163 ("student") has zero data** - `WLASL_v0.3.json` itself lists no
   instances for this gloss, so WLASL300 as built here effectively covers 299
   classes, not exactly 300.
3. **New classes are sparser than the original 100.** Classes 0-99 average 7.3
   downloaded videos/class (from the earlier, evidently more complete WLASL100
   download pass); classes 100-299 average 5.7/class. Expect noisier per-class
   metrics on the newly-added classes.
4. **Validation split coverage is uneven.** 199/296 non-excluded classes have a
   val split; the rest fall into the `train_test` tier (3-4 total samples) by
   design and skip validation entirely to avoid a meaningless 1-sample val set.
5. **321 downloaded videos were never extracted** (too-long, >300 frames,
   flagged for manual review rather than auto-excluded permanently) - they
   remain on disk and in the quality report for a future manual pass.
6. No models were trained as part of this migration, per the task scope -
   `outputs/models/`, the existing WLASL100 training scripts, and all prior
   ablation reports were left untouched.

# Migration Backup Audit: How2Sign → WLASL

Records the WLASL-to-target migration performed on 2026-07-20, sourced from
`<external WLASL source repo>`. Pre-migration state was committed as
`c9b9d2e` ("Snapshot Milestone 3/4 How2Sign work before WLASL migration") so
nothing described below is unrecoverable via git history even where a file
is moved on disk.

**Zero files were deleted.** Everything obsoleted by the WLASL pipeline was
moved under `_archive_how2sign/` (preserving its original relative path),
never removed from disk. `<external Capstone folder>/how2sign.zip`, which the task
asked to remove, was already absent from disk before this migration started
(verified directly) - no action was needed for it.

## Files copied in (WLASL → target)

| Source (WLASL repo) | Destination | Notes |
|---|---|---|
| `dataset/videos/` (1015 files, 1.56GB) | `dataset/videos/` | new |
| `dataset/metadata/` (20 files, 3MB) | `dataset/metadata/` | new; includes `wlasl_metadata.csv`, `multimodal_split.csv`, per-modality manifests |
| `dataset/processed/` (3704 files, 573MB) | `dataset/processed/` | new; `face/`, `hand/`, `pose/`, `labels/` engineered feature arrays |
| `models/face_landmarker.task` (3.7MB) | `models/face_landmarker.task` | **overwrote** a 375-byte placeholder/stub |
| `models/hand_landmarker.task` (7.8MB) | `models/hand_landmarker.task` | **overwrote** a 781-byte placeholder/stub |
| `models/pose_landmarker.task` (9.4MB) | `models/pose_landmarker.task` | **overwrote** a 939-byte placeholder/stub |
| `src/config.py` | `src/config.py` | **overwrote**; WLASL-retargeted paths/constants |
| `src/face_features.py` | `src/face_features.py` | **overwrote**; feature engineering logic unchanged from original, only paths retargeted |
| `src/hand_pose_features.py` | `src/hand_pose_features.py` | **overwrote** |
| `src/frame_preprocessing.py` | `src/frame_preprocessing.py` | **overwrote** |
| `src/labels.py` | `src/labels.py` | new; WLASL gloss lookup, replaces `prepare_facial_labels.py`'s sentence/category approach |
| `src/preprocessing/extract_facial_landmarks.py` | `src/preprocessing/extract_facial_landmarks.py` | **overwrote** |
| `src/preprocessing/extract_facial_features.py` | `src/preprocessing/extract_facial_features.py` | **overwrote** |
| `src/preprocessing/extract_hand_pose_landmarks.py` | `src/preprocessing/extract_hand_pose_landmarks.py` | **overwrote** |
| `src/preprocessing/extract_hand_pose_features.py` | `src/preprocessing/extract_hand_pose_features.py` | **overwrote** |
| `scripts/*.py` (10 files: build_multimodal_split, build_class_distribution_report, build_extraction_readiness_report, check_videos, download_wlasl_subset, inspect_anomalous_videos, run_full_extraction, test_single_video, update_wlasl_metadata_exists, validate_subset_extraction) | `scripts/` | new; the actual WLASL dataset-build/validation scripts |
| `docs/wlasl_quality_policy.md` | `docs/wlasl_quality_policy.md` | new |
| `reports/preprocessing/anomalous_video_review.md`, `class_distribution.png`, `class_distribution_report.csv`, `full_corpus_readiness.csv`, `proposed_exclusions.csv`, `subset_validation/` | `reports/preprocessing/` | new; merged alongside existing How2Sign reports |

Not copied (out of the requested migration scope, part of the upstream
WLASL GitHub project rather than this project's own work):
`WLASL/code/` (I3D, TGCN reference model implementations), `WLASL/start_kit/`,
`WLASL/wlasl_env/`.

## Files archived (moved to `_archive_how2sign/`, reason each)

All of these are How2Sign-specific or depend on config constants/data that
no longer exist once `src/config.py` was replaced with the WLASL version
(e.g. `CLIP_MANIFEST_PATH`, the facial-expression-scaler paths, Milestone
9-11 sequence-normalization/split constants).

| File | Reason |
|---|---|
| `src/preprocessing/filter_how2sign.py` | Parses How2Sign's realigned CSV `CATEGORY`/`SENTENCE` columns directly |
| `src/preprocessing/extract_video_clips.py` | Builds a clip manifest from How2Sign's `START_REALIGNED`/`END_REALIGNED` columns |
| `src/preprocessing/dataset_analysis.py` | Reports built entirely on How2Sign's `selected_sentences.csv` |
| `src/preprocessing/extract_and_crop_how2sign.py` | Orchestration keyed to How2Sign's multi-volume zip + `rgb_front.mp4` naming |
| `src/preprocessing/extract_selected_from_zip.py` | Keyed to How2Sign's `-rgb_front.mp4` filename pattern |
| `src/preprocessing/build_facial_dataset.py` | Hardcodes How2Sign's `VIDEO_ID`/`SENTENCE`/`CATEGORY`/`clip_manifest.csv` schema |
| `src/preprocessing/prepare_facial_labels.py` | Builds the How2Sign sentence-derived facial-expression taxonomy; not applicable to WLASL gloss labels |
| `src/preprocessing/build_multimodal_dataset.py` | Depends on the How2Sign manifest schema above |
| `src/preprocessing/split_facial_dataset.py` | Superseded by WLASL's own `scripts/build_multimodal_split.py`; the split result is already provided in `dataset/metadata/multimodal_split.csv` |
| `src/preprocessing/validate_facial_dataset.py` | Superseded by WLASL's `scripts/validate_subset_extraction.py` / `build_extraction_readiness_report.py` |
| `src/preprocessing/validate_multimodal_dataset.py` | Same as above |
| `src/preprocessing/analyze_detection_quality.py` | Superseded by WLASL's own quality-report scripts; references old config paths |
| `src/preprocessing/preprocess_facial_sequences.py` | Depends on Milestone 9-11 sequence-normalization constants removed from `config.py` |
| `src/preprocessing/clean_facial_features.py` | Depends on `FACIAL_FEATURE_SCALER_PATH` (How2Sign-fitted scaler), removed from `config.py` |
| `src/preprocessing/check_video_dataset.py` | How2Sign clip-manifest-oriented debug utility |
| `src/preprocessing/check_facial_feature_dataset.py` | Same |
| `src/preprocessing/compare_crop_detection.py` | Debug tool for the How2Sign crop-before-detect decision, superseded by WLASL's own crop-vs-no-crop test documented in the new `src/config.py` |
| `src/preprocessing/rebuild_landmark_manifest.py` | How2Sign manifest-repair utility |
| `src/preprocessing/visualize_face_crop_debug.py` | How2Sign crop debug visualization |
| `src/preprocessing/visualize_landmarks.py` | Depends on old config paths (`DATA_CLIPS_DIR` etc.) |
| `scripts/run_milestone3.py` | How2Sign Milestone 3 pipeline runner |
| `docs/facial_expression_label_definition.md` | How2Sign facial-expression taxonomy documentation |
| `docs/milestone4_feasibility_assessment.md` | How2Sign Milestone 4 feasibility assessment |
| `docs/slrt_facial_integration_assessment.md` | SLRT baseline assessment written against How2Sign's lack of gloss labels; moot now that WLASL provides gloss labels |
| `Milestone_3_Facial_Feature_Dataset_Preparation_Report.md` | How2Sign Milestone 3 report |
| `data/` (`annotations/`, `features/`, `processed/`, `metadata/`, `_archive/` - ~1.2GB) | Entire old How2Sign dataset tree; superseded by the new `dataset/` layout |
| `outputs/milestone3/` | How2Sign Milestone 3 debug plots |
| `models/preprocessing/` (`facial_feature_scaler.pkl` + params) | Scaler fitted on How2Sign facial features; meaningless for WLASL's differently-shaped features |
| `tests/test_face_landmarker.py`, `tests/test_landmark_extraction.py`, `tests/test_landmark_visualization.py` | Depend on a How2Sign sample-clip fixture (`config.DATA_CLIPS_DIR`); test logic itself is dataset-agnostic but the fixture path is gone |
| `tests/conftest.py` | Its `PROTECTED_PATHS` list (the Milestone-3 "no test writes into production manifests" guard) references `config.CLIP_MANIFEST_PATH`, `config.FACIAL_CLEAN_FEATURE_MANIFEST_PATH`, `config.FACIAL_FEATURE_QUALITY_REPORT_PATH`, `config.FACIAL_CLEANING_REPORT_PATH`/`SUMMARY_PATH` - none of which exist on the new WLASL `config.py`. Left in place it would raise `AttributeError` at collection time and break every remaining test, not just its own. **Follow-up worth doing later:** write an equivalent guard for the WLASL manifest paths - not done here, out of this migration's scope. |
| `tests/test_production_data_integrity.py` | Imports `PROTECTED_PATHS`/`_hash_existing` from `conftest.py` (archived above) and reads `config.FACIAL_CLEAN_FEATURE_MANIFEST_PATH` directly, which no longer exists |
| `tests/test_clean_facial_features.py` | Imports `src.preprocessing.clean_facial_features` (archived above) |
| `tests/test_facial_dataset_split.py` | Imports `src.preprocessing.split_facial_dataset` (archived above) |
| `tests/test_facial_dataset_validation.py` | Imports `src.preprocessing.validate_facial_dataset` (archived above) |
| `tests/test_facial_feature_dataset.py` | Imports `src.preprocessing.check_facial_feature_dataset` (archived above) |
| `tests/test_facial_label_mapping.py` | Imports `src.preprocessing.prepare_facial_labels` (archived above) |
| `tests/test_facial_preprocessing.py` | Imports `src.preprocessing.preprocess_facial_sequences` (archived above) |
| `tests/test_facial_feature_extraction.py` | Imports `_default_sample_video` from `tests.test_face_landmarker` (archived above) - only discovered by actually running `pytest`, not by static grep, since the config attributes it uses (`FACIAL_LANDMARKS_DIR`, `FACIAL_FEATURES_DIR`) do still resolve fine on the new config |

## Files left untouched (in place, not archived)

- `tests/smoke_test.py` (standalone Milestone-1 webcam/MediaPipe smoke
  script, no dataset dependency).
- `tests/test_frame_preprocessing.py` - imports functions/constants that
  still exist unchanged in the WLASL-replaced `src/frame_preprocessing.py`
  (`compute_crop_box`, `crop_and_resize`, `prepare_detection_frame`,
  `config.FACE_CROP_SIZE`, `config.FACE_CROP_ENABLED`). Ran green:
  `pytest tests/test_frame_preprocessing.py tests/smoke_test.py` → 4 passed.
- `README.md`, `PROJECTPLAN.md` - still contain How2Sign references (see
  final migration report for exact locations); narrative rewrites are
  intentionally out of scope for this mechanical migration.
- `.gitignore` - updated in place (not archived) to match the new
  `dataset/` layout; see final migration report for the diff.

## Explicit safety confirmations

- **Do NOT delete** rule honored: no WLASL-related file, MediaPipe model,
  extracted feature, label, or report was deleted - only reorganized
  (archived) or newly added.
- **Do NOT modify** rule honored: WLASL's feature engineering, landmark
  extraction logic, and feature dimensions were copied byte-for-byte, not
  edited. Verified dimensions: face `(frames, 20)`, hand `(frames, 132)`,
  pose `(frames, 32)`.

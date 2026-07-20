# Repository Cleanup Report

Date: 2026-07-21

This report documents the final repository cleanup performed ahead of
capstone submission and public release. The guiding principle throughout:
optimize for reproducibility, academic transparency, and public safety -
not for a smaller repository. Historical research evidence (the How2Sign
phase, the WLASL100 phase, the uncontrolled facial ablation) is preserved
because it documents *why* the project ended up at a hand-only Transformer,
not discarded as clutter.

## 1. Files renamed

| Old | New | Reason |
|---|---|---|
| `docs/final_capstone_report_draft.md` | `docs/final_capstone_report.md` | Report is final for submission; "_draft" removed. No other doc referenced the old filename, so no further link updates were needed. |
| `docs/facial_multimodal_slr_final_report.md` | `docs/archive/facial_multimodal_slr_final_report.md` | Superseded by `final_experiment_report.md`; archived rather than deleted because it documents the project's scientific self-correction (initial hypothesis: facial fusion helps -> controlled finding: it doesn't). References updated in `README.md`, `docs/final_experiment_report.md`, and `docs/final_capstone_report.md`. |

## 2. Files moved outside the repository

All moved to `D:\School\SLR Interpret\Extra\` (local reference archive, not part of the git repository):

| Source | Destination | Reason |
|---|---|---|
| `_archive_how2sign/data/` (1.17 GB) | `Extra/old_datasets/how2sign_data/` | Already gitignored (no git/public-release impact); large local-only How2Sign raw data/features, kept for potential future reference rather than deleted (re-acquiring would mean re-downloading How2Sign) |
| `outputs/face_crop_debug/` (17 MB, was git-tracked) | `Extra/debug_files/face_crop_debug/` | How2Sign-era debug crop images (filenames are How2Sign YouTube clip IDs); development artifact, not required for final usage or cited as report evidence |
| `outputs/landmark_visualization/` (5 MB, was git-tracked) | `Extra/debug_files/landmark_visualization/` | Same as above - How2Sign-era landmark-overlay debug images |
| `docs/repository_cleanup_plan.md` | `Extra/miscellaneous/repository_cleanup_plan_draft.md` | Superseded working draft from the audit phase of this cleanup; superseded by this report and not part of the final documentation set |
| `notebooks/01_environment_test.ipynb/` | *(deleted, not archived)* | On inspection this was an empty directory with no notebook content - nothing to preserve |

## 3. Files removed from Git tracking

| File | Action | Reason |
|---|---|---|
| `outputs/webcam_prediction_history.json` | `git rm --cached`, added to `.gitignore` | Live-run log from manual webcam-demo testing; grows with every local run, not cited as report evidence |
| `outputs/face_crop_debug/**`, `outputs/landmark_visualization/**` | `git rm --cached` (files then moved out of the repo entirely, see §2) | See §2 |

No history was rewritten; these files remain recoverable from earlier commits if ever needed.

## 4. Files retained intentionally (not removed despite being "old")

- All `outputs/models/**` checkpoints, metrics, history, and confusion matrices (11 experiment
  directories + `wlasl300_analysis/`) - this **is** the evidence base for every number in
  `docs/final_experiment_report.md` and the capstone report.
- WLASL100-era scripts (`train_baseline.py`, `train_multimodal.py`, `download_wlasl_subset.py`,
  `inspect_anomalous_videos.py`, etc.) - not duplicates of the `wlasl300_*` scripts; they are the
  documented, citable process by which the earlier reported milestone results were produced.
- `_archive_how2sign/{docs,src,scripts,tests,models/preprocessing,outputs/milestone3}` - already
  correctly archived in a prior session; kept as the record of the How2Sign -> WLASL pivot.
- `docs/wlasl300_migration_report.md`, `docs/migration_backup_audit.md`,
  `docs/wlasl_quality_policy.md`, `docs/architecture_selection.md`,
  `docs/research_existing_slr_facial_models.md` - each documents a distinct, still-relevant
  project decision; none are duplicates.

## 5. Privacy / security audit

**Searched for:** absolute personal paths, usernames, private emails, API keys, tokens,
passwords, machine-specific information (excluding `.venv/`, `dataset/` [gitignored feature
JSON], and the archived How2Sign folder's frozen historical docs).

**Findings and fixes:**

| Location | Before | After |
|---|---|---|
| `scripts/build_wlasl300_metadata.py:29` | `SOURCE_ROOT = Path(r"D:\School\Capstone\WLASL")` | `Path(os.environ.get("WLASL_SOURCE_ROOT", "../WLASL"))` |
| `scripts/build_wlasl300_quality_report.py:30` | `SOURCE_VIDEOS_DIR = Path(r"D:\School\Capstone\WLASL\dataset\videos")` | `Path(os.environ.get("WLASL_SOURCE_ROOT", "../WLASL")) / "dataset" / "videos"` |
| `scripts/copy_wlasl300_assets.py:29` | same as above | same as above |
| `scripts/prepare_demo_dataset.py:42` | `DEFAULT_SOURCE = Path(r"D:\School\Capstone\Datatset")` | `Path(os.environ.get("WLASL_DEMO_SOURCE", "../demo_dataset_source"))` |
| `outputs/logs/run_milestone6_experiments.sh:3` | `cd "d:\School\SLR Interpret\sign-language-recognition-facial"` | Line removed; script now assumes it's run from the repo root, consistent with every other documented command |
| `docs/wlasl300_migration_report.md` (3 mentions) | `D:\School\Capstone\WLASL` (prose) | `<external WLASL source repo>` |
| `docs/demo_dataset_evaluation_report.md` (1 mention) | `D:\School\Capstone\Datatset` (prose) | Generic description of the local source folder |
| `docs/migration_backup_audit.md` (2 mentions) | `D:\School\Capstone\WLASL`, `D:\School\Capstone\how2sign.zip` (prose) | Genericized |

Left untouched (frozen historical record, lower value to edit than to preserve verbatim):
`_archive_how2sign/docs/milestone4_feasibility_assessment.md`,
`_archive_how2sign/src/preprocessing/extract_and_crop_how2sign.py`,
`_archive_how2sign/src/preprocessing/extract_selected_from_zip.py`.

**Result:** No usernames, personal emails, API keys, tokens, passwords, or credentials were
found anywhere in the repository. No absolute personal paths remain in any file outside the
archived How2Sign folder's frozen historical documents.

## 6. Dataset protection checks

Confirmed via `git ls-files` and `git check-ignore -v` (see final verification below):

- No raw WLASL video files are tracked (`dataset/videos/`, `dataset/processed/`,
  `dataset/metadata/` are gitignored).
- No raw How2Sign video/feature files are tracked (`_archive_how2sign/data/` is gitignored,
  and has now been moved to local storage outside the repository entirely).
- No personal demo recordings are tracked (`data/raw/demo_dataset/**/*.mp4` is caught by the
  global `*.mp4` rule).
- Only metadata (manifests, condition-coverage CSVs, class-ID JSON, trained-model
  checkpoints/metrics) is tracked - no biometric or video content.

## 7. `.gitignore` changes

Added (nothing removed):

```gitignore
outputs/uploads/
outputs/webcam_prediction_history.json
outputs/logs/*.log
Thumbs.db
.DS_Store
.idea/
```

**Deliberately not added:** `outputs/models/`, `outputs/models/**`, or `results/` wholesale.
Blanket-ignoring these would contradict the reproducibility goal - `outputs/models/**` holds
every checkpoint and metric cited in the final report, and `results/demo_dataset_predictions.csv`
is cited in the demo evaluation report. Only genuinely ephemeral, non-reproducible subpaths
were ignored.

## 8. Final repository structure

See `docs/final_repository_structure.md` for the full annotated directory tree.

## 9. Summary of README changes

Added an "Obtaining the datasets" section explaining that `dataset/` and
`data/raw/demo_dataset/` are intentionally excluded from the repository, and how to
regenerate the WLASL300 subset from the official WLASL source using the now-portable
(`WLASL_SOURCE_ROOT`-driven) build scripts.

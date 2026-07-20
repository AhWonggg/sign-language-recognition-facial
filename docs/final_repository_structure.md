# Final Repository Structure

This document describes the repository layout after the 2026-07-21 final
cleanup pass (see `docs/repository_cleanup_report.md` for what changed and
why). It reflects the state of the repository as prepared for capstone
submission and public release.

```
sign-language-recognition-facial/
├── src/                              # Production source code
│   ├── inference.py                  #   production inference pipeline (video -> prediction)
│   ├── models/                       #   model architectures (Transformer, fusion variants)
│   ├── preprocessing/                #   landmark/feature extraction pipelines
│   ├── capture.py, config.py,        #   webcam capture, project-wide config,
│   │   dataset.py, face_features.py, #   dataset loading, feature engineering,
│   │   frame_preprocessing.py,       #   frame preprocessing,
│   │   hand_pose_features.py,        #   hand/pose feature engineering,
│   │   labels.py, train.py           #   label mapping, training loop
│
├── scripts/                          # Training / evaluation / dataset-build scripts
│                                      #   Includes both the WLASL100-era and WLASL300-era
│                                      #   scripts. They are kept side by side (not
│                                      #   duplicates): each produced a distinct, still-cited
│                                      #   experimental result, so removing either would
│                                      #   break reproducibility of an already-reported number.
│
├── models/                            # MediaPipe landmarker models (tracked despite the
│   ├── face_landmarker.task           #   general *.task/*.pth exclusion - required at
│   ├── hand_landmarker.task           #   runtime for hand/face/pose extraction)
│   └── pose_landmarker.task
│
├── templates/
│   └── index.html                    # Flask demo page
├── app.py                            # Flask web demo entry point
├── requirements.txt, requirements-lock.txt
├── README.md                         # Project overview, quick start, dataset instructions
├── PROJECTPLAN.md                    # Milestone-by-milestone project log (evolution record)
│
├── docs/
│   ├── final_capstone_report.md          # Final submission report (Ch. 3-7)
│   ├── final_experiment_report.md        # Authoritative experiment/ablation report (A-H)
│   ├── system_integration_report.md      # Deployment architecture & Milestone 7 report
│   ├── demo_dataset_evaluation_report.md # Self-recorded demo dataset evaluation
│   ├── repository_cleanup_report.md      # What this cleanup pass changed and why
│   ├── final_repository_structure.md     # This file
│   ├── architecture_selection.md         # Why Transformer + fusion architecture was chosen
│   ├── research_existing_slr_facial_models.md  # Literature review
│   ├── wlasl300_migration_report.md      # How2Sign -> WLASL dataset migration record
│   ├── wlasl_quality_policy.md           # Video quality-filtering policy
│   ├── migration_backup_audit.md         # What was archived during the WLASL migration
│   └── archive/
│       └── facial_multimodal_slr_final_report.md  # Superseded report, kept for history:
│                                          #   documents the initial (uncontrolled) finding
│                                          #   that facial fusion helped, later overturned by
│                                          #   the controlled ablation in final_experiment_report.md
│
├── data/
│   ├── raw/demo_dataset/              # Personal demo recordings - gitignored (*.mp4), never
│   │                                   #   pushed; structure only, not distributed
│   └── metadata/                      # demo_dataset_manifest.csv, demo_dataset_summary.csv
│                                       #   (word/filename/condition only - no video content)
│
├── dataset/                           # WLASL300 videos/processed/metadata - gitignored;
│                                       #   regenerate via scripts/, see README "Obtaining
│                                       #   the datasets"
│
├── outputs/
│   ├── models/                        # All 11 experiment dirs + wlasl300_analysis - tracked;
│   │                                   #   this IS the evidence base for the final report
│   ├── logs/                          # run_milestone6_experiments.sh (tracked); *.log
│   │                                   #   files gitignored
│   └── uploads/                       # gitignored - Flask upload staging, must stay empty
│
├── results/
│   └── demo_dataset_predictions.csv   # Cited in demo_dataset_evaluation_report.md
│
├── _archive_how2sign/                 # Archived How2Sign-phase code + docs (tracked) -
│   ├── docs/                          #   kept as research-evolution evidence: why the
│   ├── src/, scripts/, tests/         #   project moved from How2Sign to WLASL
│   ├── models/preprocessing/
│   └── outputs/milestone3/
│                                       #   (_archive_how2sign/data/, the 1.2GB raw How2Sign
│                                       #   dataset, was already gitignored and has been moved
│                                       #   to local storage outside the repo - see cleanup report)
│
├── tests/
│   ├── smoke_test.py
│   └── test_frame_preprocessing.py
│
└── .gitignore
```

## Folder purposes

| Folder | Purpose |
|---|---|
| `src/` | Production source: models, feature extraction, inference pipeline |
| `scripts/` | All training/evaluation/dataset-build scripts (WLASL100-era and WLASL300-era) |
| `models/` | MediaPipe `.task` landmarker models required at runtime |
| `templates/`, `app.py` | Flask web demo |
| `docs/` | All reports and research documentation; `docs/archive/` holds superseded-but-historically-relevant reports |
| `data/` | Metadata for the self-recorded demo dataset; raw recordings excluded |
| `dataset/` | WLASL300 videos/features, excluded from git, regenerated via `scripts/` |
| `outputs/` | Trained checkpoints, metrics, and analysis - the report's evidence base |
| `results/` | Final evaluation outputs (demo dataset predictions) |
| `_archive_how2sign/` | Archived pre-pivot (How2Sign) code and docs, kept for project-evolution evidence |
| `tests/` | Current, passing test suite |

## What was intentionally excluded from the repository

- Raw WLASL video files (`dataset/videos/*.mp4`) - regenerate via README instructions
- Raw How2Sign video/feature data (`_archive_how2sign/data/`, ~1.2 GB) - moved to local
  storage outside the repository (already gitignored; no git-history impact)
- Personal demo recordings (`data/raw/demo_dataset/**/*.mp4`) - gitignored, never pushed
- How2Sign-era debug/visualization images (`outputs/face_crop_debug/`,
  `outputs/landmark_visualization/`) - moved to local storage outside the repository
  (development artifacts, not required for final usage)
- A live-run webcam prediction log (`outputs/webcam_prediction_history.json`) - untracked,
  not reproducible evidence
- An empty, contentless notebook stub (`notebooks/01_environment_test.ipynb/`) - removed

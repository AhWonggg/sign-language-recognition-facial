# Repository Audit — Capstone 2

Audit date: 23 October 2026, against commit `1dcefbd` plus the fixes listed in
§6. Each status below was checked by running code or tests, not by reading
reports. "Verified" means an automated check or a recorded experiment in this
repository confirms it. The evidence is named next to each item.

## 1. Implemented and verified

| Component | Evidence |
|---|---|
| Ten-sign vocabulary, fixed class order, display names ("ok" → "Okay") | `src/vocabulary.py`; `tests/test_custom10_vocabulary.py`; label maps on disk equal the vocabulary (audit) |
| Dataset: 363 clips, 6 excluded, 357 included; split 185/46/126; signers 33/11/13, none in two splits; 0 exact duplicates | `scripts/audit_custom10_dataset.py` → `outputs/custom10/dataset_audit.md`; `tests/test_data_integrity.py` |
| Every training tensor (357): shape (134, 1598), finite, mask = first min(frames, 134) frames, padding exactly zero, label file = split table = vocabulary | `src/custom10.py::check_fused_tensors`; audit; `tests/test_data_integrity.py` (with a corruption test proving that the check can fail) |
| Train/inference consistency: the production extractor reproduces the stored training tensor (face, hand, pose; atol 1e-4) for a real test clip; end-to-end predictions agree with offline predictions on 126/126 test clips | `tests/test_data_integrity.py::test_inference_features_match_the_stored_training_tensor`; `outputs/models/custom10/hand_only_transformer/pipeline_eval_test.csv` vs `seeds/hand/seed42/test_predictions.csv` |
| Baseline reproduction: seed-42 reruns equal the original single runs exactly | `outputs/models/custom10/seeds/*/seed42/metrics.json` vs the original run folders |
| Reported metrics: all 30 multi-seed and CNN runs re-derived from saved per-clip predictions (top-1, top-5, macro P/R/F1, per-class F1); aggregate tables equal the per-run values | `tests/test_reported_metrics.py` (31 tests) |
| Paired statistics (exact McNemar, signer-cluster bootstrap, Holm, Wilcoxon with its power limit, Wilson) | `src/stats.py`; `tests/test_stats.py` |
| CNN baseline (frozen MobileNetV3-Small + same Transformer head) | `src/models/cnn_baseline.py`; `tests/test_cnn_baseline.py`; 5 seeds + sensitivity runs |
| Latency, throughput and memory per pipeline (raw video → prediction) | `scripts/benchmark_latency.py` → `outputs/custom10/latency/` |
| Flask prototype: validation, error codes (400/413/415/422/500/503), temp-dir cleanup on success and failure, serialized predictions, facial status `not_available`, WebM decoding, missing-hand warning | `tests/test_app.py` (22 tests, incl. a real clip end to end); live run (§5) |

## 2. Implemented but not sufficiently tested

| Component | Gap |
|---|---|
| Browser recording (MediaRecorder → upload) | The JavaScript has never run against a real camera. Only server-side WebM decoding is tested. No camera in the development environment. |
| Accessibility (labels, ARIA live region, keyboard, contrast) | Implemented, but not checked with a screen reader or by a user. |
| Stress test of missing hands | Random frame drops; real detector misses come in contiguous runs (e.g. a hand leaving the frame). |
| `scripts/run_webcam_demo.py`, `scripts/evaluate_custom10.py` | Not changed in this phase; still work through the same `SignPredictor` API. Not re-run after these fixes. |

## 3. Planned or not implemented

- Facial affect classifier and question-marker classifier: **not implemented by design** at the time of this audit (23 Oct). There is no compatible labelled data (`docs/facial_tasks_feasibility.md`). The API and UI return `status: not_available`, `validated: false`, `prediction: null`. *Update:* an affect classifier was later added (FER-2013 pilot, 29 Oct, `docs/fer2013_results.md`), and since 5 Nov the website pairs its label with the sign. It is still `validated: false`. The question marker is unchanged.
- Expert (ASL-fluent) confirmation of the variant mapping and of the 6 exclusions.
- Hand-cropped or fine-tuned CNN (optional; GPU not available).

## 4. Bugs and methodology risks found

| # | Finding | Severity | Resolution |
|---|---|---|---|
| R1 | Training tensors were never opened by any check; a corrupt or misaligned tensor would have gone unnoticed | Critical (validity) | Fixed: `check_fused_tensors` in the audit + tests. 0 problems found. |
| R2 | No automated guard against train/inference feature skew | Critical (validity) | Fixed: feature-parity regression test. Passes. |
| R3 | Report numbers not mechanically traceable to predictions | Important | Fixed: `tests/test_reported_metrics.py` + `experiment_summary.json`. All reproduce. |
| R4 | Robustness to the 43.8% hand coverage unknown | Important | Measured (§ robustness in the evaluation report). No code change to the models. |
| R5 | CNN seed 45 collapsed: val loss never left ≈ ln 10 within the 15-epoch patience | Important | Investigated. Post-hoc patience-30 sensitivity check reported separately; the primary result is unchanged. |
| R6 | Flask dev server is threaded; `SignPredictor` is not thread-safe | Important (reliability) | Fixed: request-level lock. The test fails without it (mutation-checked). |
| R7 | UI called softmax outputs "confidence" (reads as a calibrated probability) | Important (honesty) | Fixed: "model score", plus a note that scores are uncalibrated and that out-of-vocabulary signs still get scores. |
| R8 | MediaPipe start-up paid per request | Optional | Measured: ~20–90 ms per landmarker after the first; reusing VIDEO-mode trackers across clips would change predictions, so landmarkers are **not** reused. A startup warm-up saves 0.06–0.19 s on the first request only. |
| R9 | 21 cross-split "near-duplicate" pairs from the perceptual hash | Optional | Resolved. 19 pair different words and cannot be one recording. The 2 same-word pairs (`asl_citizen_P15_6266741051790852-OK` / `asl_citizen_P40_8444466395156511-OK`; `asl_citizen_P50_6137110171725737-NO` / `asl_citizen_P9_5328649685588343-NO`) were inspected on 2026-10-22 and show different people in different rooms. The audit now flags only same-word pairs. |
| R10 | 134-frame truncation | Optional | Measured: 18 clips exceed 134 frames (10 train, 3 val, 5 test). 3 train clips lose hand frames after frame 134; no test clip does. Left unchanged. |
| R11 | Running FaceLandmarker only to *report* face detection in the hand-only app adds ~0.55 s per clip (≈ 30%) | Optional | Documented; `SLR_REPORT_FACE=0` turns it off. Default left unchanged (product decision). |

Residual methodology risks (not fixable in code): 13 test signers (122/126
test clips are ASL Citizen); validation set of 46 clips; labels judged by a
non-signer; signer identity strongly encoded in face (79%) and pixel
features; isolated citation-form signs only.

## 5. Inconsistencies between documents and code

| Document | Statement | Reality / action |
|---|---|---|
| Project breakdown slides | "MediaPipe extracted hand and face landmarks from all 363 clips" | True at clip level (≥ 1 frame). Hands are in 43.8% of frames. Corrected in README and evaluation report. |
| Project breakdown slides | WLASL300 table (27.3% etc.) shown under "Current System" | A different 296-class task. Labelled as archived in the README. |
| `docs/system_integration_report.md`, `docs/final_capstone_report.md` (Capstone 1) | Uploads saved to `outputs/uploads/` | Superseded: uploads now go to a fresh OS temp directory. Historical reports left as written; this table records the change. |
| `docs/custom10_part1_report.md` | 29 tests | Accurate then. Now 98 (23 Oct: 98 passed, 0 failed, 0 skipped across the 8 test files in the README). |
| README Milestone 2 section | "Run all pipeline tests: `pytest tests/`" | Historical. The current test command is in the README "Commands" section. |

Live check after the fixes: `python app.py` started, `/api/health` → 200,
`/api/predict` on a real test clip → 200 with the correct label, `.txt`
upload → 415, no `slr_upload_*` directory left in the OS temp dir.

## 6. Prioritized fixes (status)

| Priority | Fix | Status |
|---|---|---|
| Critical | R1 tensor integrity checks + test | ✅ done, verified |
| Critical | R2 feature-parity test | ✅ done, verified |
| Important | R3 metric reproducibility test + machine-readable summary | ✅ done, verified |
| Important | R4 missing-data analysis | ✅ done (analysis only) |
| Important | R5 CNN sensitivity check | ✅ done (reported as post-hoc) |
| Important | R6 prediction lock, R7 score wording | ✅ done, verified |
| Important | Real-camera browser self-test (developer only) | 🟡 in progress (recorded 4 Nov) |
| Important | ASL-fluent label check | ⏳ needs an external reviewer |
| Optional | Hand-cropped CNN; contiguous-gap stress test; `SLR_REPORT_FACE` default | ⏳ not started |

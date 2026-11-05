# Progress Review — 5 November 2026

Compares the current state of the repository with **Prompt 1** (Capstone 2 meeting note, supervisor meeting 9 Oct 2026) and **Prompt 2** (two-part implementation and findings brief).

- **Repository state:** `main` at `1320568` (2 Nov), clean, in sync with `origin/main`. This file is the only new file and is not committed.
- **Tests:** full suite re-run today in `.venv`: **133 passed**, 0 failed, 0 skipped (40 s).
- **Deadline:** 14 Nov 2026 (Week 8), so 9 days remain. Today falls in Weeks 6–7 of the plan (testing and reporting).

> **Updated later on 5 Nov after your clarifications** (no participant testing; multimodal = sign + facial expression; threshold 0.55; self-recordings for website self-testing only; affect pilot in scope). **§9 is the current audit checklist, gap analysis and test plan.** Where §1–§8 differ from §9, §9 wins.

Status labels follow Prompt 2: **Tested**, **Implemented**, **Partially implemented**, **Blocked**, **Planned**. "Evidence" points to files in this repo unless it says otherwise.

---

## 1. Headline: what has changed since the meeting note

Several figures in Prompt 1 are now out of date. They should not go into the final report as written.

| Prompt 1 says | Current state | Evidence |
|---|---|---|
| "29 automated tests passed" | **133 tests pass** (re-run 5 Nov) | `tests/` |
| Gesture-only 86.51% vs hand + face 88.89% (single run) | 5 seeds each: hand **87.8% ± 1.1** vs face + hand **90.5% ± 2.4**. +2.7 points, signer-cluster 95% CI [−0.0, +5.7], Holm p = 0.18: **not significant**. Trained on GPU, face + hand scored 86.3%, below hand-only (88.1%). | `docs/capstone2_evaluation_report.md` §5, §7.3 |
| "Facial-expression classification is not implemented" | **Experimental affect classifier exists** (FER-2013, ResNet-18, test macro-F1 0.754). Off by default in the app and **not validated on signing**. The question marker is still not implemented. | `docs/fer2013_results.md` |
| CNN vs Transformer "to be compared" | **Done.** Hand Transformer 87.8% vs fine-tuned MobileNetV3-Small 40.5% vs frozen CNN 20.8%. The CNN is 5.4× faster end to end (259 ms vs 1,395 ms per clip). | report §7 |
| WLASL300 table (A–H, hand-only 27.3%) | Capstone 1 history on the old 300-sign data. The current ten-sign track supersedes it. | `docs/final_experiment_report.md` |
| "Production pipeline drops face and pose extraction" | The app still runs face detection, for **reporting** the face detection rate. That costs time: 2.11 s per clip as configured vs 1.40 s hand-only. | report §8 |
| No self-recorded data | Still none used for training. **New:** a 150-attempt self-test was run on 4 Nov (§5 below). | `D:\School\Capstone\SelfRecord-Test\Claude outputs\` (outside the repo) |

---

## 2. Prompt 1: research questions and objectives

| Item | Status | What exists | What is missing |
|---|---|---|---|
| **RQ1** (does face/pose help over hand-only?) | **Tested** | 5 modalities × 5 seeds on a fixed signer-independent split (126 test clips, 13 unseen signers). Paired stats: signer-cluster bootstrap, Holm correction, McNemar per seed, Wilcoxon. Per-class F1, confusion matrices, missing-hand stress test. Face + hand degrades more gracefully when hands are missing (83.2% vs 56.7% at 75% hand frames dropped). | No capacity-matched hand model and no shuffled-face control (both planned in the Part 2 roadmap §7, not run). Without them, "face helps" cannot be separated from "bigger model helps". |
| **RQ2** (pretrained CNN vs landmark Transformer) | **Tested** | Frozen and fully fine-tuned MobileNetV3-Small with the same tuning grid, seeds and stopping rule. Accuracy, size, training time, latency, throughput and memory, on CPU and GPU. | Hand-cropped CNN not done (protocol §10). Patience 15 may stop the CNN early (100-epoch diagnostic: validation loss still falling at epoch 93). |
| **RQ3** (prototype fast and safe enough?) | **Partially implemented** | Record-then-predict Flask app: 1.40 s mean / 2.43 s p95 (hand-only model). Error handling, temp-file privacy, concurrency lock and security headers are covered by automated tests. Rejection threshold now 0.55 (5 Nov, uncommitted). | Real-camera self-test not finished; no screen-reader check. Multimodal output (sign + facial expression) only partly built (§9.4). |
| **RO1** (build hand-only, face-inclusive and CNN models) | **Tested** | hand, hand + pose, face, face + hand, face + hand + pose Transformers; frozen and fine-tuned CNN | — |
| **RO2** (top-1/top-5, macro P/R/F1, confusion, paired tests, complexity, compute) | **Tested** | All listed metrics are in report §5 and §7 | Top-5 is saturated (≥ 98%) for every working model, so it doesn't discriminate between them. The report says so. |
| **RO3** (evaluate prototype against predefined criteria) | **Partially implemented** | Criteria table in report §8; latency, robustness, privacy and concurrency are measured or tested | Usability, accessibility and the 126-clip app-route parity check (P-02) are not done |

### 2.1 Prompt 1 "Remaining Work" list

| Item | Status | Notes |
|---|---|---|
| Repeat training with multiple seeds | **Tested** | 5 seeds (42–46) for every modality, both CNNs, and CPU vs GPU replicates |
| Investigate face-only failure | **Tested** | It underfits (train acc ≤ 16%), and face features identify the *signer* at 79% (report §6) |
| Separate classifiers for affect and question marking | **Partially implemented** | Affect: FER-2013 pilot. Question marker: **Blocked** (no labelled question-marker data). |
| Identify labelled datasets; ethics before recording | **Partially implemented** | Candidates reviewed in `docs/facial_tasks_feasibility.md`. Ethics question to the supervisor is still open. |
| Multimodal fusion adds measurable value? | **Tested**, answer is no | Not significant, and smaller than the training-device effect |
| Prototype shows sign, affect and question marker as separate outputs | **Partially implemented** | Separate facial panel exists. Affect is shown only with `SLR_FACIAL_AFFECT=1`, marked experimental. The question marker is shown as "not available". |
| Latency, more signers, video privacy | **Partially implemented** | Latency measured; privacy tested. "Additional signers" means only the 13 unseen test signers plus one self-tester. |

### 2.2 Supervisor decisions and actions (9 Oct)

| Action | Status | Notes |
|---|---|---|
| Ask Dr. Anwar about free GPU access | **Done (source unconfirmed)** | GPU portal in use (NVIDIA L4, RM2,000 allocation). The repo doesn't record whether this access came through Dr. Anwar. |
| Reconsider the facial-expression component; confirm scope | **Partially done** | 22 Oct: feasibility only. 29 Oct: reversed to an affect pilot. The final scope has **not yet been confirmed with the supervisor** in writing. |
| Finish by Week 8 / 14 Nov | **On track for experiments**; testing and write-up remain | See §7 |
| Open-source data only | **Done** for all training and model evaluation | The 4 Nov self-test uses self-recorded clips **as a test only**. Confirm this is acceptable (§6). |
| Test with a friend; document failures honestly | **Dropped** (5 Nov: your supervisor does not want participant testing in the report) | Replaced by your own website self-test. Documenting failures honestly still applies. |
| Compare hand / pose / face and feasible combinations | **Tested** | 5 combinations |
| Document latency and performance; CNN vs Transformer | **Tested** | Report §7.4, `outputs/custom10/latency/` |

### 2.3 Prompt 1 supervisor questions: where each now stands

| Question | What the work now does | Still needs the supervisor? |
|---|---|---|
| Q1 Scope: ten signs; recognition vs facial outputs | Ten signs kept; the intended prototype is multimodal (sign + facial expression) | **Answered (5 Nov):** affect pilot is in scope |
| Q2 Models: baselines, seeds, significance; CNN vs Transformer | 5 seeds, paired tests, frozen and fine-tuned CNN, latency comparison | Probably answered; confirm it's enough |
| Q3 Evaluation: is gesture vs gesture + face enough? | Paired, signer-clustered comparison with a negative result, honestly reported | Confirm a non-significant result is acceptable as the RQ1 answer |
| Q4 Dataset: own data? | Open-source only for training and evaluation; self-recordings used only to self-test the website | **Answered (5 Nov):** self-test only, not a dataset |
| Q5 Prototype: real-time vs accuracy | Record-then-predict; continuous real-time interpretation not implemented, by design | Answered by the 9 Oct notes ("if fail, justify") |

### 2.4 Prompt 1 evaluation plan and safeguards

| Planned experiment | Status |
|---|---|
| Gesture-only baseline (accuracy, macro-F1, confusion) | **Tested** |
| Hand + face (same metrics, paired comparison) | **Tested** |
| Facial affect classifier (macro-F1, per-class recall) | **Tested on FER-2013 only.** Not tested on signing faces, because no labelled signer faces exist. |
| Question-marker classifier | **Blocked** (no data) |
| Final prototype (latency, detection coverage) | **Tested** offline; live testing in progress (§5) |

| Safeguard | Status |
|---|---|
| Same signer-independent splits for all comparisons | **Done** |
| ≥ 5 seeds | **Done** |
| Paired tests | **Done** |
| No signer or duplicate leakage across splits | **Done**: 0 signer overlap; 21 hash near-duplicates checked, all false positives |
| Validate the facial model separately first | **Done** for FER-2013. The pilot also showed that on sign clips the affect label tracks the *signer* (79% agreement with each signer's majority label), not the expression. |

---

## 3. Prompt 2, Part 1: implementation checklist

Part 1 was delivered on 10 Oct as `docs/custom10_part1_report.md`.

| Prompt 2 check | Status | Evidence / caveat |
|---|---|---|
| WLASL and "ASL-Lex" integrated | **Tested** | "ASL-Lex" here means **ASL Citizen** clips with ASL-LEX glosses. ASL-LEX itself is a lexical database with no video. 363 clips: 47 WLASL + 316 ASL Citizen. |
| Vocabulary is exactly the ten signs | **Tested** | `src/vocabulary.py`; label-map check at model load (`src/inference.py`) |
| Consistent label mapping through preprocessing and inference | **Tested** | Feature-parity and label-map tests |
| MediaPipe hand landmarks | **Tested** | Hand found in at least one frame of all 363 clips, but in only **44.0% of frames** overall. Only 117 clips (32.2%) have hands in ≥ 50% of frames. |
| MediaPipe face landmarks | **Tested** | 363/363 clips; 99.9% of frames |
| Combined hand + face features | **Tested** | 363/363 clips have both; 43.9% of frames have both together |
| Missing modalities handled explicitly | **Tested** | Zero-fill + mask; warning below 20% detection; no-hand video returns a warning, not a crash |
| No dependency on self-recorded data | **Tested** | `config.SELF_RECORDED_ENABLED = False` |
| Runs in the project environment | **Tested** | `.venv`, CPU-only |
| Tests executed | **Tested** | 133 passed (5 Nov) |

**Open Part 1 caveats:**
- 6 WLASL clips were excluded as sign-variant mismatches (WHAT, FINE). The mapping was judged by a non-signer and **has not been confirmed by someone fluent in ASL**.
- The test set is almost all ASL Citizen (122 of 126 clips), so the results say little about WLASL-style studio video.

---

## 4. Prompt 2, Part 2: deliverables

Part 2 was delivered on 10 Oct as `docs/custom10_part2_findings_and_roadmap.md`. **It predates all Capstone 2 results and is now stale.**

| Part 2 deliverable | Exists? | Current? |
|---|---|---|
| 1. Current-system table | Yes (§2) | **Stale.** Lists facial-expression recognition as "Planned" with no affect pilot, and no CNN. |
| 2. Findings report | Yes (§3) | **Stale.** Single-seed 86.51% / 88.89%. The 5-seed, paired-test results are only in `capstone2_evaluation_report.md`. |
| 3. Current-system flowchart (Mermaid) | Yes (§4) | **Stale.** Has no rejection threshold, no optional affect stage, no browser recording / JSON API, no CNN path. |
| 4. Future-system flowchart | Yes (§5) | Partly overtaken: Phase 3 "affect head" now exists as an experimental, frame-based FER model, separate from sign recognition. |
| 5. Development roadmap (6 phases) | Yes (§6) | Still valid as a plan; needs status marks |
| 6. Comparison framework | Yes (§7) | Arms A–C done (now with 5 seeds). Arms D (early fusion, engineered face features), E (late fusion), F (capacity control) and G (shuffled face) are **not run**. |
| 7. Presentation-ready summary | Yes (§1) | **Stale** |

**Recommendation:** don't rewrite the Part 2 file. Treat `capstone2_evaluation_report.md` as the authoritative findings, and either add a dated "superseded figures" note to the top of the Part 2 file or point to it only as Capstone 1 history.

### 4.1 Six facial categories (Prompt 2 Part 2 §4) vs what was built

| Brief category | Type | Current state |
|---|---|---|
| Happy | Emotion | In the FER-2013 pilot |
| Sad | Emotion | In the pilot |
| Angry | Emotion | In the pilot |
| Disgust | Emotion | **Excluded** (29 Oct: too few FER-2013 images, 436 train / 55 test) |
| Scared (fear) | Emotion | **Excluded** (29 Oct: judged less relevant to signing, not too hard to learn) |
| Question | Linguistic marker | **Blocked**: no labelled question-marker data. Kept separate from emotion, as the brief requires. |
| *(not in brief)* Surprise, Neutral | Emotion | **Added** in the pilot |

So the pilot's label set (happy, angry, sad, surprise, neutral) **differs from both briefs**. Prompt 1's expectation table also uses Fear, Disgust and Question. `docs/fer2013_results.md` §2 records the justification. The final report and slides must state this deviation plainly.

Prompt 1's "Expectation of Facial Expression" table (sign × emotion → meaning) is **not implemented or evaluated anywhere**. It needs data with both sign and expression labels, which doesn't exist here. Present it as motivation or future work only.

---

## 5. New since the reports: self-recorded live test (4 Nov)

This is not yet in any repo document.

- **What:** 150 attempt clips, single non-fluent signer (self-test). Conditions: normal (N, 50), side angle (SA, 30), dim light (DL, 30), busy background (BB, 30), re-check (R, 10). Run offline through `SignPredictor.predict_video` with the face + hand sign model and the gesture-only baseline. Rescored at the 0.55 threshold on 5 Nov; the affect stage was not run.
- **Output:** `D:\School\Capstone\SelfRecord-Test\Claude outputs\capstone_recording_evaluation_filled.xlsx`. The workbook was rebuilt from the converted `.md`, because the original `.xlsx` was not found.

| Condition | n | Multimodal raw top-1 (Wilson 95%) | Gesture-only raw top-1 (Wilson 95%) |
|---|---|---|---|
| N | 50 | 78.0% (64.8–87.2) | 78.0% (64.8–87.2) |
| SA | 30 | 53.3% (36.1–69.8) | 53.3% (36.1–69.8) |
| DL | 30 | 80.0% (62.7–90.5) | 63.3% (45.5–78.1) |
| BB | 30 | 73.3% (55.6–85.8) | 66.7% (48.8–80.8) |
| R | 10 | 60.0% (31.3–83.2) | 60.0% (31.3–83.2) |

**Reading it:**
- Side angle is the clearest weakness: 53% vs 78% front view. This fits the viewpoint gap found in the July demo-dataset evaluation.
- Live front-view accuracy (78%) is below the offline 86.5% / 88.9%, though the confidence intervals overlap.
- The DL/BB differences between the two models are within overlapping intervals, from one signer. They are not evidence that face input helps.

**Caveats to carry into the report:**
1. All attempts are marked Valid = Y. The clips were **not reviewed** for wrong signs (N1) or prompt deviations (N3); that is your job.
2. The clips are variable frame rate. DL clips average about 17 fps vs about 24 fps in the other conditions, so dim light also cuts the frame count by about 30%. Lighting is **not the only factor that changed**.
3. Runs were offline from saved files, not through the browser, so the Pipeline s figures exclude upload and recording time.
4. Neither sheet tests the intended multimodal output, because the facial-affect stage was not run (§9.4).

**Still empty in that workbook:** Functional tests sheet (F-01…F-06, E-01…E-09, P-01, P-02), and the header fields Tester, Session date/time and P-01 time limit.

---

## 6. Gaps and inconsistencies found during this review (original list; current status in §9.2)

| # | Issue | Why it matters | Suggested action |
|---|---|---|---|
| G1 | `docs/participant_test_checklist.md` is cited by `README.md`, `capstone2_evaluation_report.md` §8 and `repository_audit.md`, but **does not exist** (not on disk, not in git) | Broken evidence link in a submitted report | Recreate it (the recording workbook's Functional tests sheet could serve), or change the references |
| G2 | Part 2 roadmap doc is stale (§4) | Readers may quote single-seed figures | Add a "superseded" note at its top |
| G3 | 126-clip app-route parity check (P-02) never run | RQ3 / RO3 criterion with no evidence; only 2 clips spot-checked on 28 Oct | Run it: one scripted pass through `/api/predict` |
| G4 | Which model is "the prototype"? App = hand-only; recording workbook = "Multimodal (primary)" | The report could contradict itself | Pick one and state it in report §8 and the workbook header |
| G5 | Raising the threshold from 0.5 to 0.6 is still undecided (4 test clips scored 50–60%, all wrong) | Changing it after the live test invalidates the 4 Nov REJ counts | Decide now; if it changes, re-score the 150 attempts from the saved JSON (no re-run needed) |
| G6 | Self-recorded test clips vs the "no own dataset" instruction | Supervisor limit | Confirm by email that a single-signer *self-test* (no training use) is acceptable |
| G7 | Capacity-matched and shuffled-face controls not run | RQ1 can't rule out a model-size effect | Either run them (CPU: a hand-only run trains in about 1.5 min, face + hand in about 5 min; 5 seeds each) or list them as a limitation |
| G8 | FER-2013 download source and date not recorded; GPU-host data deletion not confirmed | Data provenance and licence hygiene | Record both in `docs/fer2013_results.md` |
| G9 | ASL-fluent check of the WHAT/FINE variant exclusions | Labelling validity | Ask a fluent signer, or keep it as a stated limitation |
| G10 | 4 Nov self-test results live only outside the repo | Not reproducible from the repo | Copy summary numbers (no clips, no faces) into report §8 |

---

## 7. Suggested order for the remaining 9 days

Superseded by the step order in §9.6.

---

## 8. One-paragraph status for the supervisor

> The ten-sign pipeline (WLASL + ASL Citizen, 363 clips) is complete and tested (133 automated tests). Across 5 seeds on 13 unseen signers, hand-only reaches 87.8% and face + hand 90.5%. The gain is not statistically significant and is smaller than the effect of switching the training device, so facial landmarks do not reliably help sign classification here. However, they make the model more robust when hands are missing. A fine-tuned ImageNet CNN is 5.4× faster but far less accurate (40.5%). The record-then-predict prototype returns a result in about 1.4 s. The intended prototype is multimodal: it reports the recognised sign together with the facial expression, so that emotional meaning is kept. A FER-2013 facial-affect classifier (macro-F1 0.75 on FER-2013) is integrated behind a flag and shown separately; combining it with the sign, and checking it on signing faces, is the remaining implementation work. Question-marker recognition is blocked by lack of labelled data. In the developer's own website self-test (single signer, exploratory), sign recognition reached 78% front-view accuracy, dropping to 53% at a 45° angle. Remaining work: the combined multimodal output, a website-vs-offline consistency check, the functional self-test, and the final write-up.

---

## 9. Follow-up after your clarifications (5 Nov)

### 9.1 Confirmed decisions (from you, 5 Nov)

1. Participant testing is not part of the report. No replacement checklist.
2. The intended prototype is **multimodal**: the sign recognised from hand gestures **plus** the facial expression, so that emotional meaning is kept (Surprise + REALLY is not the same as Sad + REALLY). The hand-only sign model is the **baseline**.
3. Rejection threshold = **0.55**.
4. Your own recordings are for **self-testing the website** only. They are not a dataset, are not used for training, and do not replace WLASL / ASL Citizen.
5. The facial-affect pilot is **in scope**.

**One terminology point:** the report uses two different "face" ideas. They are now kept apart (report §8.0):
- **Face + hand sign models** (RQ1, e.g. `face_hand_joint_transformer`) put face *landmarks* into the *sign* classifier. They output a sign, never an emotion.
- **Multimodal interpretation** (your clarification) = a sign model + the separate **facial-affect model**, which outputs happy / angry / sad / surprise / neutral.

The 4 Nov workbook's "Multimodal (primary)" sheet used the first kind. It therefore did **not** test the intended multimodal output; the header now says so.

### 9.2 Updated audit checklist

| # | Issue | Status | What was done / what remains |
|---|---|---|---|
| G1 | Missing `participant_test_checklist.md` and participant-testing references | **Resolved** | Removed from `README.md` (status table, docs list), report §8 table, §9, §10 and `repository_audit.md` (two places), each replaced by "website self-test (developer only)". No checklist created. Remaining uses of "participants" in the docs mean ASL Citizen's signers (dataset terminology, correct as is). `PROJECTPLAN.md`'s "live human tester" is Capstone 1 milestone history and means you; left unchanged. The friend-walkthrough line was dropped from the rebuilt workbook. |
| G2 | Part 2 roadmap stale | **Resolved** | Dated "superseded in part" note at the top of `docs/custom10_part2_findings_and_roadmap.md`. It points to the Capstone 2 report and withdraws the self-recorded-dataset and multi-signer live-test plans. Body unchanged (historical record). |
| G3 | Website-vs-offline consistency check not done | **Requires further work** | Plan in §9.5; awaiting approval |
| G4 | Which model is the prototype | **Partially resolved** | Docs now separate baseline, face + hand sign models and multimodal interpretation (report §8.0, §1 RQ3 row, §10; README limitations). Implementation still missing (§9.4); the sign component of the multimodal system needs your decision (§9.7 Q1). |
| G5 | Threshold | **Resolved** | `app.py` `MIN_CONFIDENCE = 0.55` with rescored comment; template and JSON read the constant. Test fixture now uses the constant instead of a copied 0.5. Full suite **133 passed**. Report §8 gained a threshold row with rescored numbers. Workbook rebuilt at 0.55 from saved predictions (no re-run). Commit message `36c99f5` still says 0.5; that is git history and was not rewritten. |
| G6 | Self-recorded clips vs "no own dataset" | **Resolved (docs)** | README data section, report §8.0, §9 and §10 now say: open datasets for training and evaluation; own recordings only for website self-testing |
| G7 | Capacity-matched / shuffled-face controls | **Unchanged** (optional) | List as a limitation if not run |
| G8 | FER-2013 source/date; GPU-host deletion | **Unchanged** | Needs your record of where and when you downloaded it |
| G9 | ASL-fluent check of variant exclusions | **Unchanged** | Stays a stated limitation |
| G10 | Self-test results not in the repo | **Requires further work** | Wait until the affect stage has been run on the clips (§9.4 gap 4), then add one summary table to report §8 |
| G11 | *New:* 4 Nov self-test did not run the affect stage | **Requires further work** | 43 of the 50 normal-condition attempts have an intended expression in Notes (neutral 11, happy 10, angry 9, surprise 7, sad 6), which matches the affect model's 5 labels. Running the affect stage on them gives the only expression-labelled evidence on a signing face (single signer, posed, exploratory). No retraining needed. |
| G12 | *New:* spelling in workbook Notes | **Minor** | "Surpise" in A-028 and A-045 (your template). Treated as Surprise when counting. |

### 9.3 Documentation and code corrections made (uncommitted)

| File | Change |
|---|---|
| `app.py` | `MIN_CONFIDENCE` 0.5 → **0.55**; comment updated: hand-only rejects 10 of 126 (8 wrong, 2 correct), accepted accuracy 86.5% → 92.2% |
| `tests/test_app.py` | Fake predictor's default top-1 score = `app_module.MIN_CONFIDENCE` (was a hard-coded 0.5, which became "rejected" at 0.55) |
| `README.md` | Prototype row mentions the 0.55 rejection; participant row → self-test row; hand-only labelled "baseline"; checklist removed from docs list; data section and limitations distinguish datasets from self-testing; new limitation line on multimodal status |
| `docs/capstone2_evaluation_report.md` | New §8.0 "Model roles and data used" (old §8 body is now §8.1); threshold row with rescored numbers; participant rows in §8, §9, §10 replaced; RQ3 summary row and §10 note that the multimodal output is partially implemented |
| `docs/repository_audit.md` | Participant bullet removed; open-items row → self-test |
| `docs/custom10_part2_findings_and_roadmap.md` | "Superseded in part" note at the top |
| `D:\School\Capstone\SelfRecord-Test\Claude outputs\capstone_recording_evaluation_filled.xlsx` (outside the repo) | Rebuilt at 0.55; header describes the two sign models precisely and says the affect stage was not run; friend line removed |

Self-test at 0.55. Raw top-1 accuracy is unchanged; only ACC/WRG move to REJ.

| Condition | Face + hand sign model: ACC / WRG / REJ | Gesture-only baseline: ACC / WRG / REJ |
|---|---|---|
| N (50) | 37 / 7 / 6 | 34 / 8 / 8 |
| SA (30) | 15 / 10 / 5 | 16 / 9 / 5 |
| DL (30) | 21 / 4 / 5 | 19 / 9 / 2 |
| BB (30) | 21 / 5 / 4 | 18 / 8 / 4 |
| R (10) | 6 / 3 / 1 | 6 / 3 / 1 |
| Total REJ | 21 (was 16 at 0.5) | 20 (was 16) |

### 9.4 Implementation gap analysis: making the website multimodal

**Already in place (tested):**
- Sign recognition: hand-only Transformer, top-5, 0.55 rejection; recorder and upload both go through the same `/predict` route.
- Facial affect: `src/facial_affect.py`, the FER-2013 ResNet-18. It has its own FaceLandmarker, samples frames, crops the face to 48×48 greyscale and averages scores. Labels: happy, angry, sad, surprise, neutral, which covers your examples (Surprise + REALLY, Sad + REALLY).
- With affect on, the sign output is byte-identical on 126/126 test clips (`outputs/fer2013/affect_isolation_check.json`), at a cost of +0.24 s per clip. The page shows affect in a separate "experimental" panel, with "no face found" handled.

**Missing, in dependency order:**

| # | Gap | Size | Notes |
|---|---|---|---|
| 1 | Affect is **off by default** (`SLR_FACIAL_AFFECT=1` needed) | Small | Make it the prototype's default, or document the launch setting. Keep the flag so the baseline can still run alone. |
| 2 | **No combined interpretation.** The page shows the sign and the expression in two separate cards, and nothing reads "REALLY + surprised" | Small–medium | A new result line or card in `templates/index.html`, plus a `combined` field in the JSON. The form of the output is your decision (§9.7 Q2). |
| 3 | **Rejection interplay** is undefined | Small | Recommended: sign below 0.55 → "no sign result" and no combined line (expression still shown in the detail panel); no face → sign only, "expression unavailable". No separate affect threshold for now; show its score. |
| 4 | **Affect not checked on signing faces** (on ASL Citizen clips the label tracks the signer, 79%) | Small run | Run the affect stage on the 150 self-test clips and compare with the intended expressions in Notes (G11). Report as exploratory, single signer. |
| 5 | UI wording says affect is "never used… treat it as a demonstration" | Small | Reword to "part of the interpretation, not validated on signing", keeping the honesty |
| 6 | Tests | Small | Combined output, rejection interplay, flag default, "no face" case |
| 7 | Latency with affect on | Small run | Expect about 2.1 s + 0.24 s per clip; re-run `scripts/benchmark_latency.py` for the final configuration |
| 8 | Report §8 and workbook | Docs | Add affect columns to the self-test log (predicted expression, score, intended expression, match). F-02 "face features used" becomes "facial expression shown". |

**Not needed:** no new architecture, no retraining, no new framework. The website stays a Flask page with the same single prediction route. Question-marker recognition stays "not available" (no labelled data).

**The choice behind Q1:** the sign component of the multimodal system can be either model.

| | Hand-only sign model + affect (**recommended**) | Face + hand sign model + affect |
|---|---|---|
| Offline accuracy (5 seeds) | 87.8% | 90.5% (gain not significant; 86.3% when trained on GPU) |
| Latency as the website runs it | 2.11 s (face detection already runs for reporting) | 2.08 s, about the same |
| Robustness (75% hand frames dropped) | 56.7% | 83.2% |
| Self-test raw top-1, N / SA / DL / BB | 78 / 53 / 63 / 67% | 78 / 53 / 80 / 73% |
| Story for the report | Clean split: hands → sign, face → expression. Matches your definition and RQ1's negative result. | The face is used twice, for the sign and for the expression. Harder to explain, and the RQ1 gain is not significant. |

### 9.5 Website consistency testing plan (recommended; not yet implemented)

**Principle:** the offline pipeline and the website share the same code (`SignPredictor`, `FacialAffectPredictor`). The check proves that the **web route** (upload saving, temp dir, validation, configuration, threshold, rendering) adds or changes nothing. No separate offline application is involved or created.

**Q1. What to compare.** For each clip:
- top-1 sign;
- the full ranked list with scores (tolerance ≤ 1×10⁻⁶; identical expected on the same machine);
- frames decoded and hand/face detection rates;
- the accepted flag at 0.55;
- the affect label and its 5 scores;
- for the final version, the combined output.

Plus **configuration identity**: sign checkpoint SHA-256, mode, label order, sequence length, `MIN_CONFIDENCE`, affect checkpoint hash and git commit.

**Q2. All 126 clips through the website?** Yes, but **scripted, not by hand**. A small script POSTs each of the 126 test clips to the locally running website's `/api/predict`, which uses the same `_run_prediction` as the page's `/predict`. It then compares the response with an offline reference computed in the same session, and with the saved files (`pipeline_eval_test.csv`; `affect_on_signer_test_clips.csv` for affect). About 126 × 2.4 s ≈ 5–6 minutes.

A sample would be weaker for no real saving. Clip-specific problems (25 fps WLASL clips, long clips, odd codecs) only show up when every clip runs. The saved CSV keeps only top-3 and the top-1 score, so the script also recomputes the full offline score list for an exact comparison.

What a script cannot reach is checked by hand in your functional tests: browser recording (MediaRecorder WebM, whose decoding is already covered by `test_webm_recordings_can_be_decoded`), page rendering, the "no sign result" message, and error messages.

**Q3. Same preprocessing, weights, labels and threshold.**
- *By construction:* `app.py` imports the same predictor classes; there is no second copy of the preprocessing.
- *By evidence:*
  - Extend `/api/health` to report checkpoint path + SHA-256, mode, label order, `target_length`, `MIN_CONFIDENCE`, affect model hash and commit. The parity script checks these against the files on disk.
  - Existing tests already guard train/inference feature parity and the label map at load time.
  - Add one test that `/api/health` reports 0.55.

**Q4. Sign and facial-expression outputs.** Keep **consistency** separate from **correctness**:
- Consistency: identical outputs, website vs offline, for sign *and* affect (above). Include a repeat-run check (5 clips twice), because landmarkers are created fresh per clip and results should be deterministic.
- Correctness, sign: already measured offline on 126 clips; website parity carries it over.
- Correctness, expression: no signing dataset has expression labels. The only evidence is your 43 expression-labelled self-test attempts. Report it as single-signer, posed and exploratory, with a Wilson interval, and never as validation.

**Q5. Evidence to keep.**
- `outputs/custom10/web_parity/parity.csv`: 126 rows, offline vs website for every compared field.
- `summary.json`: counts of exact matches, maximum score difference, all hashes, threshold, commit, CPU and date.
- The `/api/health` snapshot and the pytest log.
- Screenshots of the **result cards only**. Crop out the webcam preview (`<video id="preview">` shows your face), and don't show ASL Citizen video frames (licence: no substantial portions in publications).
- Evidence that no upload is kept after prediction (E-09: temp-dir listing before and after).

**Acceptance:** 126/126 identical top-1, accepted flag and affect label; score difference ≤ 1×10⁻⁶; hashes match.

### 9.6 Proposed steps (awaiting your approval)

| Step | What | Depends on | Size |
|---|---|---|---|
| A | `/api/health` configuration fields + test; parity script `scripts/check_web_parity.py` | — | Small |
| B | Multimodal output: affect on in the prototype configuration, combined result line, rejection / no-face rules, UI wording, tests | Q1, Q2 | Medium |
| C | Run parity (126 clips) on the final configuration; run the affect stage on the 150 self-test clips and add expression columns to the workbook; re-measure latency | A, B | ~15 min of runs |
| D | Report §8 results (parity, self-test sign + expression, latency); fill G10 | C | Docs |
| You | Review the 150 clips for N1/N3; run the F-/E- functional tests on the final website; take face-free screenshots | B | 1–2 h |

### 9.7 Remaining questions (only those needing your input)

1. **Sign component of the multimodal prototype:** hand-only sign model + affect (recommended, §9.4 table), or face + hand sign model + affect?
2. **Form of the combined output:** a plain pairing, e.g. "REALLY · facial expression: surprise (experimental)" (recommended), or also the sign × emotion "nuance" words from Prompt 1's expectation table (e.g. REALLY + sad → "doubtful")? That table has never been validated, so if used it must be labelled illustrative.
3. **Approve steps A–D** (or a subset) before I change the website.

**Answered 5 Nov:** (1) hand-only sign model + separate facial-expression model; face + hand stays an experimental comparison. (2) Plain pairing; contextual words only as illustrative examples / future work. (3) "Please proceed" was taken as approval of A–D.

### 9.8 Done after approval (5 Nov, uncommitted)

**Website (steps A, B)**
- `src/interpretation.py` (new): plain pairing, e.g. "REALLY · Facial expression: Surprise".
  - Sign below 0.55 → no interpretation ("no sign result"); the expression is still listed in the facial panel.
  - No face → "Facial expression: no face detected". Expression model off → "not available".
- `src/config.py`: `WEBSITE_FACIAL_AFFECT_ENABLED`, on unless `SLR_FACIAL_AFFECT=0`. The library default `FACIAL_AFFECT_ENABLED` stays off, so offline scripts and their saved results are unchanged.
- `app.py`:
  - the website loads the expression model by default;
  - `/api/predict` adds an `interpretation` object;
  - `/api/health` adds a `configuration` block: sign and expression checkpoint SHA-256s, mode, label order, sequence length, threshold, top-k, max frames, git commit and "uncommitted changes".
- `src/inference.py`, `src/facial_affect.py`: store the checkpoint path and hash (no behaviour change).
- `templates/index.html`:
  - new "2. Interpretation" card above the ranked signs;
  - title "ASL Sign and Facial Expression Interpretation";
  - subtitle names both models (expression model "not validated on signing");
  - facial panel reworded ("identified independently… paired with the sign"), keeping the not-validated warning;
  - history shows the interpretation.
- `tests/test_app.py`: 6 new tests covering pairing, sign-only cases, rejection, the health configuration and the website default. **Full suite: 139 passed.**

**Runs (step C)**
- `scripts/check_web_parity.py` (new). Full run on the 126 test clips: **passed**.
  - Configuration: 8/8 checks match.
  - Every compared field: 126/126 identical; score differences 0.0.
  - Saved offline files: 126/126 match.
  - Repeat requests: 5/5 identical.
  - Website timing: 2.57 s mean request (0.27 s expression).
  - Evidence: `outputs/custom10/web_parity/`.
- **Self-test through the website:** all 150 clips uploaded to `/api/predict`. The website's top 5 equal the offline top 5 on 150/150. The workbook is rebuilt:
  - "Attempt log" = multimodal prototype, with new columns for website expression, expression score, intended expression, match and interpretation shown;
  - "Attempt log (face+hand exp.)" = experimental comparison;
  - Summary adds an expression-agreement table and an N-condition confusion table.
  - All Summary formulas evaluate without errors and match a separate Python calculation.
- **Expression result (N, 43 attempts with an intended expression):** 22/43 = 51.2% (Wilson 36.8–65.4%).
  - Happy 8/10, neutral 10/11, angry 4/9, sad 0/6, surprise 0/7.
  - Dim light → "sad" on 29/30 clips; busy background → "sad" 17/30; normal light → "sad" 0/50.

**Documentation (step D)**
- Report:
  - §1 summary rows (RQ3, facial);
  - §8.0 rewritten for the decided roles;
  - §8.1 workflow;
  - §8 table: latency of the multimodal website, consistency row, multimodal-output row, privacy row qualified;
  - new §8.2 (consistency check) and §8.3 (self-test, sign and expression results);
  - §10 rows.
- README: status rows, results table labels, flowchart (expression stage + pairing), structure table, run commands, limitations.
- `docs/fer2013_results.md`: D7 change note, integration text, run command.
- `docs/repository_audit.md`: dated update note on the affect classifier.

**Updated checklist status:**
- G3 → **Resolved** (§8.2).
- G4 → **Resolved** (decided and implemented).
- G10 → **Resolved** (report §8.3).
- G11 → **Resolved** (expression run on the self-test).

**New items found**

| # | Item | Status |
|---|---|---|
| G13 | MediaPipe logged failed attempts to send its own usage telemetry ("clearcut uploader") during the runs. The app itself sends nothing, but the report's privacy claim is now qualified. | **Requires further work:** find out what MediaPipe's telemetry contains and whether it can be switched off; until then keep the qualified wording |
| G14 | Expression output appears biased by lighting (dim light → "sad") | Stated in report §8.3 as a limitation; no fix planned before the deadline |
| G15 | All 150 attempts still counted Valid = Y | You: review clips for N1/N3; Summary formulas update automatically |

**Still for you:**
- the F-/E- functional tests with the browser camera on the final website;
- face-free screenshots of the result cards;
- G8 (FER-2013 source/date);
- committing when you're satisfied.

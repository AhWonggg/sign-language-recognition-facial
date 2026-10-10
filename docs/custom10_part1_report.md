# Part 1 Report — Ten-Sign System: Code Implementation and Dataset Integration

Date: 2026-10-10 · Environment: Windows 11, Python 3.11.9, CPU only (no GPU), MediaPipe 0.10.35, PyTorch 2.13.0+cpu, OpenCV 5.0.0

Status labels used throughout: **Tested** (implemented and exercised by a run or test in this session), **Implemented** (code exists, not exercised end to end), **Partially implemented**, **Blocked**, **Planned**.

Every number in this report comes from a file produced by a run in this session; the source file is named next to each table.

---

## 1. Summary

| Requirement | Status | Evidence |
|---|---|---|
| WLASL + ASL-Lex integrated | **Tested**, with one naming correction (§2.1) | `outputs/custom10/dataset_report.json` |
| Vocabulary limited to the ten signs | **Tested** | `src/vocabulary.py`, `tests/test_custom10_vocabulary.py` |
| Consistent label map, preprocessing → training → inference | **Tested** | offline test accuracy and raw-video pipeline accuracy agree (§6.3) |
| MediaPipe hand landmarks | **Tested** on 363/363 clips | `outputs/custom10/detection_report.csv` |
| MediaPipe face landmarks | **Tested** on 363/363 clips | same |
| Combined hand + face features | **Tested** on 357/357 included clips | `custom10_multimodal_fusion_manifest.csv`, hand+face model trained |
| Detection failures / missing modalities handled | **Tested** | blank-video, corrupt-file and no-detection tests |
| No dependency on self-recorded data | **Tested** | flag off; whole pipeline ran without it |
| Runs in the existing environment | **Tested** | no new dependency added |
| Tests executed | **Tested** — 29 passed, 0 failed, 0 skipped | §6.1 |

Not done, and why: live webcam operation was not exercised (this session has no camera), and the sign-variant decisions in §3.2 have not been confirmed by a fluent ASL signer. Both are listed in §7.

---

## 2. Dataset integration

### 2.1 What "ASL-Lex" is in this project

The folder `Capstone\ASL-Lex\` contains two things:

- `ASL_Citizen\` — the **ASL Citizen** dataset: 83,399 webcam clips of isolated ASL signs from 52 participants, with `splits/{train,val,test}.csv` (columns `Participant ID, Video file, Gloss, ASL-LEX Code`).
- `zpha4-datacite.json` — the citation record for **ASL-LEX 2.0**, "a database of lexical and phonological properties for 2,723 signs in American Sign Language".

ASL-LEX is a lexical database, not a video dataset usable for training a recogniser; none of its own data is in the folder. ASL Citizen is the video corpus whose glosses and codes come from ASL-LEX. The integration therefore uses **ASL Citizen video, keyed by its ASL-LEX gloss and code**. Code and reports call the source `ASL_Citizen` and store the ASL-LEX code per clip; this report uses "ASL Citizen (ASL-LEX-annotated)" rather than relabelling it "ASL-Lex".

### 2.2 What each source supplies

| | WLASL | ASL Citizen (ASL-LEX-annotated) |
|---|---|---|
| Language | American Sign Language | American Sign Language |
| Modality supplied | RGB video only — no landmarks, no facial-expression labels | RGB video only — no landmarks, no facial-expression labels |
| Origin of clips | Web dictionary/tutorial sites (in this subset: signschool 13, asldeafined 11, spreadthesign 10, startasl 8, aslbrick 5) | Crowd-recorded webcam clips |
| Label | lower-case English gloss + `variation_id` | upper-case ASL-LEX gloss + ASL-LEX code |
| Signer id | integer `signer_id` | `P<n>` participant id |
| Official split | per-instance train/val/test | per-participant train/val/test |
| Clip formats here | 320×240 to 1920×1080, 25–30 fps | mostly 640×480 at 30 fps; some 960×540, some 15/25 fps |
| Clips in `dataset/videos` | 47 | 316 |
| Licence | C-UDA (computational use, no redistribution) | Microsoft Research licence: non-commercial research only, data must not be redistributed |

Neither dataset provides MediaPipe landmarks or any facial-expression annotation. All landmarks are computed here, from the video.

### 2.3 How the two are combined

One sample table, `dataset/metadata/custom10_samples.csv`, is built by `scripts/build_custom10_dataset.py` from `dataset/manifest.csv`. For each of the 363 clips it looks up the clip's **own source annotation** (the WLASL index JSON, or the ASL Citizen split CSVs), records the source gloss and variant, and maps it through `src/vocabulary.py`. Format differences are absorbed there; from the sample table onward both sources go through identical code.

Checks the builder enforces (it exits non-zero on any failure): every manifest clip exists and is in the table; manifest gloss and signer agree with the source annotation; no two clips are byte-identical (SHA-1); no signer is in more than one split; the label map is exactly the ten words; every split contains every class.

Result (`outputs/custom10/dataset_report.json`): 363 clips, **357 included, 6 excluded**, 0 annotation mismatches, 0 byte-identical duplicates, 0 integrity failures.

---

## 3. Target vocabulary and label mapping

### 3.1 Mapping table

`class_id` is the position in `vocabulary.TARGET_WORDS` and is the same in the sample table, the label files, the model output layer and the predictor.

| id | Target | Class label | WLASL annotation accepted | ASL Citizen annotation accepted (ASL-LEX code) | Included clips (WLASL + ASL Citizen) | train / val / test |
|---|---|---|---|---|---|---|
| 0 | Sorry | `sorry` | `sorry`, variation 0 | `SORRY` (C_01_020) | 33 (3 + 30) | 18 / 3 / 12 |
| 1 | What | `what` | `what`, variation 0 only | `WHAT1` (D_02_094) | 34 (2 + 32) | 17 / 3 / 14 |
| 2 | Really | `really` | `really`, variation 0 | `REALLY` (B_02_021) | 34 (3 + 31) | 16 / 5 / 13 |
| 3 | Okay | `ok` | `ok`, variation 0 | `OK` (F_03_080) | 35 (4 + 31) | 19 / 6 / 10 |
| 4 | Fine | `fine` | `fine`, variation 0 only | `FINE1` (C_01_043) | 43 (4 + 39) | 22 / 5 / 16 |
| 5 | Wow | `wow` | `wow`, variation 0 | `WOW` (F_01_002) | 37 (6 + 31) | 21 / 4 / 12 |
| 6 | No | `no` | `no`, variation 0 | `NO` (C_03_041) | 36 (6 + 30) | 20 / 5 / 11 |
| 7 | Stop | `stop` | `stop`, variation 0 | `STOP` (D_01_010) | 34 (3 + 31) | 19 / 3 / 12 |
| 8 | Come | `come` | `come`, variation 0 | `COME` (C_03_074) | 34 (4 + 30) | 16 / 5 / 13 |
| 9 | Go | `go` | `go`, variation 0 | `GO` (C_03_056) | 37 (6 + 31) | 17 / 7 / 13 |
| | **Total** | | | | **357 (41 + 316)** | **185 / 46 / 126** |

All ten words are available in both sources. Classes are roughly balanced (33–43 clips); the sources are not (88.5% ASL Citizen).

### 3.2 Issues found and how each was handled

1. **"What" is two different signs across the sources.** WLASL's `what` gloss has two variations. Frame-by-frame comparison shows variation 1 (5 clips here) is both palms up, shaken; variation 0 (2 clips) is the index finger drawn across the open palm. ASL Citizen's `WHAT1` (D_02_094), the gloss the 32 ASL Citizen clips carry, is the index-across-palm sign; its `WHAT2` (D_02_084) is the palms-up sign. As assembled, the "what" class therefore mixed two signs. **Handled:** the 5 WLASL variation-1 clips are excluded so the class holds one sign (`62964, 62965, 62968, 62970, 69531`).
   - *Decision for the project owner:* the palms-up sign is arguably the more common everyday "what". Switching the class to it is possible with data already on disk (30 ASL Citizen `WHAT2` clips + 5 WLASL clips) but changes which sign the system recognises and which sign must be self-recorded later. It was not switched here, because that would be substituting a sign.
2. **"Fine" variation 1 in WLASL is a different, two-handed sign** from the open-hand-thumb-to-chest sign in WLASL variation 0 and ASL Citizen `FINE1`. **Handled:** 1 clip excluded (`21874`). ASL Citizen's `FINE2` (D_02_067) is a separate ASL-LEX entry and is not merged in.
3. **"Okay" has no gloss of that spelling.** WLASL has `ok` (no `okay`); ASL Citizen has `OK`. Both are the fingerspelled O-K. The class label is `ok` and the interface displays "Okay". ASL Citizen's `ALRIGHT` is a different sign and is not mapped.
4. **Related glosses deliberately not mapped** (different lexical items): `COMEHERE`, `COMEOUT`, `GOAHEAD`, `GOTHROUGH`, `WILLGO`, `LETGO`, `WHATFOR1–3`, `WHATEVER`, `REALLYINTO`, `TRUE`, `SURE`, `NOT`, `NONE`, `NOBIGDEAL`, `STOPWATCH`; WLASL `come here`, `true`, `real`. Reasons are recorded in `vocabulary.NOT_MAPPED`.
5. **"Come" may differ in production between sources.** In the frames inspected, WLASL clips show both index fingers circling toward the body, while some ASL Citizen `COME` clips show a one-handed motion. Both carry the same gloss with no distinguishing variant id, so nothing was excluded. This is **unverified** and is flagged for review.
6. **ASL versus other sign languages.** Both sources are ASL corpora and only their ASL annotations are mapped; `map_annotation` refuses any other source. One caveat: 10 WLASL clips originate from spreadthesign.com, a multi-language dictionary. WLASL's authors collected them as ASL; that was not independently verified here.

**How the variant decisions were made, and their limit.** They rest on the annotations (WLASL `variation_id`, ASL-LEX code) plus visual comparison of frame sheets. Sheets for "what" and "fine" covered every WLASL clip and three ASL Citizen clips per gloss; the other eight words were spot-checked with two clips per source. The comparison was made by a non-signer. `scripts/make_custom10_review_sheets.py` regenerates the sheets so a fluent ASL signer can confirm or overturn the choices; a change is one line in `src/vocabulary.py` followed by re-running the pipeline.

### 3.3 Leakage control

- **Split by signer.** Train, val and test share no signer: 33 / 11 / 13 distinct signers. ASL Citizen clips keep ASL Citizen's own participant-level split. The split is read from the manifest and verified, not re-drawn, so re-running never reshuffles it.
- **Duplicates.** All 363 clips have distinct SHA-1 hashes. This catches identical files only; a re-encoded copy of the same recording would not be caught.
- **Cross-source signer identity.** WLASL and ASL Citizen use separate id schemes, so the same person appearing in both could not be detected. The two were recorded independently, so the risk is judged low, but it is not excluded.
- **Padding length** (134 frames) is the 95th percentile of *train* clip lengths only.

### 3.4 Remaining data limitations

- Small: 185 training clips, 16–22 per class.
- The test set is 122 ASL Citizen + 4 WLASL clips, so reported accuracy is essentially ASL Citizen accuracy.
- One exemplar style: isolated citation-form signs, front-facing, one signer per clip.

---

## 4. Landmark extraction and detection report

### 4.1 Pipeline

`scripts/run_custom10_extraction.py` runs the four existing, unchanged extraction stages over **all 363 clips** (the 6 excluded from training included, so every sample is accounted for):

1. FaceLandmarker → `(frames, 478, 3)` per clip.
2. Engineered face features `(frames, 20)` (kept for compatibility; the custom10 models use the raw mesh).
3. HandLandmarker (2 hands) + PoseLandmarker → `(frames, 2, 21, 3)` and `(frames, 33, 4)`.
4. Engineered hand `(frames, 132)` and pose `(frames, 32)` features.

A frame where a detector finds nothing is stored as zeros and counted as not detected. Nothing is interpolated. A clip that cannot be decoded is recorded with status `error` and its message; the run continues. The report is computed from the landmark arrays on disk, not from stage logs.

Definitions: a modality is **detected** in a clip if at least one frame has it; **reliable** if at least 50% of frames have it (`config.CUSTOM10_RELIABLE_DETECTION_RATE`). "Face detected" means MediaPipe located a face mesh. It is not a statement about facial expression.

### 4.2 Clip-level results

Source: `outputs/custom10/detection_summary.json`.

| Group | Clips | Processed without error | Hand detected | Face detected | Both detected | Hand only | Face only | Neither | Failed |
|---|---|---|---|---|---|---|---|---|---|
| All clips | 363 | 363 (100%) | 363 (100%) | 363 (100%) | 363 (100%) | 0 | 0 | 0 | 0 |
| Included in training | 357 | 357 | 357 (100%) | 357 (100%) | 357 (100%) | 0 | 0 | 0 | 0 |
| ASL Citizen | 316 | 316 | 316 (100%) | 316 (100%) | 316 (100%) | 0 | 0 | 0 | 0 |
| WLASL | 47 | 47 | 47 (100%) | 47 (100%) | 47 (100%) | 0 | 0 | 0 | 0 |

Every sample supports both modalities; there is no sample to explain as hand-only, face-only or failed.

Under the stricter "reliable" definition the picture differs:

| Group | Hand reliable (≥50% of frames) | Face reliable | Both reliable |
|---|---|---|---|
| All clips (363) | 117 (32.2%) | 363 (100%) | 117 (32.2%) |
| ASL Citizen (316) | 81 (25.6%) | 316 (100%) | 81 (25.6%) |
| WLASL (47) | 36 (76.6%) | 47 (100%) | 36 (76.6%) |

### 4.3 Frame-level results

| Group | Frames | Hand frames | Face frames | Both in the same frame | Hand rate within hand span |
|---|---|---|---|---|---|
| All clips | 26,156 | 11,498 (43.96%) | 26,120 (99.86%) | 11,490 (43.93%) | 92.44% |
| ASL Citizen | 22,931 | 9,592 (41.83%) | 22,919 (99.95%) | 9,584 (41.79%) | 91.73% |
| WLASL | 3,225 | 1,906 (59.10%) | 3,201 (99.26%) | 1,906 (59.10%) | 96.17% |

*Hand span* is the stretch from a clip's first to its last hand detection. 52.4% of all frames lie outside it.

Per word (included clips):

| Word | Clips | Hand frame rate | Hand rate within span | Face frame rate | Clips with <10 hand frames |
|---|---|---|---|---|---|
| sorry | 33 | 53.0% | 97.4% | 99.96% | 0 |
| what | 34 | 45.1% | 92.8% | 100.0% | 1 |
| really | 34 | 37.5% | 94.6% | 99.87% | 3 |
| ok | 35 | 38.5% | 93.8% | 99.46% | 0 |
| fine | 43 | 42.0% | 91.6% | 100.0% | 0 |
| wow | 37 | 51.5% | 92.3% | 99.96% | 0 |
| no | 36 | 45.1% | 95.6% | 99.92% | 0 |
| stop | 34 | 46.0% | 87.4% | 99.69% | 0 |
| come | 34 | 37.2% | 82.3% | 99.83% | 6 |
| go | 37 | 41.3% | 95.3% | 99.96% | 0 |

### 4.4 Reading the results

- **Faces are found almost always** (99.86% of frames). 16 clips miss at least one frame; the worst is WLASL `39584` at 81.7%.
- **Hands are found in under half of all frames, mostly for a benign reason.** Clips begin and end with the signer at rest, hands below or outside the frame; that accounts for the 52% of frames outside the hand span. Inside the span, detection is 92.4%.
- **The remaining ~8% in-span misses are real dropouts.** Likely causes, not individually verified: motion blur during fast movement, hands overlapping each other or the face, hands partly leaving the frame, and low resolution (several WLASL clips are 320×240). "Come" (82.3%) and "stop" (87.4%) are lowest; both involve fast movement or hand-on-hand contact.
- **Ten clips have fewer than 10 hand frames** (minimum 3), all ASL Citizen, six of them "come". These count as "hand detected" but carry very little hand signal. They are kept, since removing hard examples would inflate accuracy, but they are a plausible source of errors.
- **Handedness labels are unverified.** MediaPipe labelled 8,937 right-hand and 4,699 left-hand frames; whether left/right matches the signer's actual hands was not checked.

### 4.5 Combined features

`src/preprocessing/build_custom10_multimodal_features.py` writes one `(134, 1598)` tensor per included clip — raw face mesh `[0:1434]`, hand features `[1434:1566]`, pose features `[1566:1598]` — plus a padding mask and a label file recording how many frames really had each modality. Result: 357/357 fused, 0 errors; 357 have hand frames, 357 have face frames, 357 have both.

---

## 5. Self-recorded dataset

No self-recorded clips of the ten signs exist. Nothing was generated or substituted, and no result in this report involves self-recorded data.

- Switch: `config.SELF_RECORDED_ENABLED`, default `False` (env `SLR_SELF_RECORDED=1` to enable).
- `custom10.self_recorded_status()` reports the real state and returns `available: False` unless the flag is on **and** the manifest and clips exist. Current output: *"disabled (config.SELF_RECORDED_ENABLED is False); self-recorded data is not used"*.

Components that depend on the future dataset:

| Component | Dependency | Current state |
|---|---|---|
| `config.SELF_RECORDED_DIR`, `SELF_RECORDED_MANIFEST_PATH` | Where clips and their manifest (`video_id, word, signer_id, video_path`) are expected | Paths defined, nothing there |
| `src/custom10.py::load_self_recorded_rows` | Reads that manifest | **Implemented**, returns `[]`; not exercised on real data |
| `scripts/evaluate_custom10.py --self-recorded` | Runs the predictor on those clips | **Implemented**; exits with "Self-recorded evaluation not run: disabled…" (verified) |
| Training on self-recorded clips | — | **Planned**, deliberately absent: such clips get split `self_recorded`, which the training `Dataset` cannot select |
| `scripts/prepare_demo_dataset.py`, `scripts/evaluate_demo_dataset.py`, `data/raw/demo_dataset/` | An *earlier* self-recorded set (20 clips, ten different WLASL300 words such as Eat, Family) | Kept, untouched. Not the ten target signs; tied to the archived WLASL300 model |
| `scripts/run_webcam_demo.py`, `src/capture.py` | A camera, not a dataset | Kept; not exercised here (no camera) |

---

## 6. Testing and verification

### 6.1 Automated tests

`python -m pytest tests/` → **29 passed, 0 failed, 0 skipped** (21 s).

| File | Tests | Covers |
|---|---|---|
| `tests/test_custom10_vocabulary.py` | 9 | exactly ten words; both sources cover each; supported annotations map; other variants, related glosses, unknown variant and non-ASL sources are refused with a reason; builder catches signer leakage, wrong class ids, a class missing from a split, byte-identical duplicates; self-recorded data off |
| `tests/test_custom10_pipeline.py` | 16 | real sample table passes every integrity check; label maps and fused label files match the vocabulary; MediaPipe hand **and** face extraction on a real clip; blank video → zeros, not invented landmarks; corrupt file → `error` status without a crash; fusion layout and frame-mismatch rejection; all five model modes give ten finite logits with a missing face or missing hand; predictor returns the ten words and both detection rates; predictor warns on undetected hands and on empty input; archived profile fails with a clear message |
| `tests/test_frame_preprocessing.py` | 4 | existing crop-math tests, still passing |

Not run: `tests/smoke_test.py` (pre-existing, needs a webcam; it is a script, not a pytest test).

### 6.2 Model results

All models: same split, same seed, same recipe (class-weighted loss, label smoothing 0.1, augmentation, early stopping on validation loss). Test set: 126 clips from 13 signers never seen in training. Source: `outputs/models/custom10/<run>/metrics.json`.

| Run | Input | Params | Best epoch | Train acc | Val acc (46) | **Test acc (126)** | Test macro P / R / F1 |
|---|---|---|---|---|---|---|---|
| `hand_only_transformer` | hands | 219,691 | 50 | 100% | 95.65% | **86.51%** (109/126) | 0.877 / 0.868 / 0.864 |
| `hand_pose_transformer` | hands + pose | 222,763 | 68 | 100% | 95.65% | **86.51%** (109/126) | 0.864 / 0.867 / 0.858 |
| `face_hand_joint_transformer` | face + hands | 483,563 | 42 | 100% | 97.83% | **88.89%** (112/126) | 0.887 / 0.886 / 0.881 |
| `face_hand_pose_joint_transformer` | face + hands + pose | 486,635 | 88 | 100% | 97.83% | **87.30%** (110/126) | 0.873 / 0.873 / 0.869 |
| `face_only_transformer` | face | 482,347 | 3 | 8.65% | 10.87% | **10.32%** (13/126) | 0.010 / 0.100 / 0.019 |

Hand-only per class on test (precision / recall / support): sorry 0.86 / 1.00 / 12 · what 0.90 / 0.64 / 14 · really 1.00 / 0.77 / 13 · ok 0.83 / 1.00 / 10 · fine 0.94 / 0.94 / 16 · wow 0.65 / 0.92 / 12 · no 1.00 / 0.82 / 11 · stop 0.82 / 0.75 / 12 · come 0.85 / 0.85 / 13 · go 0.93 / 1.00 / 13. Confusion matrices are in each run's `test_confusion_matrix.csv`.

What these results do and do not show:

- **The gesture-only baseline works**: 86.5% on unseen signers across ten classes (chance is 10%).
- **Adding the face mesh scored three more clips correct (112 vs 109 of 126).** That is one training seed and a three-clip difference; §6.3 tests it and it is not statistically distinguishable from no difference. It is not evidence that facial information helps.
- **All models reach 100% training accuracy** with 185 training clips, so they overfit; validation (46 clips) is too small to rank them reliably.
- **The face-only model did not learn at all** — it does not fit even its own training data (8.65%), which is a training failure, not merely a weak result. Two retries were made: learning rate 1e-4 with patience 25 (train 11.4%, test 9.5%) and learning rate 3e-4 without augmentation (train 8.7%, test 11.9%). Neither fit. So neither learning rate nor augmentation noise is the cause; the root cause is **not established**. Candidates not yet tested: the single-branch face path's input scaling, and dropout 0.4 on a 2,868-dimensional input with 185 samples. Until that is resolved, "face alone carries no sign information" is *not* a supported conclusion, and the face branch inside the fusion models has not been shown to contribute.

### 6.3 End-to-end check of the production predictor

`scripts/evaluate_custom10.py` decodes the 126 raw test videos and runs them through `src/inference.py::SignPredictor` — the code path the web and webcam demos use — re-extracting landmarks inside the predictor.

Source: `outputs/models/custom10/<run>/pipeline_eval_test*.json` and `.csv`.

| Configuration | Clips / errors | Top-1 | Top-3 | Macro F1 | Offline test acc (§6.2) | Mean time per clip | Processing speed |
|---|---|---|---|---|---|---|---|
| Hand-only model, face detector off | 126 / 0 | 86.51% | 95.24% | 0.864 | 86.51% | 2.52 s (p95 4.46 s) | 26.8 frames/s |
| Hand-only model, face detector on for reporting (demo default) | 126 / 0 | 86.51% | 95.24% | 0.864 | 86.51% | 3.65 s (p95 6.17 s) | 18.3 frames/s |
| Hand + face model | 126 / 0 | 88.89% | 94.44% | 0.881 | 88.89% | 3.68 s (p95 6.20 s) | 18.2 frames/s |

Findings:

- **Label mapping and feature layout are consistent end to end.** Accuracy from raw video equals the offline accuracy from stored tensors for both models, and predictions are identical with the face detector on or off for the hand-only model.
- **Hand-only versus hand + face is not a significant difference.** On the same 126 clips, 4 are right only with hand-only and 7 only with hand + face; exact McNemar test p = 0.55. The 95% intervals also overlap almost entirely (86.5% ± 6.0 vs 88.9% ± 5.5 points).
- **Latency is almost entirely MediaPipe.** Landmark extraction is 99.8% of processing time; the model's forward pass is 4–7 ms. Clips average 67 frames (about 2.2 s of video at 30 fps), so the hand-only configuration processes slightly slower than real time on this CPU (26.8 frames/s) and the face-inclusive ones clearly slower (18 frames/s). These figures are file-based on a CPU-only laptop; live-camera latency was not measured.
- **By source:** ASL Citizen 87.7% (122 clips); WLASL 2 of 4 correct, far too few to interpret.
- **Low-detection warnings fired on 4 clips** (hand in under 20% of frames); 2 of those 4 were misclassified.
- Weakest classes for the hand-only model: what (9/14), really (10/13), stop (9/12).

### 6.4 Web demo

Exercised through Flask's test client (no browser): page loads and names the loaded model; a test-split "ok" clip uploaded to `/predict` returned "Okay 96.3%" with hand and face detection rates; a corrupt upload returned "Inference failed: Could not open video…" without crashing; a `.txt` upload was rejected; the upload folder was empty afterwards.

### 6.5 Failures met and their corrections

| Problem | Root cause | Correction |
|---|---|---|
| The demo could not load any model | `SignPredictor` read `wlasl300_sequence_length_stats.json`, removed when the dataset was replaced on 2026-10-07 | Predictor is now profile-based; default is the ten-sign model; the archived profile raises a clear `PredictorLoadError` naming the missing file |
| "What" class mixed two signs | WLASL `what` variation 1 ≠ ASL Citizen `WHAT1` | Variant-aware mapping; 5 clips excluded (§3.2) |
| One "fine" clip was a different sign | WLASL `fine` variation 1 | Excluded (§3.2) |
| Hand detection looked alarmingly low (44% of frames) | Rest frames at clip ends, not detector failure | Added hand-span metrics to the report; 92.4% within span (§4.3) |

---

## 7. Outstanding items

| Item | Status | What is needed |
|---|---|---|
| Sign-variant choices (§3.2), especially which "what" | **Needs confirmation** | Review by a fluent ASL signer using the review sheets |
| "Come" production difference between sources | **Unverified** | Same review |
| Live webcam run of the ten-sign model | **Not tested** | A machine with a camera |
| Self-recorded dataset | **Blocked** on data collection | Recordings + manifest, then `SLR_SELF_RECORDED=1` |
| Archived WLASL300 model and its two evaluation scripts | **Blocked** | Restore WLASL300 metadata from the backup archive |
| Results from a single training seed | **Limitation** | Repeat with several seeds before drawing conclusions from small differences |
| Sharing trained checkpoints | **Open question** | Checkpoints are trained mostly on ASL Citizen video, whose licence is non-commercial research only; check the terms before publishing weights |

---

## 8. Files

### New

| File | Purpose |
|---|---|
| `src/vocabulary.py` | The ten words, class ids, display names, per-source mapping rules, list of glosses deliberately not mapped |
| `src/custom10.py` | Loads the sample table; single switch point for self-recorded data |
| `src/models/model_factory.py` | Builds a model from a mode name; shared by training and inference |
| `src/preprocessing/build_custom10_multimodal_features.py` | Fuses face + hand + pose into padded training tensors |
| `scripts/build_custom10_dataset.py` | Builds and verifies the sample table, split and label maps |
| `scripts/run_custom10_extraction.py` | Runs MediaPipe extraction; writes the detection report |
| `scripts/train_custom10.py` | Trains/evaluates one model mode |
| `scripts/evaluate_custom10.py` | End-to-end predictor evaluation on raw videos |
| `scripts/make_custom10_review_sheets.py` | Frame sheets for human review of the label mapping |
| `tests/test_custom10_vocabulary.py`, `tests/test_custom10_pipeline.py` | Tests (§6.1) |
| `outputs/custom10/{dataset_report.json, detection_report.csv, detection_summary.json}` | Evidence |
| `outputs/models/custom10/<run>/` | Checkpoints, metrics, confusion matrices, pipeline evaluations |
| `docs/custom10_part1_report.md` | This report |

### Modified

| File | Change | Reason |
|---|---|---|
| `src/config.py` | Appended a custom10 block (paths, slices, inference profile, self-recorded switch) | New dataset configuration; nothing existing altered |
| `src/inference.py` | Profile-based loading; extracts only the modalities the model uses; reports face detection; warns per modality; uses the video's own timestamps | Serve the ten-sign model; support hand+face models; fix the broken default |
| `app.py`, `templates/index.html` | Model name from the predictor; display names; face detection rate; neutral title/footer | Reflect the loaded model |
| `scripts/run_webcam_demo.py` | Display names; face detection in the status line | Same |
| `scripts/validate_inference_pipeline.py`, `scripts/evaluate_demo_dataset.py` | Request the `wlasl300` profile explicitly | They evaluate the archived model |
| `README.md` | Current-system section and run instructions | Documentation |

Left as they were: all extraction and feature-engineering modules, all model classes, the training harness (`src/train.py`), `src/dataset.py`, and every WLASL100/WLASL300 script.

Local-only (git-ignored) changes: `dataset/metadata/custom10_split.csv` was regenerated with extra columns; the previous version is kept beside it as `custom10_split.pre_20261010.bak.csv`. The project owner committed the code as `63e166d` during this session; the later changes (this report, the detection-span metrics, the template footer, the README status row, the detection report and model outputs) are uncommitted.

---

## 9. Running the system

```bash
# 1. Sample table, split, label maps (source annotation files needed once)
python scripts/build_custom10_dataset.py --wlasl-index <path>/WLASL_v0.3.json --asl-citizen-root <path>/ASL_Citizen
python scripts/build_custom10_dataset.py --check            # re-verify, no external files

# 2. MediaPipe extraction + detection report (resume-safe; ~40 min for 363 clips on this CPU)
python scripts/run_custom10_extraction.py
python scripts/run_custom10_extraction.py --report-only     # rebuild the report only

# 3. Fuse features
python -m src.preprocessing.build_custom10_multimodal_features

# 4. Train
python scripts/train_custom10.py --mode hand --run-name hand_only_transformer --class-weighted --augment
python scripts/train_custom10.py --mode face_hand --run-name face_hand_joint_transformer --class-weighted --augment

# 5. End-to-end evaluation on raw test videos
python scripts/evaluate_custom10.py [--run-name <run>] [--no-face-report]

# 6. Demos
python app.py                       # http://127.0.0.1:5000
python scripts/run_webcam_demo.py   # needs a camera

# 7. Tests
python -m pytest tests/

# Optional: review sheets for a signer to check the label mapping
python scripts/make_custom10_review_sheets.py --word what --per-source 40
```

Switches: `SLR_INFERENCE_PROFILE` (`custom10` default, `wlasl300` archived), `SLR_REPORT_FACE` (`1` default; `0` skips face detection for a hand-only model), `SLR_SELF_RECORDED` (`0` default).

# Capstone 2 Evaluation Report — Ten-Sign ASL Recognition

**Scope:** ten isolated ASL signs (Sorry, What, Really, Okay, Fine, Wow, No,
Stop, Come, Go); open data only (WLASL + ASL Citizen); CPU-only.
**Date of runs:** 22 October 2026 (Week 3–4 of the supervisor's plan).
**Status key:** ✅ completed and measured · 🟡 partially done · ⏳ planned, not done.

Every number below was produced by a script in this repository. The script and
its output file are named next to each table, so the figure can be traced and
re-generated. Nothing is estimated or filled in by hand.

---

## 1. Summary of findings

| Research question | Finding | Evidence |
|---|---|---|
| RQ1: does face/pose information improve on hand-only? | **No reliable improvement.** Hand + face averages +2.7 points over hand-only (90.5% vs 87.8%, 5 seeds). The 95% signer-cluster CI [−0.0, +5.7] touches zero and the Holm-adjusted p is 0.18. Adding pose, alone or with face, is slightly worse (not significant). Face alone is at chance (10.3%). | §5 |
| Why does face-only fail? | (1) The face-only Transformer **cannot even fit the training set** (train acc ≤ 16%). Its input differs very little from clip to clip compared with the mean face shape. Standardizing the input raises train acc to about 55% but test only to 13–17%. (2) Face features identify the **signer** (79% vs 3.4% chance), which cannot transfer to unseen test signers. (3) A face signal does exist but is weak: a linear probe reaches 24% (p < 10⁻⁵ vs chance). | §6 |
| RQ2: ImageNet CNN vs landmark Transformer | The landmark Transformer is **much more accurate**: 87.8% ± 1.1 vs 20.8% ± 6.4 (difference −67 points, CI [−74, −59]). The frozen CNN is **5.4× faster** end to end (234 ms vs 1,267 ms per clip) because MediaPipe hand tracking dominates the Transformer's latency. | §7 |
| RQ3: is the prototype fast enough for practical use? | Record-then-predict: about 1.3 s per clip for the hand-only model and 1.8 s as the app currently runs it (face detection is also run, for reporting). Continuous real-time interpretation is not implemented. | §8 |
| Robustness to missing hands | Removing 25% of hand detections barely matters (hand-only 87.8% → 87.1%). At 75% removed, hand-only falls to 56.7%, while face+hand (83.2%) and hand+pose (73.5%) degrade less. Face and pose information buys robustness to missing hands that clean accuracy does not show. Simulated, random drops only. | §5.4 |
| Facial affect / question marker | Question marker **not implemented** (no labelled data). Affect: **experimental FER-2013 pilot added 29 Oct** (test macro-F1 0.754 ± 0.006 on FER-2013, not validated on signing); off by default in the prototype, which otherwise shows both tasks as "not available". | `docs/fer2013_results.md`, `docs/facial_tasks_feasibility.md` |

---

## 2. Dataset composition and exclusions ✅

Source: `scripts/build_custom10_dataset.py` (sample table, split) and
`scripts/audit_custom10_dataset.py` → `outputs/custom10/dataset_audit.{json,md}`.

- **363 clips** in `dataset/manifest.csv`: 47 WLASL, 316 ASL Citizen.
- **6 excluded** (all WLASL): 5 × *what* variation 1 (palms-up, shaken, which is
  ASL Citizen WHAT2, a different sign) and 1 × *fine* variation 1 (a
  two-handed sign that differs from FINE1). The exclusion rules live in
  `src/vocabulary.py`. They were judged from frames by a non-signer and still
  need confirming by an ASL-fluent person.
- **357 included:** 41 WLASL + 316 ASL Citizen.

| Word | train | val | test |
|---|---|---|---|
| Sorry | 18 | 3 | 12 |
| What | 17 | 3 | 14 |
| Really | 16 | 5 | 13 |
| Okay | 19 | 6 | 10 |
| Fine | 22 | 5 | 16 |
| Wow | 21 | 4 | 12 |
| No | 20 | 5 | 11 |
| Stop | 19 | 3 | 12 |
| Come | 16 | 5 | 13 |
| Go | 17 | 7 | 13 |
| **Total** | **185** | **46** | **126** |

By source: train 26 WLASL / 159 ASL Citizen; val 11 / 35; **test 4 / 122**.
Validation has only 3 clips for four of the words, so early stopping on val
loss is noisy (see §9).

**Label mapping verified:** the label maps on disk equal `src/vocabulary.py`
(class order fixed; "ok" is shown as "Okay"). No target word is missing from
any split.

**Licensing:** WLASL is distributed for research use. ASL Citizen is under
Microsoft Research licence terms: non-commercial research only, no
redistribution of the data or modifications, and publications must not
include a substantial portion of it. Videos and every derived array
(landmarks, CNN embeddings) stay out of git.

## 3. Split methodology and leakage checks ✅

- **Signer-independent split.** Each signer (key = `source:signer_id`) appears
  in exactly one of train/val/test: 33 / 11 / 13 signers. The audit re-checked
  this independently: **0 signers in more than one split.**
- **Exact duplicates:** 0 files share a SHA-1, within or across splits.
- **Near-duplicates:** each clip got a 512-bit perceptual signature (8×8
  average hash of 8 frames). Cross-split pairs: 37,616; median distance 213
  bits; 1st percentile 80. The 21 pairs flagged at ≤ 48 bits were reviewed:
  19 pair *different words* (so they cannot be the same recording), and the two
  same-word pairs were inspected visually and show different people in
  different rooms. All 21 are similar recording set-ups (plain wall, same
  studio), not duplicates. **No duplicate recording crosses a split.** The
  hash is coarse, so this check guards against re-uploads, not against
  identical backgrounds.
- The same split file (`dataset/metadata/custom10_split.csv`) is used by every
  experiment below, and all test results are on the same 126 clips. This is
  enforced by `tests/test_reported_metrics.py`, which fails if any run's saved
  predictions cover a different set of clips.
- **Training tensors** (added 23 Oct): all 357 (features, mask, label) triples
  were opened and checked: shape (134, 1598), finite values, mask marking
  exactly the first min(frames, 134) frames, padding exactly zero, and label
  file = split table = vocabulary. 0 problems
  (`src/custom10.py::check_fused_tensors`, `tests/test_data_integrity.py`).
- **Train/inference consistency:** for a real test clip, the production
  extractor reproduces the stored training tensor within 1e-4 for face, hand
  and pose features. End-to-end predictions match offline predictions on
  126/126 test clips.
- **Truncation:** 18 clips exceed 134 frames (10 train, 3 val, 5 test). Only
  3 training clips lose any hand-detected frames (5.6% of their hand frames);
  no test clip does.

## 4. Feature extraction and detection coverage ✅

MediaPipe Tasks (Hand, Face, Pose Landmarker), VIDEO mode, every frame. The
fused tensor is (time, 1598): raw face mesh 478×3 = 1434, engineered hand
features 132, pose features 32. Missing detections are zero-filled, never
interpolated. Sequences are padded or truncated to 134 frames (95th percentile
of train lengths), with a boolean mask.

The earlier claim that hands were "detected in all 363 clips" means **at least
one frame per clip**. At frame level the picture differs:

| Subset | Clips | Hand frames % | Face frames % | Pose frames % | Clips with hands in ≥ 50% of frames | Clips with hands in < 20% |
|---|---|---|---|---|---|---|
| All included | 357 | 43.8 | 99.9 | 100.0 | 31.7% | 9 |
| Train | 185 | 43.9 | 99.8 | 99.9 | 29.2% | 4 |
| Val | 46 | 44.0 | 99.9 | 99.9 | 41.3% | 1 |
| Test | 126 | 43.8 | 99.9 | 100.0 | 31.7% | 4 |
| ASL Citizen | 316 | 41.8 | 99.95 | 99.99 | 25.6% | 9 |
| WLASL | 41 | 60.5 | 99.2 | 99.7 | 78.0% | 0 |

Hands are missing from most frames mainly because ASL Citizen clips include
rest periods before and after the sign. Within the span from the first to the
last hand detection, hands are found in 92.4% of frames
(`outputs/custom10/detection_summary.json`). *Come*, *Really* and *Okay* have
the lowest coverage (17–18% of clips with hands in ≥ 50% of frames).

## 5. Input-modality comparison (RQ1) ✅

**Protocol.** Five modes, each trained with 5 seeds (42–46), with the same recipe,
split and evaluation for all. Scripts: `scripts/run_custom10_seeds.py` →
`outputs/models/custom10/seeds/<mode>/seed<k>/`; analysis:
`scripts/analyze_custom10_seeds.py` → `outputs/custom10/analysis/`.

**Recipe (all landmark modes):** temporal Transformer encoder (d_model 96, 4
heads, 2 layers, feed-forward 256, dropout 0.4, attention pooling); Adam, lr
1e-3, weight decay 1e-3, batch 16; class-weighted cross-entropy with label
smoothing 0.1; at most 100 epochs, early stopping on val loss (patience 15),
best checkpoint restored. Training-time augmentation: Gaussian jitter (σ 0.01),
scale (σ 0.05), random time masking (p 0.3, ≤ 8 frames), plus ±5° rotation of
the face mesh for face modes. Face modes normalize the mesh (nose-centred,
inter-ocular scaled) and add frame-to-frame velocity. Joint fusion models
(`face_hand`, `face_hand_pose`) put face and hand tokens into one encoder.

**Baseline reproduction.** Re-running every original single-seed model
with seed 42 reproduced it **exactly**: hand 86.51% / F1 0.8640, best epoch 50;
hand+pose 86.51%; face 10.32%; face+hand 88.89% / F1 0.8814. Training is
deterministic on this CPU.

### 5.1 Results (test split, 126 clips, 13 unseen signers; mean ± SD over 5 seeds)

| Mode | Top-1 | Top-5 | Macro-P | Macro-R | Macro-F1 | Params | Train time (s) |
|---|---|---|---|---|---|---|---|
| hand (baseline) | 0.878 ± 0.011 | 0.994 ± 0.009 | 0.883 ± 0.011 | 0.879 ± 0.011 | 0.876 ± 0.011 | 219,691 | 91 |
| hand + pose | 0.868 ± 0.016 | 0.990 ± 0.010 | 0.871 ± 0.019 | 0.869 ± 0.017 | 0.864 ± 0.017 | 222,763 | 115 |
| face | 0.103 ± 0.017 | 0.517 ± 0.024 | 0.010 ± 0.002 | 0.100 ± 0.000 | 0.019 ± 0.003 | 482,347 | 37 |
| face + hand | **0.905 ± 0.024** | 0.990 ± 0.010 | 0.907 ± 0.027 | 0.904 ± 0.026 | **0.901 ± 0.027** | 483,563 | 301 |
| face + hand + pose | 0.856 ± 0.018 | 0.984 ± 0.006 | 0.859 ± 0.017 | 0.852 ± 0.017 | 0.850 ± 0.018 | 486,635 | 297 |

Individual runs (test top-1, seeds 42/43/44/45/46):
hand .865/.889/.889/.873/.873 · hand+pose .865/.881/.889/.857/.849 ·
face .103/.103/.103/.079/.127 · face+hand .889/.873/.929/.905/.929 ·
face+hand+pose .873/.865/.857/.857/.825 (`outputs/custom10/analysis/seed_runs.csv`).

With 10 classes, top-5 is close to saturation (≥ 98%) for every working model,
so it does not discriminate between them. It is reported, but conclusions rest
on top-1 and macro-F1.

### 5.2 Paired statistical comparison against hand-only

Tests (`src/stats.py`, all on the same 126 test clips):
1. **Primary: signer-cluster paired bootstrap** (10,000 resamples of the 13
   test signers with all their clips) of the seed-averaged accuracy
   difference. Resampling signers keeps within-signer correlation;
   averaging seeds includes training noise. A 95% CI that excludes 0 counts
   as evidence. Holm correction is applied across the 5 comparisons.
2. **Exact McNemar per seed** (seed *k* vs seed *k*). It assumes independent
   clips, which is only approximately true, so it is a consistency check.
3. **Wilcoxon signed-rank on the 5 per-seed accuracies.** With n = 5 the
   smallest attainable two-sided p is 0.0625, so it **cannot** reach 0.05. It
   is reported only to show that.

| Comparison (other − hand) | Mean diff | 95% signer-cluster CI | Bootstrap p | Holm p | McNemar p per seed (other-only / hand-only correct) |
|---|---|---|---|---|---|
| face + hand | +0.027 | [−0.000, +0.057] | 0.060 | 0.181 | 0.55 (7/4), 0.77 (5/7), 0.18 (7/2), 0.42 (9/5), 0.065 (9/2) |
| hand + pose | −0.010 | [−0.040, +0.020] | 0.553 | 0.553 | all ≥ 0.58 |
| face + hand + pose | −0.022 | [−0.059, +0.013] | 0.242 | 0.484 | all ≥ 0.24 |
| face only | −0.775 | [−0.823, −0.721] | < 0.001 | < 0.001 | all < 0.001 |
| CNN (§7) | −0.670 | [−0.744, −0.592] | < 0.001 | < 0.001 | all < 0.001 |

**Interpretation.** Face + hand is the best mean and wins in 4 of 5 seeds,
but no test shows a difference from hand-only at α = 0.05. Adding pose does
not help. With 126 test clips from 13 signers, a 2–3 point effect is near the
detection limit of this design. Showing it reliably would need more test signers.
This matches the earlier WLASL300 finding (`docs/final_experiment_report.md`,
296 classes), where adding face *lowered* accuracy. Across both studies, there is
no evidence that face landmarks help isolated-sign recognition with this
architecture.

### 5.3 Per-class F1 (mean over 5 seeds) and weak signs

| Mode | Sorry | What | Really | Okay | Fine | Wow | No | Stop | Come | Go |
|---|---|---|---|---|---|---|---|---|---|---|
| hand | .947 | **.731** | .909 | .887 | .958 | .887 | .902 | **.768** | .812 | .956 |
| face + hand | .985 | **.764** | .950 | .855 | .952 | .878 | .855 | .889 | .883 | 1.000 |
| hand + pose | .976 | **.703** | .881 | .857 | .936 | .903 | .759 | .810 | .829 | .985 |
| face + hand + pose | .977 | .753 | .877 | .806 | .962 | .821 | .797 | **.706** | .834 | .971 |

(SDs in `outputs/custom10/analysis/per_class_f1.csv`.) **What** is the weakest
sign in every mode. Summed over seeds, the most frequent confusions for
hand-only are What→Stop (8 of 630 test predictions), No→Okay (7), Stop→What (7)
and Really→Go (6). For face + hand they are What→Fine (7), What→Come (6) and
No→Okay (6). Confusion matrices summed over seeds:
`outputs/custom10/analysis/confusion_<group>.csv`; per seed:
`.../seeds/<mode>/seed<k>/test_confusion_matrix.csv`.

### 5.4 Missing-hand robustness ✅ (added 23 Oct; analysis only, no retraining)

Script: `scripts/analyze_missing_data.py` → `outputs/custom10/robustness/`.
It uses the same 126 test clips and the 5 existing checkpoints per mode.

**Controlled stress test.** In every test clip, a fixed fraction of the
frames in which a hand was detected has its hand landmarks removed. Features
are recomputed with the offline feature code, so velocities stay consistent.
The dropped frames come from a fixed RNG and are identical for every model
(paired). The 0% condition reproduces the primary results exactly, which
confirms the set-up.

| Model | 0% dropped | 25% | 50% | 75% | Face removed (0% dropped) |
|---|---|---|---|---|---|
| hand | 0.878 ± 0.011 | 0.871 ± 0.015 | 0.810 ± 0.035 | 0.567 ± 0.065 | — |
| hand + pose | 0.868 ± 0.016 | 0.865 ± 0.027 | 0.852 ± 0.027 | 0.735 ± 0.045 | — |
| face + hand | 0.905 ± 0.024 | 0.898 ± 0.020 | 0.883 ± 0.029 | 0.832 ± 0.039 | 0.729 ± 0.053 |
| face + hand + pose | 0.856 ± 0.018 | 0.844 ± 0.012 | 0.844 ± 0.012 | 0.741 ± 0.025 | 0.846 ± 0.015 |

(Top-1, mean ± SD over 5 seeds; macro-F1 in `stress_test.csv`.)

Reading:
- **All models tolerate moderate loss.** With a quarter of the hand detections
  removed, accuracy changes by at most 1.2 points.
- **Extra modalities add robustness, not clean accuracy.** At 75% loss, hand-only
  falls 31 points, while face + hand loses 7 and hand + pose loses 13. This is a
  benefit of the extra modalities that §5.2's clean comparison cannot show.
- **Face + hand relies on the face.** Blanking the face costs it 18 points;
  face + hand + pose loses only 1. Blanking the face is an out-of-distribution
  input (faces were present in 99.9% of training frames). It shows how much the
  model leans on the face, not a realistic failure.
- **Limitation:** drops are random frames. Real misses tend to be contiguous
  (a hand leaving the frame), which was not simulated.

**Observational breakdown** (seed-averaged accuracy, `accuracy_by_subgroup.csv`):

| Subgroup | Clips | Signers | hand | face + hand | CNN |
|---|---|---|---|---|---|
| Hand rate < 0.20 | 4 | 3 | 0.700 | 0.800 | 0.250 |
| Hand rate 0.20–0.35 | 34 | 10 | 0.888 | 0.929 | 0.176 |
| Hand rate 0.35–0.50 | 48 | 11 | 0.892 | 0.883 | 0.229 |
| Hand rate ≥ 0.50 | 40 | 11 | 0.870 | 0.920 | 0.205 |
| ≤ 60 frames | 59 | 8 | 0.807 | 0.834 | 0.193 |
| 61–90 frames | 44 | 10 | 0.950 | 0.991 | 0.195 |
| 91–134 frames | 18 | 4 | 0.944 | 0.933 | 0.233 |
| > 134 frames (truncated) | 5 | 1 | 0.840 | 0.880 | 0.400 |
| ASL Citizen | 122 | 11 | 0.890 | 0.911 | 0.210 |
| WLASL | 4 | 2 | 0.500 | 0.700 | 0.150 |

Above 20%, a clip's hand-detection rate shows no clear relationship with
accuracy. Short clips (≤ 60 frames) are classified less accurately. These
subgroups are small and confounded with signer (59 short clips from 8
signers) and with sign, so the table locates errors but does not establish
causes. The 4 WLASL test clips are too few to support any claim about WLASL.

## 6. Why the face-only model fails ✅

Script: `scripts/diagnose_face_only.py --retrain-standardized 42 43 44` →
`outputs/custom10/face_only_diagnosis.json`.

| Check | Result | Reading |
|---|---|---|
| Training curves | Max train acc 11–16% across all face-only runs (incl. 100 epochs at lr 1e-4); hand-only reaches 100% with the same recipe | **Under-fitting:** the model never learns the training set |
| Input validity | 0 NaN/Inf; 34 of 25,201 valid frames lack a face; normalized values finite (\|x\| ≤ 2) | The data is not broken |
| Scale | Mean within-clip SD of normalized mesh 0.030; between-clip SD of the clip mean 0.062; overall value SD ≈ 0.46 | Clip-to-clip differences are tiny compared with the mean face shape that every clip shares |
| Linear probe, sign (train → test) | Normalized mesh: 23.8% test (train 94%); 19 engineered features: 24.6%; hand: 85.7% | A weak face signal exists (30/126 correct vs chance 10%, binomial p ≈ 6 × 10⁻⁶), far below hand |
| Linear probe, **signer ID** (5-fold CV, 29 signers) | Face mesh **79.0%**; engineered 67.5%; hand 7.9%; chance 3.4% | Face features mostly encode **who** is signing |
| Face Transformer with train-standardized input (3 seeds) | Train acc up to 53–56% (from ≤ 16%); test 13.5% / 17.5% / 15.9% | Standardizing fixes part of the optimization problem, but what it learns does not transfer to new signers |

**Conclusion.** The failure has two causes. One is an input-scaling and
optimization problem specific to the raw mesh. The other is more fundamental:
in citation-form isolated signs, the face carries little sign-specific
information beyond identity. Mouthing or brow movement gives a weak signal
(about 24% with a linear probe). In a signer-independent split, the identity
information learned from 33 training signers is useless. The standardized
variant is reported as a diagnostic only; it is not adopted.

## 7. CNN vs Transformer (RQ2) ✅

**CNN pipeline** (`src/models/cnn_baseline.py`, `scripts/train_custom10_cnn.py`):
32 frames sampled uniformly per clip, resized to 224×224 (whole frame, no crop),
then an ImageNet-pretrained **MobileNetV3-Small, frozen** (927k params), giving
576-dim embeddings per frame. These go into the **same Transformer head and
recipe** as the landmark models (252k trainable params). Same split, labels,
seeds, metrics and analysis.

**Unavoidable differences:**
(a) the CNN sees 32 sampled frames; the landmark model sees up to 134;
(b) the embeddings are cached once, so the CNN gets no training-time
augmentation, while the landmark model gets landmark-space augmentation;
(c) the backbone is frozen. Fine-tuning was left out to keep the comparison
CPU-feasible and to limit over-fitting on 185 clips.

### 7.1 Predictive performance (5 seeds)

| Model | Top-1 | Top-5 | Macro-F1 | Train acc (best ckpt) |
|---|---|---|---|---|
| Landmark Transformer (hand) | 0.878 ± 0.011 | 0.994 ± 0.009 | 0.876 ± 0.011 | 1.00 (all seeds) |
| Frozen MobileNetV3-Small + Transformer head | 0.208 ± 0.064 | 0.714 ± 0.126 | 0.176 ± 0.091 | 0.78–0.84 (seed 45: 0.09) |

CNN per seed: .262 / .254 / .198 / **.103** / .222. Seed 45 collapsed. Early
stopping picked epoch 2 (val loss is noisy with 46 clips) and the run never
recovered. It is included in the mean; without it, the mean is 0.234. The
CNN fits the training data (78–84%) but scores 30–37% on val and 20–26% on
test. Like the face, generic ImageNet features of a whole webcam frame
encode the person and the room more than the hand shape. Per-class F1 ranges
from 0.03 (*Really*) to 0.35 (*Go*).

**Investigation of the collapsed seed (added 23 Oct).** In every CNN run, val
loss sits at ≈ 2.30 (= ln 10, chance) for the first 10–16 epochs before it
falls. Seed 42 only leaves the plateau at epoch 17. In seed 45, the lowest val
loss was at epoch 2 (2.295) and it was not beaten within the 15-epoch
patience, so training stopped at epoch 17 with train accuracy just starting to
rise (0.28). The cause is the shared early-stopping rule meeting the CNN head's
slow start on a 46-clip validation set; it is not a bug.

**Post-hoc sensitivity check** (decided from validation-loss behaviour, *not*
from test results; reported separately, the primary result above is unchanged):
the same 5 seeds with patience 30
(`outputs/models/custom10/sensitivity/cnn_mobilenet_v3_small_patience30/`).

| CNN run set | Top-1 per seed (42–46) | Top-1 | Macro-F1 | Top-5 |
|---|---|---|---|---|
| Primary (patience 15) | .262 / .254 / .198 / .103 / .222 | 0.208 ± 0.064 | 0.176 ± 0.091 | 0.714 |
| Sensitivity (patience 30) | .262 / .254 / .262 / .278 / .222 | 0.256 ± 0.021 | 0.237 ± 0.027 | 0.787 |

Seed 45 recovers. The CNN stays about 62 points below the landmark Transformer
either way, so the RQ2 conclusion does not depend on the stopping rule.

### 7.2 Computational cost

Script: `scripts/benchmark_latency.py` → `outputs/custom10/latency/`. Each
pipeline ran in its own process on an otherwise idle machine. CPU: AMD
Family 25 (16 logical cores, 8 torch threads). 30 test clips after 2 warm-up
clips (mean 72 frames). Times are milliseconds per clip, mean (p95).

| Pipeline | Detectors | Params (trainable) | Weights MB | Decode | Features | Model | **End-to-end** | Clips/s | Peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| hand (production model) | hand | 219,691 (219,691) | 0.9 | 67 (108) | 1,198 (2,218) | 2 (3) | **1,267 (2,294)** | 0.79 | 997 |
| hand, as app.py runs it | hand + face (face reported only) | 219,691 | 0.9 | 65 (110) | 1,747 (3,085) | 2 (3) | 1,814 (3,162) | 0.55 | 1,053 |
| face + hand | face, hand | 483,563 | 1.9 | 66 (111) | 1,763 (3,114) | 3 (4) | 1,833 (3,192) | 0.55 | 1,058 |
| face + hand + pose | face, hand, pose | 486,635 | 1.9 | 65 (110) | 2,771 (4,761) | 3 (4) | 2,839 (4,835) | 0.35 | 1,099 |
| CNN | none (pixels) | 1,179,531 (252,523) | 4.6 | 68 (116) | 164 (231) | 2 (2) | **234 (348)** | 4.28 | 1,148 |

**Training cost:** landmark hand model 65–150 s per run on pre-extracted
landmarks (one-off MediaPipe extraction of 363 clips: about 45–60 min). CNN
head 6–15 s per run on cached embeddings (one-off embedding extraction of 357
clips: 83 s; decode 53 ms, preprocessing 82 ms, CNN forward 95 ms per clip).

**Reading.** In the landmark pipelines, more than 94% of the time goes to MediaPipe.
The Transformer itself takes 2–3 ms. Each extra detector adds about 0.55 s (face) or
1.0 s (pose) per clip. The landmark extractor in `src/inference.py` creates its MediaPipe landmarkers
on every request. That cost was measured on 23 Oct: after the first landmarker
in a process (0.77 s, one-off), a HandLandmarker takes ~24 ms to create,
FaceLandmarker ~20 ms and PoseLandmarker ~85 ms. That is 2–5% of the per-clip
time, so detector *inference* (~16 ms per frame for hands), not start-up,
dominates. Landmarkers are deliberately not reused across clips: VIDEO-mode
tracking carries state between frames, so sharing a tracker would make a
prediction depend on the previous upload and diverge from the offline
pipeline. The app warms MediaPipe once at startup (0.18 s), which saved
0.06–0.19 s on the first request in two paired cold-start trials. The CNN pipeline is 5.4× faster end to end
(4.28 vs 0.79 clips/s), but it is 67 points less accurate. Memory is about 1.0–1.15 GB for all
pipelines, dominated by the PyTorch/MediaPipe runtimes rather than the models.

**Verdict for this project:** the landmark Transformer is the only one of
the two that is accurate enough to use. The CNN's speed advantage does not
matter for a record-then-predict prototype that already answers in about 1.3 s.
This verdict holds for a *frozen, whole-frame* CNN. A fine-tuned or
hand-cropped CNN was not tested (GPU access was pending, per the
supervisor notes).

## 8. Prototype (RQ3) 🟡

`app.py` + `templates/index.html`. Workflow: record in the browser
(MediaRecorder, WebM) or upload → validate (extension, non-empty, ≤ 100 MB,
≤ 450 frames) → decode (OpenCV) → MediaPipe → pad + mask → Transformer → top-5
ranked signs. The page then shows the hand/face detection rates, a
per-stage timing table, and the facial-task panel ("not available"; with
`SLR_FACIAL_AFFECT=1`, an experimental FER-2013 affect label, see
`docs/fer2013_results.md`). JSON
API: `POST /api/predict`, `GET /api/health`.

| Criterion | Status | Evidence |
|---|---|---|
| Latency | ✅ measured: 1.27 s mean / 2.29 s p95 (hand-only model), 1.81 s mean as configured (face detection for reporting) | §7.2 |
| Robustness / error handling | ✅ tested: missing file 400, wrong type 415, empty 400, too large 413, undecodable or over-long 422, inference failure 500, model missing 503 | `tests/test_app.py` |
| Privacy | ✅ tested: each upload goes to a fresh OS temp directory, deleted on success *and* on every failure path; history is in memory only; nothing leaves the machine; host 127.0.0.1 | `tests/test_app.py` |
| Concurrency | ✅ tested: predictions are serialized by a lock (Flask's dev server is threaded; the predictor is not thread-safe). The test fails if the lock is removed. | `tests/test_app.py::test_concurrent_requests_are_serialized` |
| Missing landmarks | ✅ tested: a video with no hands returns a prediction plus a "Hand detected in only 0% of frames" warning, not an error | `tests/test_app.py` |
| Score presentation | ✅ shown as "model score" with a note that softmax scores rank the ten signs but are not calibrated probabilities, and that an out-of-vocabulary sign still gets ten scores | `templates/index.html` |
| Security | 🟡 basic: no user-supplied paths, Jinja autoescaping, `nosniff`/`DENY`/`no-referrer`/Permissions-Policy headers. No auth or CSRF (single-user local tool) | `app.py` |
| Accessibility | 🟡 implemented, not user-tested: labelled controls, ARIA live status, `role=alert` errors, focus outlines, keyboard-operable, dark mode, reduced motion | `templates/index.html` |
| Browser recording | 🟡 code done; WebM (VP8) decoding is tested. **Not tested with a real camera here** (no camera in this environment) | `tests/test_app.py::test_webm_recordings_can_be_decoded` |
| Usability with another person | ⏳ not performed; checklist ready | `docs/participant_test_checklist.md` |
| Real-time continuous interpretation | Not implemented, by design (record-then-predict) | — |

## 9. Threats to validity and limitations

- **Small test set:** 126 clips and 13 signers, 122 of them from ASL Citizen. The
  conclusions say almost nothing about WLASL-style studio video (4 test
  clips). Effects of 2–3 points are below what this test set can resolve.
- **Noisy validation:** 46 clips (3 for some words), used for early stopping.
  It caused the collapsed CNN seed and makes best-epoch selection unstable.
- **Labels by a non-signer:** the variant mapping and the 6 exclusions have
  not been confirmed by an ASL-fluent person.
- **Domain:** citation-form isolated signs. No affect, no questions, no sentences.
  Results do not transfer to continuous signing or to how the face is used
  in conversation.
- **Hand coverage:** only 43.8% of frames have a hand. Zero-filled frames are
  part of every hand sequence, so the model relies on masking and padding conventions.
- **Seeds:** 5 seeds measure training variability, not data variability.
  Training-time figures for the sweep were taken while light jobs (tests,
  diagnostics) shared the CPU, so treat them as approximate. The latency
  benchmark ran on an idle machine.
- **CNN fairness:** see the differences in §7. A fine-tuned or hand-cropped CNN could
  narrow the gap, so the CNN result is a lower bound for "pixel CNN".
- **Prototype:** not yet tried by another person or with a real browser
  camera on this machine.

## 10. Completed vs planned

| Item | Status |
|---|---|
| Dataset verification, licence notes, leakage and duplicate audit, detection coverage | ✅ |
| Baseline reproduction (exact) | ✅ |
| 5 modalities × 5 seeds, paired statistics, per-class and confusion analysis | ✅ |
| Face-only failure analysis | ✅ |
| CNN vs Transformer: accuracy, size, training time, latency, throughput, memory | ✅ |
| Prototype: recording, JSON API, error handling, temp-file privacy, timing display | ✅ implemented and tested (automated) |
| Facial affect / question-marker classifiers | ⏳ question marker not implemented; affect: experimental FER-2013 pilot, not validated on signing (`docs/fer2013_results.md`) |
| Test with another person | ⏳ planned (checklist ready; ethics question to the supervisor) |
| Real-camera browser test, accessibility check with a screen reader | ⏳ planned |
| Fine-tuned / hand-cropped CNN (needs GPU) | ⏳ optional |

## 11. Reproducing everything

```bash
python scripts/audit_custom10_dataset.py
python scripts/run_custom10_seeds.py                       # ~1 h on this CPU
python scripts/train_custom10_cnn.py --extract && python scripts/train_custom10_cnn.py
python scripts/train_custom10_cnn.py --patience 30 --output-root outputs/models/custom10/sensitivity/cnn_mobilenet_v3_small_patience30
python scripts/diagnose_face_only.py --retrain-standardized 42 43 44
python scripts/analyze_missing_data.py
python scripts/benchmark_latency.py                        # run on an idle machine
python scripts/analyze_custom10_seeds.py                   # also writes analysis/experiment_summary.json
python -m pytest tests/test_custom10_vocabulary.py tests/test_custom10_pipeline.py tests/test_frame_preprocessing.py tests/test_stats.py tests/test_cnn_baseline.py tests/test_app.py tests/test_data_integrity.py tests/test_reported_metrics.py
```

`outputs/custom10/analysis/experiment_summary.json` lists every group's
configuration, per-seed metrics and artifact paths, plus the sensitivity
check and the other result files. The repository audit (status, bugs found,
fixes) is `docs/repository_audit.md`.

# Capstone 2 Evaluation Report — Ten-Sign ASL Recognition

**Scope:** ten isolated ASL signs (Sorry, What, Really, Okay, Fine, Wow, No,
Stop, Come, Go); open data only (WLASL + ASL Citizen); CPU deployment (a GPU was used only to train the
fine-tuned CNN, for the CPU/GPU training comparison and for the CPU/GPU inference timing).
**Date of runs:** 22 October 2026 (Week 3–4 of the supervisor's plan); fine-tuned CNN, CPU/GPU training comparison
and latency re-measurement 31 October – 2 November 2026 (§7); CPU/GPU inference timing 6 November 2026 (§7.4).
**Status key:** ✅ completed and measured · 🟡 partially done · ⏳ planned, not done.

Every number below was produced by a script in this repository. The script and
its output file are named next to each table, so the figure can be traced and
re-generated. Nothing is estimated or filled in by hand.

---

## 1. Summary of findings

| Research question | Finding | Evidence |
|---|---|---|
| RQ1: does face/pose information improve on hand-only? | **No reliable improvement.** Hand + face averages +2.7 points over hand-only (90.5% vs 87.8%, 5 seeds). The 95% signer-cluster CI [−0.0, +5.7] touches zero and the Holm-adjusted p is 0.18. Adding pose, alone or with face, is slightly worse (not significant). Face alone is at chance (10.3%). The same face + hand recipe trained on a GPU scored 86.3%, below hand-only (88.1% on GPU), so the face's advantage is smaller than the variation from changing the training device. | §5, §7.3 |
| Why does face-only fail? | (1) The face-only Transformer **cannot even fit the training set** (train acc ≤ 16%). Its input differs very little from clip to clip compared with the mean face shape. Standardizing the input raises train acc to about 55% but test only to 13–17%. (2) Face features identify the **signer** (79% vs 3.4% chance), which cannot transfer to unseen test signers. (3) A face signal does exist but is weak: a linear probe reaches 24% (p < 10⁻⁵ vs chance). | §6 |
| RQ2: ImageNet CNN vs landmark Transformer | The landmark Transformer is **much more accurate**: 87.8% ± 1.1 vs 40.5% ± 5.0 for a **fully fine-tuned** MobileNetV3-Small (difference −47 points, CI [−55, −39]) and 20.8% ± 6.4 for the frozen one. Both CNNs had the same tuning budget, stopping rule and seeds as the Transformer. Fine-tuning doubles the CNN's accuracy, but it reaches ≈ 100% train accuracy and transfers poorly to unseen signers. The gap is the same whether the models are trained on CPU or GPU. Both CNNs are **5.4× faster** end to end (259 vs 1,395 ms per clip) because MediaPipe hand tracking dominates the Transformer's latency. | §7 |
| RQ3: is the prototype fast enough for practical use? | Record-then-predict: about 1.4 s per clip for the hand-only sign model alone. The multimodal website (hand-only sign + separate facial expression, shown as a plain pair) answers in **2.6 s per request** on average (0.27 s of it for the expression), and gives exactly the offline pipeline's outputs on all 126 test clips. On an NVIDIA L4 the same pipeline takes 1.6 s per clip, but only when MediaPipe also runs on the GPU (2.05× vs the same machine's CPU); putting just the neural networks on the GPU saves 3%, because MediaPipe dominates. Continuous real-time interpretation is not implemented. In the developer's self-test the expression matched the intended one on 22/43 attempts; it misses sad and surprise and is biased by dim light (§8.3). | §8 |
| Robustness to missing hands | Removing 25% of hand detections barely matters (hand-only 87.8% → 87.1%). At 75% removed, hand-only falls to 56.7%, while face+hand (83.2%) and hand+pose (73.5%) degrade less. Face and pose information buys robustness to missing hands that clean accuracy does not show. Simulated, random drops only. | §5.4 |
| Facial affect / question marker | Question marker **not implemented** (no labelled data). Affect: **experimental FER-2013 pilot added 29 Oct** (test macro-F1 0.754 ± 0.006 on FER-2013, not validated on signing). Since 5 Nov it is the facial-expression half of the multimodal website, paired with the sign as plain text (§8.0). | `docs/fer2013_results.md`, `docs/facial_tasks_feasibility.md` |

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
   as evidence. Holm correction is applied across the 6 comparisons in the
   table (adding the fine-tuned CNN on 1 Nov left every other Holm p unchanged).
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
| Frozen CNN (§7) | −0.670 | [−0.744, −0.592] | < 0.001 | < 0.001 | all < 0.001 |
| Fine-tuned CNN (§7, added 1 Nov) | −0.473 | [−0.548, −0.391] | < 0.001 | < 0.001 | all < 0.001 |

**Interpretation.** Face + hand is the best mean and wins in 4 of 5 seeds,
but no test shows a difference from hand-only at α = 0.05. Adding pose does
not help. With 126 test clips from 13 signers, a 2–3 point effect is near the
detection limit of this design. Showing it reliably would need more test signers.
This matches the earlier WLASL300 finding (`docs/PROJECT_DOCUMENTATION.md` §12.1,
296 classes), where adding face *lowered* accuracy. Across both studies, there is
no evidence that face landmarks help isolated-sign recognition with this
architecture.

**Training-device check (added 1 Nov, §7.3).** The same face + hand recipe trained 5 times on a GPU scores
0.863 ± 0.020, 4.1 points below its CPU-trained runs and below hand-only, whose GPU-trained runs match its CPU runs
(0.881 vs 0.878). Across training runs that difference is weak evidence (Mann-Whitney p = 0.036, 0.107 after Holm),
but it shows that face + hand's +2.7-point advantage is smaller than the variation from training on a different
device. The primary results above are the CPU runs, unchanged.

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

Two ImageNet CNNs are compared with the landmark Transformer:

* **Frozen CNN** (22 Oct; `src/models/cnn_baseline.py`, `scripts/train_custom10_cnn.py`): 32 frames sampled
  uniformly per clip, resized to 224×224 (whole frame, no crop), then an ImageNet-pretrained **MobileNetV3-Small,
  frozen** (927k params), giving 576-dim embeddings per frame. These go into the **same Transformer head and recipe**
  as the landmark models (252k trainable params). The embeddings are cached once, so this model gets no
  training-time augmentation.
* **Fine-tuned CNN** (added 1 Nov; protocol fixed beforehand in `docs/cnn_finetune_protocol.md`): the same
  architecture and frames, but **every backbone weight is trained** (BatchNorm statistics frozen, backbone at 0.1 ×
  the head's learning rate), with clip-consistent crop / brightness / contrast augmentation and temporal cutout.
  Trained on a GPU (NVIDIA L4); test clips never left this machine and were scored once on CPU.

Both use the same split, labels, seeds 42–46, early-stopping rule (validation loss, patience 15, cap 100), metrics
and analysis as the landmark models.

**Differences that remain:** (a) the CNN sees 32 sampled frames; the landmark model sees up to 134; (b) the CNN sees
the whole frame (signer, clothing, room), the landmark model only hand geometry; (c) the fine-tuned CNN's temporal
cutout is about 1.4× stronger than the Transformer's (measured, protocol §5). The comparison is between two
pipelines, not two encodings of the same information.

### 7.1 Predictive performance (5 seeds)

| Model | Top-1 | Top-5 | Macro-F1 | Train acc (best ckpt) | Δ top-1 vs hand Transformer [95% signer-cluster CI] |
|---|---|---|---|---|---|
| Landmark Transformer (hand) | 0.878 ± 0.011 | 0.994 ± 0.009 | 0.876 ± 0.011 | 1.00 (all seeds) | — |
| **Fine-tuned** MobileNetV3-Small + Transformer head | 0.405 ± 0.050 | 0.879 ± 0.009 | 0.391 ± 0.054 | 0.995–1.00 | −0.473 [−0.548, −0.391], Holm p < 0.001 |
| Frozen MobileNetV3-Small + Transformer head | 0.208 ± 0.064 | 0.714 ± 0.126 | 0.176 ± 0.091 | 0.78–0.84 (seed 45: 0.09) | −0.670 [−0.744, −0.592], Holm p < 0.001 |

Source: `scripts/analyze_custom10_seeds.py` → `outputs/custom10/analysis/summary.md`, `comparisons.json`. Both CNN
comparisons are in the same Holm family as the §5.2 comparisons; adding the fine-tuned CNN leaves every §5.2 Holm p
unchanged. McNemar is significant (p < 0.001) on every seed for both CNNs: across seeds, the fine-tuned CNN gets
3–5 clips right that the Transformer misses, and the Transformer gets 54–70 right that it misses.

**Fine-tuning vs freezing** (secondary comparison, outside the Holm family): +0.197 top-1 [+0.148, +0.245], bootstrap
p < 0.001; McNemar per seed p = 0.087, 0.026, < 0.001, < 0.001, < 0.001. Fine-tuning roughly doubles the CNN's
accuracy, but it closes less than a third of the gap to the landmark Transformer.

**Frozen CNN.** Per seed: .262 / .254 / .198 / **.103** / .222. Seed 45 collapsed. Early
stopping picked epoch 2 (val loss is noisy with 46 clips) and the run never
recovered. It is included in the mean; without it, the mean is 0.234. The
CNN fits the training data (78–84%) but scores 30–37% on val and 20–26% on
test. Like the face, generic ImageNet features of a whole webcam frame
encode the person and the room more than the hand shape. Per-class F1 ranges
from 0.03 (*Really*) to 0.35 (*Go*).

*Investigation of the collapsed seed (added 23 Oct).* In every frozen-CNN run, val
loss sits at ≈ 2.30 (= ln 10, chance) for the first 10–16 epochs before it
falls. Seed 42 only leaves the plateau at epoch 17. In seed 45, the lowest val
loss was at epoch 2 (2.295) and it was not beaten within the 15-epoch
patience, so training stopped at epoch 17 with train accuracy just starting to
rise (0.28). The cause is the shared early-stopping rule meeting the CNN head's
slow start on a 46-clip validation set; it is not a bug.

*Post-hoc sensitivity check* (decided from validation-loss behaviour, *not*
from test results; reported separately, the primary result above is unchanged):
the same 5 seeds with patience 30
(`outputs/models/custom10/sensitivity/cnn_mobilenet_v3_small_patience30/`).

| Frozen-CNN run set | Top-1 per seed (42–46) | Top-1 | Macro-F1 | Top-5 |
|---|---|---|---|---|
| Primary (patience 15) | .262 / .254 / .198 / .103 / .222 | 0.208 ± 0.064 | 0.176 ± 0.091 | 0.714 |
| Sensitivity (patience 30) | .262 / .254 / .262 / .278 / .222 | 0.256 ± 0.021 | 0.237 ± 0.027 | 0.787 |

Seed 45 recovers. The frozen CNN stays about 62 points below the landmark Transformer
either way, so the RQ2 conclusion does not depend on the stopping rule.

### 7.2 Fine-tuned CNN: tuning, training behaviour, results (added 1 Nov)

**Tuning budget, identical for both families** (`src/tuning.py`): learning rate {3e-4, 1e-3} × weight decay {1e-4, 1e-3},
5 seeds each, trained with `--skip-test`. Rule fixed in advance: highest mean validation macro-F1; the default
(1e-3, 1e-3) is kept unless beaten by more than 0.01. `scripts/select_custom10_configs.py` →
`outputs/custom10/cnn_finetune/selection.json` (written before any test result existed).

| Configuration (lr, wd) | Transformer (hand) mean val F1 | Fine-tuned CNN mean val F1 |
|---|---|---|
| 1e-3, 1e-3 (default) | **0.966** (selected) | 0.546 |
| 1e-3, 1e-4 | 0.971 (within 0.01 of default) | 0.332 (3 of 5 seeds below 0.31) |
| 3e-4, 1e-3 | 0.949 | **0.562** (selected, > default + 0.01) |
| 3e-4, 1e-4 | 0.955 | 0.520 |

So the hand Transformer's existing runs stay the baseline, and the CNN is reported at lr 3e-4, wd 1e-3.

**Per seed (selected configuration):** test top-1 .341 / .381 / .421 / .405 / .476, macro-F1 .313 / .374 / .404 /
.398 / .464. Best epoch 41 / 37 / 48 / 56 / 68 of 56 / 52 / 63 / 71 / 83 run. Train accuracy at the best checkpoint
is 0.995–1.00, validation 0.48–0.65, test 0.34–0.48: the fine-tuned CNN memorises the 185 training clips and
transfers only partly to unseen signers. Per-class F1 ranges from 0.10 (*Come*) to 0.57 (*Go*, *Wow*); the landmark
Transformer's weakest class is 0.73 (*What*).

**Training behaviour.** Before the grid, one diagnostic run (seed 42, default configuration, 100 epochs without
early stopping, `outputs/custom10/cnn_finetune/diagnostic/`) reached train accuracy ≥ 0.9 at epoch 26, peak
validation accuracy 0.61 at epoch 69, and its lowest validation loss at epoch 93. Validation loss is still slowly
falling when patience 15 stops most grid runs (epochs 52–83), so the shared stopping rule may cut the CNN short.
This is a limitation of the fixed protocol, not something tuned after seeing test results.

**CPU/GPU inference parity.** The same weights give the same predictions on CPU, from the raw videos through the
deployment path, as on the GPU from the pre-decoded frames: 0 of 46 validation predictions differ for every seed,
largest probability difference ≤ 4.2 × 10⁻⁶ (`parity.json` per seed).

### 7.3 Training device: CPU-trained vs GPU-trained (added 1 Nov)

Each model was trained 5 times on the laptop CPU and 5 times on the L4 GPU at its selected configuration, and every
run was scored on CPU on the same test clips. Same-seed runs on different devices are different models (different
random streams and float order), so seeds are not paired; the comparison is of seed-averaged accuracy.
`scripts/analyze_custom10_devices.py` → `outputs/custom10/analysis/device_comparison.md`.

| Model (selected configuration) | CPU-trained top-1 | GPU-trained top-1 | GPU − CPU [95% signer-cluster CI] | Mann-Whitney p, 5 vs 5 seeds (Holm over 3) |
|---|---|---|---|---|
| Hand Transformer (lr 1e-3, wd 1e-3) | 0.878 ± 0.011 | 0.881 ± 0.027 | +0.003 [−0.014, +0.022] | 1.00 (1.00) |
| Face + hand Transformer (same recipe) | 0.905 ± 0.024 | 0.863 ± 0.020 | −0.041 [−0.065, −0.020] | 0.036 (0.107) |
| Fine-tuned CNN (lr 3e-4, wd 1e-3) | 0.417 ± 0.061 | 0.405 ± 0.050 | −0.013 [−0.039, +0.017] | 0.67 (1.00) |

CPU-trained fine-tuned CNN per seed: test top-1 .341 / .421 / .389 / .508 / .429; best epoch 39 / 45 / 54 / 80 / 88 of
54 / 60 / 69 / 95 / 100 run (seed 46 reached the 100-epoch cap); train accuracy 1.00 for every seed. CPU scoring of the
CPU-trained weights matches their own validation predictions (0 of 46 differ per seed).

The signer-cluster bootstrap resamples test signers with the 10 trained models held fixed, so it ignores training
randomness. The Mann-Whitney U on the per-seed accuracies is the test of a device effect *across training runs*
(smallest attainable two-sided p with 5 vs 5: 0.008).

The CPU-trained Transformer runs used here are reruns made in one idle-laptop session for their timings. They
reproduce the original runs exactly (all 10 runs: same best epoch, 0 of 126 test predictions differ).

**Reading.** For the two RQ2 models the training device makes no detectable difference: the hand Transformer
(+0.3 points) and the fine-tuned CNN (−1.3 points) are within their seed-to-seed spread. The RQ2 gap is therefore the
same whichever device each model is trained on (CPU-trained CNN vs CPU-trained Transformer: 0.417 vs 0.878). The face
+ hand Transformer is the exception: its 5 GPU-trained runs score 4.1 points lower than its 5 CPU-trained runs. On
these clips the 10 models differ reliably (CI excludes zero), but across training runs the evidence is weak
(Mann-Whitney p = 0.036, 0.107 after Holm), so this may be chance. Either way, the size of this training-device swing
(4 points) is larger than face + hand's +2.7-point advantage over hand-only in §5. Trained on GPU, face + hand
(0.863) is *below* hand-only (0.881). This supports the §5 conclusion that the face adds no reliable improvement.

### 7.4 Computational cost

Script: `scripts/benchmark_latency.py` → `outputs/custom10/latency/`. All pipelines were re-measured on 1 Nov in one
session on an otherwise idle laptop (on mains power; background apps closed; whole-system load logged). Each pipeline ran in its own
process. CPU: AMD Ryzen 7 5800H (8 cores / 16 logical, 8 torch threads). 30 test clips after 2 warm-up clips (mean
72 frames). Times are milliseconds per clip, mean (p95).

| Pipeline | Detectors | Params (trainable) | Weights MB | Decode | Features | Model | **End-to-end** | Clips/s | Peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| hand (production model) | hand | 219,691 (219,691) | 0.9 | 71 (122) | 1,321 (2,349) | 3 (3) | **1,395 (2,430)** | 0.72 | 995 |
| hand, as app.py runs it | hand + face (face reported only) | 219,691 | 0.9 | 71 (123) | 2,032 (3,572) | 2 (3) | 2,106 (3,658) | 0.47 | 1,049 |
| face + hand | face, hand | 483,563 | 1.9 | 69 (120) | 2,005 (3,305) | 4 (4) | 2,078 (3,385) | 0.48 | 1,008 |
| face + hand + pose | face, hand, pose | 486,635 | 1.9 | 69 (116) | 2,853 (4,768) | 4 (4) | 2,926 (4,846) | 0.34 | 1,098 |
| Frozen CNN | none (pixels) | 1,179,531 (252,523) | 4.6 | 69 (110) | 187 (252) | 2 (2) | **257 (366)** | 3.89 | 1,161 |
| Fine-tuned CNN | none (pixels) | 1,179,531 (1,179,531) | 4.6 | 68 (111) | 189 (263) | 2 (2) | **259 (376)** | 3.86 | 1,153 |

The 22 Oct session measured every pipeline 3–16% faster (hand 1,267 vs 1,395 ms, frozen CNN 234 vs 257 ms). The
1 Nov CPU Transformer training reruns were likewise 4–14% slower than the original runs, which they reproduce
exactly (the exception, hand seed 42, was 21% faster; its original run shared the CPU with other jobs). Absolute CPU
times therefore vary by roughly 10% between sessions on this laptop (1 Nov: Windows "Balanced" power mode; the
22 Oct setting was not recorded). Ratios within a session are stable: the CNN is 5.4× faster than the hand
Transformer in both.

**Training cost** (train + validation per epoch, summed over each run; early stopping, so epochs differ):

| Model | CPU s/epoch | CPU s/run, mean (epochs) | GPU s/epoch | GPU s/run, mean (epochs) | GPU speed-up per epoch |
|---|---|---|---|---|---|
| Hand Transformer | 1.80 | 91 (40–65) | 0.39 | 22 (39–84) | 4.7× |
| Face + hand Transformer | 4.51 | 337 (57–100) | 0.60 | 35 (46–75) | 7.6× |
| Fine-tuned CNN | 110.9 | 8,384 = 2.3 h (54–100) | 5.41 | 352 = 5.9 min (52–83) | 20.5× |
| Frozen CNN (head only, cached embeddings) | — | 6–15 s | — | — | — |

Source: `outputs/custom10/analysis/device_comparison.md`. CPU = the laptop above, 8 torch threads, one idle session
(Transformers 1 Nov afternoon, CNN 1–2 Nov overnight, 11.7 h for its 5 runs; other processes averaged under half of
one core, `idle_runner` load log). GPU = gpu-2c-l4-1g (NVIDIA L4). The sustained CPU rate for the CNN, 111 s/epoch, is
1.7× the 66 s/epoch estimated from a short calibration on 29 Oct. The Transformer's time is the wall-clock of
`src/train.py` `fit` (includes best-checkpoint saves); the CNN's excludes checkpoint writes.

The GPU CNN grid (20 runs) took 1.71 h of compute (≈ RM8.6 at RM5.04/h, excluding set-up and data transfer). One-off
pre-processing is separate: MediaPipe extraction of 363 clips took about 45–60 min; decoding and resizing the CNN's
frames takes 0.10 s per clip.

**Reading.** In the landmark pipelines, more than 94% of the time goes to MediaPipe.
The Transformer itself takes 2–4 ms. Each extra detector adds about 0.7 s (face) or
0.9 s (pose) per clip. The landmark extractor in `src/inference.py` creates its MediaPipe landmarkers
on every request. That cost was measured on 23 Oct: after the first landmarker
in a process (0.77 s, one-off), a HandLandmarker takes ~24 ms to create,
FaceLandmarker ~20 ms and PoseLandmarker ~85 ms. That is 2–5% of the per-clip
time, so detector *inference* (~16 ms per frame for hands), not start-up,
dominates. Landmarkers are deliberately not reused across clips: VIDEO-mode
tracking carries state between frames, so sharing a tracker would make a
prediction depend on the previous upload and diverge from the offline
pipeline. The app warms MediaPipe once at startup (0.18 s), which saved
0.06–0.19 s on the first request in two paired cold-start trials. Fine-tuning does not change the CNN's inference
cost (same architecture: 259 vs 257 ms). Both CNNs are 5.4× faster end to end than the hand Transformer
(3.86 vs 0.72 clips/s), but the fine-tuned CNN is 47 points less accurate. Memory is about 1.0–1.16 GB for all
pipelines, dominated by the PyTorch/MediaPipe runtimes rather than the models.

**Inference on CPU vs GPU (added 6 Nov).** Scripts: `scripts/benchmark_latency.py --split val --device {cpu,cuda}`
on each machine, merged by `scripts/summarize_latency_device.py` → `outputs/custom10/latency_device/summary.md`
(cloud bundle and notebook: `scripts/prepare_latency_gpu_bundle.py`, `notebooks/latency_gpu.ipynb`). The pipeline timed
is the website's: hand-only sign model plus the facial-expression stage (face detection on sampled frames, crop,
FER-2013 ResNet-18). Four set-ups, each timing the same **30 validation clips** after 2 warm-up clips, so per-clip
times are paired; test clips never left the laptop, and latency does not depend on labels. *Laptop CPU* = the laptop
above, re-run on these clips; *Cloud CPU*, *Cloud GPU: models* (sign model and ResNet-18 on the GPU, MediaPipe on the
CPU) and *Cloud GPU: models + MediaPipe* (MediaPipe's GPU delegate as well) all ran in one session on gpu-2c-l4-1g
(4-core AMD EPYC 7R13, NVIDIA L4, Linux). MediaPipe's GPU delegate is not available in the Windows build used for the
app; on the Linux machine a probe confirmed it ran on the L4 (OpenGL ES renderer "NVIDIA L4"), not a software fallback.
Video decoding stays on the CPU in every set-up. Milliseconds per clip, mean (p95):

| Stage (website pipeline) | Laptop CPU | Cloud CPU | Cloud GPU: models | Cloud GPU: models + MediaPipe |
|---|---|---|---|---|
| Video decoding | 77 (162) | 78 (154) | 80 (144) | 79 (145) |
| Hand + face landmarks (MediaPipe) | 2,535 (3,941) | 2,788 (4,461) | 2,789 (4,483) | 1,401 (1,894) |
| Sign model (Transformer) | 2 (3) | 2 (3) | 4 (6) | 3 (3) |
| Facial expression: face detection + crop | 182 (213) | 190 (213) | 182 (195) | 104 (166) |
| Facial expression: ResNet-18 | 67 (78) | 104 (118) | 4 (4) | 4 (4) |
| **End-to-end** | **2,864 (4,277)** | **3,162 (4,891)** | **3,058 (4,796)** | **1,591 (2,191)** |
| Speed-up vs Cloud CPU (median of per-clip ratios) | — | 1 | 1.03× | 2.05× |

Other pipelines, end to end on the same clips: hand-only sign model alone 1,727 (laptop) / 1,897 (cloud CPU) /
1,881 (GPU: models, 1.01×) / 791 ms (GPU: models + MediaPipe, 2.54×); fine-tuned CNN 260 / 225 / 170 ms (1.33×; it
uses no MediaPipe). Moving only the neural networks to the GPU saves about 0.1 s per clip: the ResNet-18 drops from
104 to 4 ms and the Transformer was already 2 ms, but 88–91% of the time is MediaPipe on the CPU. Only running MediaPipe on
the GPU too changes the picture, halving the website's time to 1.6 s per clip (p95 2.2 s). The laptop CPU is about
10% faster than the cloud machine's 4-core CPU, so the GPU set-up is roughly 1.8× faster than the deployed laptop.
Limits: the GPU MediaPipe run was timed only; whether its landmarks, and therefore its predictions, match the CPU's was
not checked. One session per set-up (session-to-session variation on the laptop is about 10%, see above). The laptop
figure for this pipeline (2.86 s on validation clips, idle) differs from the website measurement in §8 (2.57 s on test
clips, machine not idle) because the clips and conditions differ.

**Verdict for this project:** the landmark Transformer is the only one of the models that is accurate enough to use.
Fine-tuning the whole-frame CNN under a matched recipe and tuning budget doubles its accuracy (20.8% → 40.5%) but
leaves it 47 points behind, with near-perfect training accuracy: on 185 training clips from a few signers, a pixel
model learns the signers and rooms rather than the signs, while hand landmarks discard that information by
construction. The CNN's 5.4× speed advantage does not matter for a record-then-predict prototype that already answers
in about 1.4 s. Not tested: a hand-cropped CNN (it would need MediaPipe and lose the speed advantage), denser frame
sampling, other backbones (protocol §10).

## 8. Prototype (RQ3) 🟡

### 8.0 Model roles and data used

- **Intended prototype: multimodal interpretation.** The system is meant to report the sign recognised from the
  hand gestures *together with* the facial expression, so that emotional meaning lost in isolated-sign
  recognition is kept: REALLY with a surprised face and REALLY with a sad face carry different meanings. Facial-expression
  interpretation is therefore a core part of the research objective, which is why the facial-affect pilot
  (`docs/fer2013_results.md`) is within scope.
- **Sign component: the hand-only sign model** (`hand_only_transformer`). It is also the baseline every other model
  is compared against (§5, §7). The face + hand model's gain was not significant (§5.2), so the face is used for the
  expression, not for the sign.
- **Facial-expression component: the FER-2013 ResNet-18** (`docs/fer2013_results.md`). It runs independently of the
  sign model on face crops from the same clip and gives one of happy, angry, sad, surprise, neutral.
- **Combined output: plain pairing** (`src/interpretation.py`), e.g. "REALLY · Facial expression: Surprise". The pair
  is never turned into a contextual word such as "doubtful" or "frustrated": no sign × emotion interpretation table
  has been validated, so such readings are illustrative examples and future work only. A sign below the 0.55
  threshold gives "no sign result" (the expression is still listed in the facial panel). With no face found, the
  pair reads "Facial expression: no face detected".
- **Face-inclusive sign models** (face + hand and the others in §5) answer RQ1: whether face *landmarks* help decide
  *which sign* was made. They output a sign, not an emotion. The face + hand joint Transformer is kept as an
  **experimental comparison**, not as the prototype's model.
- **Implementation status: implemented and tested** (automated route tests, §8.2 consistency check). The
  facial-expression model has **not been validated on signing faces**: FER-2013 is posed photos of non-signers, and
  ASL grammar also moves the face. The website labels it accordingly. `SLR_FACIAL_AFFECT=0` runs the website as
  sign only; offline scripts stay sign-only by default.
- **Data.** WLASL and ASL Citizen are the only data used for training and quantitative evaluation (§2–§7). The
  developer's own recordings are used only while self-testing the website, to check that camera input, detection
  and the displayed results work. They are not a research dataset, are not used for training, and are not
  distributed.

### 8.1 Workflow and criteria

`app.py` + `templates/index.html`. Workflow: record in the browser
(MediaRecorder, WebM) or upload → validate (extension, non-empty, ≤ 100 MB,
≤ 450 frames) → decode (OpenCV) → MediaPipe → pad + mask → Transformer → top-5
ranked signs; then, as a separate stage on the same decoded frames, the
facial-expression model → plain pairing. The page shows the interpretation
first, then the ranked signs, the hand/face detection rates, a per-stage timing
table, and the facial panel (expression scores; question marker "not available").
JSON API: `POST /api/predict` (adds an `interpretation` object), `GET /api/health`
(adds a `configuration` block with checkpoint SHA-256s, label order, threshold and
commit, used by the consistency check).

| Criterion | Status | Evidence |
|---|---|---|
| Latency | ✅ measured (1 Nov, idle machine): 1.40 s mean / 2.43 s p95 (hand-only model), 2.11 s mean with face detection; about 10% slower than the 22 Oct session (1.27 s / 1.81 s), see §7.4. **Multimodal website (5 Nov, 126 test clips through the website, machine not idle):** whole request 2.57 s mean / 2.41 s median / 3.92 s p95, of which the facial-expression stage is 0.27 s. **CPU vs GPU (6 Nov, 30 validation clips):** 3.16 s cloud CPU → 3.06 s with the models on an L4 → 1.59 s with MediaPipe on the GPU too | §7.4, `outputs/custom10/web_parity/summary.json`, `outputs/custom10/latency_device/summary.md` |
| Website = offline pipeline | ✅ tested 5 Nov: all 126 test clips uploaded to the running website; sign, ranked scores, frames, detection rates, accept/reject, facial expression and interpretation identical to the offline pipeline (score difference 0.0) and to the saved evaluation files; configuration hashes match; repeated requests identical (5/5) | §8.2 |
| Multimodal output | ✅ implemented and tested: plain pairing, "no sign result" below 0.55, "no face detected" without a face | `src/interpretation.py`, `tests/test_app.py` |
| Robustness / error handling | ✅ tested: missing file 400, wrong type 415, empty 400, too large 413, undecodable or over-long 422, inference failure 500, model missing 503 | `tests/test_app.py` |
| Privacy | ✅ tested: each upload goes to a fresh OS temp directory, deleted on success *and* on every failure path; history is in memory only; the app sends no video or result anywhere; host 127.0.0.1. 🟡 *Observed 5 Nov:* the MediaPipe library itself logged failed attempts to send its usage telemetry ("clearcut uploader: Failed to send"). What that telemetry contains, and how to switch it off, has not been checked yet | `tests/test_app.py` |
| Concurrency | ✅ tested: predictions are serialized by a lock (Flask's dev server is threaded; the predictor is not thread-safe). The test fails if the lock is removed. | `tests/test_app.py::test_concurrent_requests_are_serialized` |
| Missing landmarks | ✅ tested: a video with no hands returns a prediction plus a "Hand detected in only 0% of frames" warning, not an error | `tests/test_app.py` |
| Rejection threshold | ✅ confirmed at **0.55**: a clip whose top-1 score is below 0.55 is shown as "no sign result" and the user is asked to record again. Rescored from the saved test predictions (126 clips, no re-run): hand-only rejects 10 (8 wrong, 2 correct), accuracy on accepted clips 86.5% → 92.2%; face + hand rejects 5 (3 wrong, 2 correct), 88.9% → 90.9%. Confident errors are not caught. | `app.py` (`MIN_CONFIDENCE`), `outputs/models/custom10/{hand_only,face_hand_joint}_transformer/pipeline_eval_test.csv` |
| Score presentation | ✅ shown as "model score" with a note that softmax scores rank the ten signs but are not calibrated probabilities, and that an out-of-vocabulary sign still gets ten scores | `templates/index.html` |
| Security | 🟡 basic: no user-supplied paths, Jinja autoescaping, `nosniff`/`DENY`/`no-referrer`/Permissions-Policy headers. No auth or CSRF (single-user local tool) | `app.py` |
| Accessibility | 🟡 implemented, not user-tested: labelled controls, ARIA live status, `role=alert` errors, focus outlines, keyboard-operable, dark mode, reduced motion | `templates/index.html` |
| Browser recording | 🟡 code done; WebM (VP8) decoding is tested. **Not tested with a real camera here** (no camera in this environment) | `tests/test_app.py::test_webm_recordings_can_be_decoded` |
| Website self-test (developer's own recordings; functional check, not a dataset) | 🟡 150 recorded clips run through the website (§8.3); functional tests with the browser camera still to do | §8.3 |
| Real-time continuous interpretation | Not implemented, by design (record-then-predict) | — |

### 8.2 Website consistency check (5 Nov)

The website and the offline pipeline share the same code (`SignPredictor`, the FER-2013 `AffectPredictor`,
`src/interpretation.py`), so the check targets the web route itself: upload, temporary directory, validation,
loaded configuration, threshold and JSON response. `scripts/check_web_parity.py` uploads each of the 126 test clips
to the running website (`POST /api/predict`, the same function as the page's `/predict`). It then runs the offline
pipeline on the same file and compares every field.

| Check | Result |
|---|---|
| Configuration (`/api/health` vs files on disk): sign checkpoint SHA-256, mode `hand`, label order, sequence length 134, expression checkpoint SHA-256, threshold 0.55 | 8/8 match |
| Top-1 sign, ranked labels, frames, hand/face detection rates, accept/reject | 126/126 identical |
| Sign scores, facial-expression scores | maximum difference 0.0 |
| Facial expression, combined interpretation | 126/126 identical |
| Against the saved offline files (`pipeline_eval_test.csv`, `affect_on_signer_test_clips.csv`) | 126/126 |
| Same clip posted twice | 5/5 identical |

On these clips the website gives 86.5% raw top-1, rejects 10 clips at 0.55, and is 92.2% correct on the 116 it
accepts, which is the offline figure. Evidence: `outputs/custom10/web_parity/{parity.csv,summary.json}`. Not covered
by the script: recording in the browser (WebM decoding is covered by a unit test) and how the page looks. Those are
part of the self-test.

### 8.3 Website self-test (developer, exploratory)

The developer recorded 150 attempts of the ten signs: normal set-up (N, 50), 45° side angle (SA, 30), dim light (DL,
30), busy background (BB, 30) and a final re-check (R, 10). Each clip was uploaded to the website. These are the
developer's own posed recordings from one non-fluent signer. They check that the website behaves sensibly; they are
not a dataset and do not measure model accuracy. All attempts are counted as valid (they have not yet been reviewed
for performance mistakes).

| Condition | n | Sign raw top-1 (Wilson 95%) | Accepted correct / wrong / rejected (0.55) |
|---|---|---|---|
| N | 50 | 78.0% (64.8–87.2) | 34 / 8 / 8 |
| SA | 30 | 53.3% (36.1–69.8) | 16 / 9 / 5 |
| DL | 30 | 63.3% (45.5–78.1) | 19 / 9 / 2 |
| BB | 30 | 66.7% (48.8–80.8) | 18 / 8 / 4 |
| R | 10 | 60.0% (31.3–83.2) | 6 / 3 / 1 |

Experimental comparison (face + hand sign model, same clips, offline): 78.0 / 53.3 / 80.0 / 73.3 / 60.0%. With one
signer and overlapping intervals, this is not evidence that the face helps the sign.

**Facial expression.** In the N condition 43 attempts were performed with an intended expression. The website's
expression matched it on **22/43 (51.2%, Wilson 36.8–65.4%)**. By intended expression:

| Intended | Matched | Website said instead |
|---|---|---|
| Happy | 8/10 | neutral 2 |
| Neutral | 10/11 | angry 1 |
| Angry | 4/9 | neutral 5 |
| Sad | 0/6 | neutral 3, angry 3 |
| Surprise | 0/7 | neutral 6, angry 1 |

Lighting changes the output strongly. Dim-light clips were labelled "sad" 29 times out of 30, and busy-background
clips "sad" 17 times out of 30. No expression was specified for those attempts, so they can't be scored, but a
near-uniform "sad" under dim light points to a lighting effect (the normal-light clips gave "sad" 0 times out of 50).
So the expression output works for clear happy and neutral faces in good light, misses sad and surprise, and
appears to be biased by lighting. This fits a FER-2013
model that has not been validated on signing (§8.0, `docs/fer2013_results.md` §8).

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
  benchmark and the §7.4 training-cost figures come from idle-machine sessions;
  even so, absolute CPU times differed by about 10% between sessions.
- **Training device:** GPU-trained replicates matched the CPU runs for hand-only and the fine-tuned CNN,
  but face + hand scored 4.1 points lower on GPU (§7.3). Differences of a few points between landmark models
  are within training-run variation.
- **GPU inference:** timed on validation clips in one session per set-up; MediaPipe's GPU delegate (Linux only)
  was timed but its outputs were not compared with the CPU's (§7.4). The deployed app runs on the CPU.
- **CNN fairness:** see the differences in §7. The fine-tuned CNN had the same tuning budget and
  stopping rule as the Transformer, but it sees the whole frame at 32 frames per clip. A hand-cropped CNN,
  denser sampling or another backbone could narrow the gap. Patience 15 may also stop the CNN early: a
  100-epoch diagnostic run's validation loss was still falling at epoch 93 (§7.2).
- **Prototype:** testing is limited to the developer's own self-test of the
  website (real camera, in progress). Single-signer results are functional
  checks, not a measure of model accuracy.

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
| Website self-test (developer only) | 🟡 150 clips run through the website (§8.3); browser-camera functional tests still to do |
| Multimodal website output (hand-only sign + facial expression, plain pairing) | ✅ implemented and tested (§8.0, §8.2) |
| Website = offline pipeline consistency check (126 clips) | ✅ passed (§8.2) |
| Real-camera browser test, accessibility check with a screen reader | ⏳ planned |
| Fine-tuned CNN: matched tuning grid, 5 seeds, CPU scoring, CPU/GPU parity (GPU-trained) | ✅ (§7.2) |
| CPU-trained vs GPU-trained runs (hand, face + hand, fine-tuned CNN); idle-machine training cost and latency | ✅ (§7.3, §7.4) |
| CPU vs GPU inference time per pipeline stage (decoding, landmarks, sign model, facial expression) | ✅ timing (§7.4); GPU-MediaPipe output equivalence not checked |
| Hand-cropped CNN | ⏳ not done (protocol §10) |

## 11. Reproducing everything

```bash
python scripts/audit_custom10_dataset.py
python scripts/run_custom10_seeds.py                       # ~1 h on this CPU
python scripts/train_custom10_cnn.py --extract && python scripts/train_custom10_cnn.py
python scripts/train_custom10_cnn.py --patience 30 --output-root outputs/models/custom10/sensitivity/cnn_mobilenet_v3_small_patience30
python scripts/diagnose_face_only.py --retrain-standardized 42 43 44
python scripts/analyze_missing_data.py
# fine-tuned CNN and CPU/GPU training comparison: full sequence in docs/cnn_finetune_protocol.md §11
python scripts/train_custom10_cnn_finetune.py --device cpu --lrs 3e-4 --wds 1e-3   # CPU-trained CNN, ~12 h on this laptop
python scripts/evaluate_custom10_cnn_finetune.py --source cpu
python scripts/run_custom10_grid.py --modes hand face_hand --lrs 1e-3 --wds 1e-3 --root outputs/models/custom10/device_runs/cpu
python scripts/run_custom10_grid.py --modes hand face_hand --lrs 1e-3 --wds 1e-3 --root outputs/models/custom10/device_runs/cpu --score-only
python scripts/benchmark_latency.py                        # run on an idle machine
python scripts/analyze_custom10_seeds.py                   # also writes analysis/experiment_summary.json
python scripts/analyze_custom10_devices.py                 # CPU vs GPU training -> analysis/device_comparison.md
# CPU vs GPU inference: laptop run, then notebooks/latency_gpu.ipynb on the GPU machine (bundle below), then merge
python scripts/benchmark_latency.py --pipelines app hand cnn_finetuned --split val --out-dir outputs/custom10/latency_device/laptop_cpu
python scripts/prepare_latency_gpu_bundle.py               # -> latency_device/upload/ (validation clips only)
python scripts/summarize_latency_device.py                 # -> latency_device/summary.md + dashboard_inference.json
python -m pytest tests/test_custom10_vocabulary.py tests/test_custom10_pipeline.py tests/test_frame_preprocessing.py tests/test_stats.py tests/test_cnn_baseline.py tests/test_app.py tests/test_data_integrity.py tests/test_reported_metrics.py
```

`outputs/custom10/analysis/experiment_summary.json` lists every group's
configuration, per-seed metrics and artifact paths, plus the sensitivity
check and the other result files. The repository audit (status, bugs found,
fixes) is summarised in `docs/PROJECT_DOCUMENTATION.md` §12.4.

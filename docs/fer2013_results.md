# FER-2013 Facial-Affect Pilot: Results

Status: **experimental, not validated on signing.** Completed 29 October 2026.
This is the affect-only stretch goal from `docs/facial_tasks_feasibility.md` §6.
It reverses the 22 October "feasibility only" decision for affect. Question
marking is unchanged: not implemented.

## 1. Summary

- Two recipes were trained on five FER-2013 classes (angry, happy, neutral,
  sad, surprise), 3 seeds each, on an NVIDIA L4 GPU.
- The model was selected on validation macro-F1 only. That choice was saved
  (`outputs/fer2013/selection.json`) before the test split was evaluated,
  once.

| Recipe | Parameters | Val macro-F1 (mean ± SD) | **Test macro-F1** | Test accuracy | CPU latency / face |
|---|---|---|---|---|---|
| Small CNN @48×48, from scratch | 1.17 M | 0.720 ± 0.018 | 0.737 ± 0.016 | 0.745 ± 0.015 | 2.4 ms |
| **ResNet-18 @112×112, ImageNet-pretrained (selected)** | 11.2 M | **0.747 ± 0.001** | **0.754 ± 0.006** | **0.763 ± 0.006** | 9.9 ms |

- **Selected model:** ResNet-18. The deployed checkpoint is seed 44, the best
  validation seed. Its test macro-F1 is 0.761 and its accuracy 0.769 (Wilson
  95% CI 0.754–0.784, n = 3,006).
- **The gap between the recipes is small.** Small-CNN seeds 42 and 43 (0.745,
  0.746) are about as good as ResNet-18 seed 42 (0.749). Most of the mean gap
  comes from small-CNN seed 44, which early stopping ended at epoch 21. The
  pretrained model's real advantage is **consistency across seeds**, not a
  clearly higher score.
- **These numbers say nothing about signers.** FER-2013 consists of posed and
  web photos of non-signers. On the 126 sign-test clips the model's affect
  output has no ground truth. It mostly follows the *person*: 79% of clips
  get their signer's usual label (§7).
- **The sign prediction is unaffected.** With the stage on, all 126 test
  clips give identical sign outputs.
- **Not comparable with published FER-2013 results.** Those use 7 classes
  and don't remove duplicates.

## 2. Decisions (approved 29 Oct 2026)

| # | Decision |
|---|---|
| D1 | Run an affect classifier pilot on FER-2013 |
| D2 | Keep 5 classes: angry, happy, neutral, sad, surprise. Exclude Fear and Disgust (not remapped) |
| D3 | Train on an online GPU (Jupyter, no shell) |
| D4 | Pretrained model: ImageNet ResNet-18 at 112×112; baseline: small CNN at 48×48 |
| D5 | Never change the test split; remove duplicate copies from train/val |
| D6 | Select on validation, save the choice, then evaluate both models on test in one pass |
| D7 | App: off by default (`SLR_FACIAL_AFFECT=1` turns it on), labelled experimental. **Changed 5 Nov 2026:** the website is the multimodal prototype, so the stage is on by default there (`SLR_FACIAL_AFFECT=0` turns it off) and its label is paired with the sign (§7). Offline scripts stay off by default. |

**Label deviation from the project brief.** The brief's affect classes are
happy, angry, sad, fear and disgust. The pilot keeps 3 of these and adds
neutral and surprise:

- **Disgust is dropped:** too few images (436 train / 55 test).
- **Fear is dropped:** the reason is relevance to signing, not difficulty.
  It is the class FER-2013 models confuse most, but it was left out by
  decision before training.
- **Neutral is added:** most signer faces are neutral.
- **Surprise is added, with a known risk:** the brow raise of a yes/no
  question looks like it.

The label set was fixed before training (`src/fer_labels.py`) and every
checkpoint stores it. The model can't output Fear or Disgust, so faces
showing them are forced into one of the five classes (§6.5).

## 3. Data

**Source and licence.** FER-2013 comes from the ICML 2013 workshop
"Challenges in Representation Learning: Facial Expression Recognition
Challenge" on Kaggle (Goodfellow et al., 2013). The images were collected by
web image search.
- **Terms:** they are those of the Kaggle competition. Redistribution terms
  are unclear, so nothing derived from the pixels is committed.
- **Not committed (git-ignored):** the image arrays and the upload bundle
  (`outputs/fer2013/data/`, `outputs/fer2013/upload/`).
- **Committed:** the manifest, which holds paths, labels and SHA-256 hashes
  only.
- **TODO for the author:** record the page this copy was downloaded from and
  the date.
- **Upload:** the copy sent to the GPU host contained train and val only. It
  should be deleted there once the results download is verified (notebook
  cell 11).

**Splits.**
- The local copy has `train/val/test` folders of 28,709 / 3,589 / 3,589
  images.
- These are exactly the sizes of the original `Usage` splits (Training /
  PublicTest / PrivateTest). The per-class counts are consistent with them too.
- Without the original `fer2013.csv` this can't be proven image by image, so
  it is reported as "consistent with".

**Audit** (`scripts/audit_fer2013.py`, `outputs/fer2013/audit_report.json`):

| Check | Result |
|---|---|
| Readable, 48×48, greyscale (`L`) | all 35,887 |
| Groups of pixel-identical images | 1,516 groups / 3,369 images. 557 groups span splits, 57 have conflicting classes, 16 are within test. No group differs only in file bytes |
| Near-duplicates across splits (equal difference hash, different pixels) | 199 images, reported only (`near_duplicates.csv`) |
| Blank images (pixel SD < 2) | 13 (12 in train, 1 in val), 12 of them one identical image under 5 different labels |

**Duplicate policy (D5)** (`src/fer2013_data.py`). Duplicates are found on
decoded pixels:
- Test is never changed.
- Copies of a test image in train or val are removed. So are copies of a val
  image in train.
- Within train (or val): one copy is kept if all copies share a class; all
  are removed if their classes disagree.

| Removed | Train | Val |
|---|---|---|
| Copy of a test image | 301 | 43 |
| Copy of a val image | 246 | — |
| Within-split copy, same class | 813 | 16 |
| Within-split copy, conflicting classes | 51 | 1 |

**Kept** (5 classes): train **22,765**, val **2,977**, test **3,006**
(unchanged).
- Train Surprise falls from 3,171 to 2,460 because 1,066 of those images are
  exact copies, mostly pairs within Surprise. No distinct image is lost, and
  class weights make up for the smaller count.

| Kept | angry | happy | neutral | sad | surprise |
|---|---|---|---|---|---|
| train | 3,776 | 7,030 | 4,822 | 4,677 | 2,460 |
| val | 458 | 889 | 599 | 649 | 382 |
| test | 491 | 879 | 626 | 594 | 416 |

**Face detection sample.** MediaPipe FaceLandmarker (IMAGE mode) found a face
mesh in 90.8% of a stratified sample of 500 training images at native 48×48,
and in 88.2% at 4× upscale. This was measurement only: FER-2013 images are
used as already face-cropped, and nothing was re-cropped. It shows that the
landmark/blendshape route from the feasibility doc §5 would also be possible
on this dataset.

## 4. Method

- **Input.** Each 48×48 greyscale image is scaled to [0, 1].
  - Small CNN: normalised (x − 0.5)/0.5.
  - ResNet-18: bilinear upsampling to 112×112, grey copied into 3 channels,
    ImageNet normalisation.
  - Fixed constants are used rather than training-set statistics.
- **Models** (`src/fer_affect.py`).
  - Small CNN: four VGG-style blocks (32/64/128/256 channels), global average
    pooling, dropout 0.3.
  - ResNet-18: torchvision ImageNet weights (`resnet18-f37072fd.pth`), all
    layers fine-tuned, new 5-way head.
  - The two recipes differ in input size **and** pretraining. So this is a
    comparison of two practical recipes, not an ablation of pretraining.
- **Augmentation.** Applied per image, at 48×48, training only:
  - horizontal flip, p = 0.5
  - rotation ±10°
  - scale 0.9–1.1
  - brightness ×0.8–1.2 and contrast ×0.8–1.2
  - no vertical flips.
- **Training** (`scripts/train_fer2013.py`; one fixed recipe, nothing tuned):
  - cross-entropy with inverse-frequency class weights from train only
    (angry 1.21, happy 0.65, neutral 0.94, sad 0.97, surprise 1.85)
  - AdamW: learning rate 1e-3 (CNN) / 3e-4 (ResNet), weight decay 0.01
  - batch size 128, cosine decay over at most 40 epochs
  - early stopping on validation macro-F1 with patience 8
  - seeds 42, 43, 44; cuDNN deterministic mode.
- **Hardware.** NVIDIA L4 (24 GB), torch 2.14.1 / CUDA 12.9, on a
  Jupyter-only host (`outputs/fer2013/gpu/env.json`). Training took 1.0–1.8
  min per small-CNN run and 5.1–5.5 min per ResNet-18 run.
- **Provenance.** The bundle that ran on the GPU recorded commit `36c99f5`
  plus uncommitted changes, because it was built just before the pilot code
  was committed. Every bundled code file (`scripts/train_fer2013.py`,
  `src/fer_affect.py`, `src/fer_labels.py`, `src/__init__.py`) is byte for
  byte identical to commit `24309de` (SHA-256 in
  `outputs/fer2013/gpu/bundle.json`).

**Leakage safeguards.**
1. The test split never left the local machine. The GPU bundle contains
   train and val only, and the training script refuses any data file that
   contains test.
2. Duplicates across splits were removed as in §3.
3. Only ImageNet weights were used, never a FER-pretrained checkpoint.
4. Class weights come from train only. Normalisation uses fixed constants.
5. Validation (PublicTest) was used for early stopping and selection. Its
   numbers are therefore optimistic; test is the only unbiased figure.
6. `selection.json` was written before any test result. The test stage
   refuses to run without it, and refuses a second run.

## 5. Checks

- **CPU vs GPU.** Re-evaluating every checkpoint on the local CPU
  (torch 2.13.0) reproduces the GPU validation results within tolerance
  (`val_parity.json`). Macro-F1 differs by at most 0.0004, and predictions
  agree on at least 99.90% of the 2,977 images (at most 3 differ).
- **Tests.** `tests/test_fer2013.py` covers:
  - the label mapping and duplicate policy
  - preprocessing shapes and seeded augmentation
  - metrics against scikit-learn and class weights
  - refusal of a data file containing test
  - an interrupted run resuming to exactly the same result
  - the face crop and the experimental affect entry.

  `tests/test_app.py` covers the app panel with the stage off and on.

## 6. Results

### 6.1 Per seed

| Recipe | Seed | Val macro-F1 | Best / run epochs | Test macro-F1 | Test accuracy (Wilson 95% CI) |
|---|---|---|---|---|---|
| small CNN | 42 | 0.726 | 40 / 40 | 0.745 | 0.754 (0.738–0.769) |
| small CNN | 43 | 0.734 | 26 / 34 | 0.746 | 0.754 (0.738–0.769) |
| small CNN | 44 | 0.700 | 13 / 21 | 0.719 | 0.729 (0.712–0.744) |
| ResNet-18 | 42 | 0.746 | 29 / 37 | 0.749 | 0.757 (0.742–0.772) |
| ResNet-18 | 43 | 0.747 | 30 / 38 | 0.753 | 0.762 (0.746–0.776) |
| **ResNet-18** | **44** | **0.748** | 33 / 40 | **0.761** | **0.769 (0.754–0.784)** |

- **Small CNN.** Its validation curve is noisy. Seed 44 stopped at epoch 21,
  while seed 42 was still improving at epoch 40. Within the fixed recipe it is
  under-trained. The recipe was not changed after seeing this.
- **ResNet-18.** It fits train almost perfectly (99.5% training accuracy)
  while validation levels off at about 0.745. It overfits, but early stopping
  keeps the best epoch.
- **Test vs validation.** Test scores are slightly higher than validation for
  every run. PrivateTest seems slightly easier than PublicTest, and it shows
  no sign of overfitting to validation.

### 6.2 Per-class test recall (mean ± SD over 3 seeds)

| Recipe | angry | happy | neutral | sad | surprise |
|---|---|---|---|---|---|
| small CNN | 0.654 ± 0.023 | 0.863 ± 0.010 | 0.688 ± 0.115 | 0.634 ± 0.029 | 0.849 ± 0.006 |
| ResNet-18 | 0.689 ± 0.007 | 0.884 ± 0.004 | 0.731 ± 0.022 | 0.608 ± 0.006 | 0.863 ± 0.011 |

### 6.3 Confusion matrix, deployed model (ResNet-18 seed 44, test; rows = true)

| true \ predicted | angry | happy | neutral | sad | surprise |
|---|---|---|---|---|---|
| angry (491) | **337** | 16 | 53 | 68 | 17 |
| happy (879) | 24 | **778** | 37 | 22 | 18 |
| neutral (626) | 26 | 28 | **472** | 86 | 14 |
| sad (594) | 67 | 16 | 130 | **365** | 16 |
| surprise (416) | 12 | 18 | 11 | 15 | **360** |

- **Sad is the weakest class.** 22% of sad faces are called neutral and 11%
  angry. Neutral and sad are the main confusion in both directions.
- **Happy and surprise are recognised best.**
- Per-seed matrices: `outputs/fer2013/runs/<arch>/seed<k>/test_confusion_matrix.csv`.
  Sums over seeds: `outputs/fer2013/test_confusion_matrix_<arch>_sum.csv`.

### 6.4 Cost

| | Small CNN | ResNet-18 |
|---|---|---|
| Parameters | 1,173,925 | 11,179,077 |
| Checkpoint | 4.7 MB | 44.8 MB |
| GPU training time per run (L4) | 1.0–1.8 min | 5.1–5.5 min |
| Local CPU, one face crop, batch 1 (median / p95) | 2.4 / 3.0 ms | 9.9 / 10.8 ms |

### 6.5 Excluded classes (closed-set behaviour)

This is what the deployed model predicts for test images of the two
excluded classes (`excluded_class_probe.json`):

| Source class | n | angry | happy | neutral | sad | surprise |
|---|---|---|---|---|---|---|
| Disgust | 55 | 69% | 4% | 5% | 16% | 5% |
| Fear | 528 | 24% | 5% | 14% | 35% | 22% |

A disgusted face is reported as angry, and a fearful face is spread over sad,
angry and surprise. Any of its outputs can therefore be a forced choice.

## 7. Prototype integration (F5)

**How it works** (`src/facial_affect.py`). Since 5 Nov 2026 the stage is on by
default in the website (`config.WEBSITE_FACIAL_AFFECT_ENABLED`) and off by default
for `SignPredictor` elsewhere (`config.FACIAL_AFFECT_ENABLED`); `SLR_FACIAL_AFFECT=0/1`
sets both. The website pairs its label with the sign as plain text
(`src/interpretation.py`, "REALLY · Facial expression: Surprise"), never as a
contextual meaning. When it runs, it:
- loads the checkpoint named in `selection.json`, after verifying its SHA-256;
- runs **after** the sign prediction, with its own FaceLandmarker (IMAGE mode);
- samples up to 16 frames uniformly from the clip;
- crops a square around the face-mesh bounding box (1.2× the larger side),
  converts it to greyscale 48×48 and runs the model;
- averages the probabilities over the frames where a face was found.

The output goes only into the `affect` entry of `facial_analysis`:
`status: experimental`, `validated: false`, plus the label, scores and frame
counts. The sign model never sees it. Its time is reported separately
(`facial_affect_seconds`) and is not part of the sign pipeline total.

**The crop margin was not tuned.** It was set by eye so the crops resemble
FER-2013 framing. Tuning it would need labelled signer faces, and none exist.

**Off = unchanged.** With the stage off, the rendered page and
`/api/health` are byte-identical to before the change. The template was
diffed before and after; the affect entry stays `not_available`.

**On = sign outputs unchanged** (`scripts/check_facial_affect_isolation.py`,
`outputs/fer2013/affect_isolation_check.json`). All 126 sign-test clips
(13 unseen signers) were run with the stage off and on:
- The full ranked sign output (labels and scores) is identical on **126/126**
  clips.
- All 126 match the saved `pipeline_eval_test.csv` of the deployed model
  (top-1 86.5%).
- The question-marker entry is unchanged.
- Cost: the stage adds a median **0.24 s** per clip, on top of a median sign
  pipeline time of 1.87 s.
- A face was found in every sampled frame.

**What it says about signers (descriptive only, no ground truth).** The
clips have no affect labels. The signers were prompted to sign single words,
so most faces should be neutral.

| Label given | neutral | angry | sad | happy | surprise |
|---|---|---|---|---|---|
| Share of the 126 clips | 57% | 25% | 14% | 4% | 0% |

- **Confident:** 43 clips get a top score above 0.9. Example: a SORRY clip
  is called *angry* at 99.5%.
- **Follows the person, not the sign.** Every sign gets neutral on 50–80% of
  its clips, so the label barely depends on the sign. But it depends strongly
  on the signer:
  - 79% of clips get their signer's usual label, against 57% if every clip
    were called "neutral".
  - Signer P15 is *angry* on 10/10 clips, P9 *angry* on 10/12, P48 *sad* on
    9/10. P35 and P47 are *neutral* on every clip.
  - This fits the feasibility doc's warning: on signer clips the model reads
    a person's resting face, lighting and camera more than any expression.
- **Surprise was never predicted.** On these citation-form single signs the
  feared question-brow confusion did not show up as surprise. WHAT (a
  wh-word) does get the highest share of *angry* (36%), which fits the
  wh-question brow furrow. With 14 clips this is only suggestive.

**Conclusion for the prototype.** The affect output is a demonstration of an
integrated, isolated component. It is not evidence about signers' emotions,
and the app says so next to the label.

## 8. Limitations

- **No signer-domain evaluation.** FER-2013 contains non-signers in posed or
  web photos at 48×48. The pilot shows the classifier works on FER-2013 and
  nothing more.
- **Grammar vs emotion.** ASL non-manual markers use the face. A yes/no
  question's brow raise resembles surprise, and a wh-question furrow resembles
  anger. A label on a signing face can't be read as the signer's emotion.
- **Identity, not expression, on signer clips.** On the sign-test clips the
  label mostly follows the signer (§7). Even a model that works on FER-2013
  can't be trusted to read emotion from these faces.
- **Closed set.** There are 5 classes and no "other"; Fear and Disgust are
  forced into them (§6.5).
- **Label noise.** FER-2013 labels are single annotations with known noise.
  Conflicting duplicates were removed, but other noise remains.
- **Weak comparison.** It is a comparison of two recipes over 3 seeds with no
  significance testing. The recipes differ in input size and pretraining. The
  small CNN's early stopping on a noisy curve under-trains some seeds.
- **Not comparable with the literature.** These are 5 classes after
  de-duplication.
- **Licence.** FER-2013's terms are those of the Kaggle competition. The
  source page and download date still have to be recorded.

## 9. Reproduction

```
set FER2013_ROOT=<path to "FER-2013 Dataset">                 (PowerShell: $env:FER2013_ROOT = "...")
python scripts/audit_fer2013.py                               # F1/F2: manifest, inventory, duplicates
python scripts/prepare_fer2013.py                             # F3: npz files, face-detection sample, upload bundle
# F4b: upload outputs/fer2013/upload/* to a GPU notebook host and run notebooks/fer2013_gpu.ipynb
#      (or locally on CPU: python scripts/train_fer2013.py --arch resnet18 --data outputs/fer2013/data/fer5_48_trainval.npz ...)
# unpack fer2013_runs.zip into outputs/fer2013/
python scripts/evaluate_fer2013.py val                        # CPU parity + latency
python scripts/evaluate_fer2013.py select                     # validation-only selection
python scripts/evaluate_fer2013.py test                       # test, once
python scripts/check_facial_affect_isolation.py               # F5: sign outputs unchanged with the stage on
python app.py                                               # multimodal website (expression on by default; SLR_FACIAL_AFFECT=0 for sign only)
```

## 10. Files

| Path | Content |
|---|---|
| `src/fer_labels.py` | The authoritative 5-class label set and folder mapping |
| `src/fer2013_data.py` | Pixel hashing and duplicate policy |
| `src/fer_affect.py` | Models, preprocessing, augmentation, metrics |
| `src/facial_affect.py` | Experimental affect stage for sign clips |
| `scripts/{audit,prepare,train,evaluate}_fer2013.py`, `scripts/check_facial_affect_isolation.py` | Pipeline steps F1–F5 |
| `notebooks/fer2013_gpu.ipynb` | GPU notebook (probe, upload checks, training, packaging) |
| `outputs/fer2013/` | `manifest.csv`, `inventory.csv`, `audit_report.json`, duplicate reports, `face_detection_sample.*`, `selection.json`, `val_parity.json`, `latency_cpu.json`, `test_summary.json`, `excluded_class_probe.json`, `affect_isolation_check.json`, `affect_on_signer_test_clips.csv`; `runs/<arch>/seed<k>/` metrics, histories, predictions and confusion matrices (checkpoints git-ignored); `gpu/env.json`, `gpu/bundle.json` |

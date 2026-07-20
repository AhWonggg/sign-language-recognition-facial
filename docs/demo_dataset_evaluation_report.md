# Demo Dataset Evaluation Report

Milestone 7 deployment validation using a hand-recorded, real-world demonstration
dataset — separate from WLASL300 in every respect (source, purpose, and file
tree) and used only to sanity-check the deployed pipeline, not to train or
tune it.

## 1. Dataset Description

- **Source**: a local folder of self-recorded demo videos outside this repo
  (the source folder name was misspelled on disk — "Datatset", not
  "Dataset" — matched here since it's the only such folder and its
  20-video, 10-word, 2-condition contents match the brief exactly).
- **Copied into**: `data/raw/demo_dataset/<Word>/<original_filename>.mp4`
  (copied, not moved — the source directory outside the repo remains the only
  original). Original filenames were preserved unchanged.
- **Size**: 20 videos, 10 words, 2 recordings per word (one baseline
  "normal" condition, one environmental/camera variant).
- **Words**: eat, family, improve, like, meet, more, want, white, work, yes —
  all 10 are in-vocabulary for the WLASL300-trained model, but none of these
  specific recordings were seen during training (different signer/camera/room
  from WLASL300's source clips).
- **Format**: all clips 1280x720; 60 fps except `Like_Dim_front_normal.mp4`
  (30 fps); durations 0.8–2.8s.
- **Filename convention**: `<WordMeaning>_<Lighting>_<CameraAngle>_<HandPosition>.mp4`.
- **Inventory**: [`data/metadata/demo_dataset_manifest.csv`](../data/metadata/demo_dataset_manifest.csv)
  (per-video metadata + validation status),
  [`data/metadata/demo_dataset_summary.csv`](../data/metadata/demo_dataset_summary.csv)
  (per-word condition coverage — confirms every word has both a baseline and a
  variant recording).

### Flagged filename

`Eat_normal_front_Bright.mp4` has **"Bright" in the HandPosition slot**, but
"Bright" is a Lighting value (it's used correctly in the Lighting slot in
`Work_Bright_front_Normal.mp4`), not one of the observed HandPosition values
(Normal/Close/Occlusion). This is reported, not guessed: `demo_dataset_manifest.csv`
marks its `validation_status` as `AMBIGUOUS`, and it is still filed under
`data/raw/demo_dataset/Eat/` since the word label itself is unambiguous.
Whether this recording was actually a lighting variant mis-tagged in the
HandPosition position should be confirmed with whoever recorded it.

## 2. Testing Methodology

`scripts/evaluate_demo_dataset.py` runs every video in the manifest through
the exact production inference pipeline (`src/inference.py::SignPredictor`,
the same code path used by the Flask app and webcam demo — Milestone 7's
Hand-only Transformer, 27.33% WLASL300 test top-1 / 55.00% top-5):

```
Video -> MediaPipe Hand Landmarker -> 132-dim hand feature extraction
      -> pad/truncate to target sequence length -> Hand-only Transformer
      -> top-5 gloss predictions
```

The model checkpoint was loaded read-only; no weights were updated and no
training/fine-tuning occurred. Per-video results (true label, predicted
label, full top-5 with confidences, correctness, hand-detection rate,
processing time) were written to
[`results/demo_dataset_predictions.csv`](../results/demo_dataset_predictions.csv).

## 3. Results

### Overall

| Metric | Value |
|---|---|
| Videos evaluated | 20 |
| Top-1 accuracy | 50.0% (10/20) |
| Top-5 accuracy | 70.0% (14/20) |
| Average confidence (top-1) | 0.261 |
| Average confidence, correct predictions | 0.293 |
| Average confidence, incorrect predictions | 0.229 |
| Average hand-detection rate | 81.0% |
| Average processing time / video | 2.19s |

For reference, offline WLASL300 test-split accuracy for this model is
27.33% top-1 / 55.00% top-5 (`docs/final_experiment_report.md`) — this
demo set scores noticeably higher, consistent with it being a much smaller,
cleanly-framed sample from only 10 (easier, high-frequency) classes rather
than a 299-way held-out benchmark.

### By condition

**Lighting** (n=1 Bright, n=1 Dim, n=18 Normal — single-sample cells, read as anecdotal):

| Lighting | n | Top-1 acc | Top-5 acc | Avg confidence | Avg hand-detection |
|---|---|---|---|---|---|
| Bright | 1 | 100% | 100% | 0.151 | 88.9% |
| Dim | 1 | 100% | 100% | 0.272 | 86.7% |
| Normal | 18 | 44.4% | 66.7% | 0.267 | 80.2% |

**Camera angle** (n=16 front, n=1 left, n=3 right):

| Camera angle | n | Top-1 acc | Top-5 acc | Avg confidence | Avg hand-detection |
|---|---|---|---|---|---|
| Front | 16 | 62.5% | 87.5% | 0.275 | 80.8% |
| Left | 1 | 0% | 0% | 0.180 | 100% |
| Right | 3 | 0% | 0% | 0.216 | 75.7% |

**Hand position** (n=1 "Bright" [flagged/ambiguous], n=2 Close, n=16 Normal, n=1 Occlusion):

| Hand position | n | Top-1 acc | Top-5 acc | Avg confidence | Avg hand-detection |
|---|---|---|---|---|---|
| Close | 2 | 50% | 100% | 0.247 | 79.2% |
| Normal | 16 | 50% | 62.5% | 0.262 | 83.3% |
| Occlusion | 1 | 0% | 100% | 0.262 | 78.8% |
| Bright (flagged) | 1 | 100% | 100% | 0.279 | 50.0% |

### Baseline vs. variant condition

| Condition type | n | Top-1 acc | Top-5 acc |
|---|---|---|---|
| Baseline (Normal lighting / front / Normal hand) | 10 | 60% | — |
| Any variant | 10 | 40% | — |

## 4. Failure Cases

| Video | True | Predicted | Confidence | Top-5? |
|---|---|---|---|---|
| `Family_normal_front_close.mp4` | family | beard | 0.302 | Yes |
| `Improve_normal_front_normal.mp4` | improve | fault | 0.157 | No |
| `Improve_normal_right_normal.mp4` | improve | forget | 0.134 | No |
| `Meet_normal_left_normal.mp4` | meet | cry | 0.180 | No |
| `More_normal_right_normal.mp4` | more | teacher | 0.222 | No |
| `Want_normal_front_Occlusion.mp4` | want | now | 0.262 | Yes |
| `Want_normal_front_normal.mp4` | want | what | 0.264 | No |
| `White_normal_front_normal.mp4` | white | shirt | 0.224 | Yes |
| `White_normal_right_normal.mp4` | white | hot | 0.291 | No |
| `Work_normal_front_normal.mp4` | work | headache | 0.259 | Yes |

Two patterns stand out:

1. **All 4 non-front camera angles (3 right, 1 left) failed both top-1 and
   top-5.** This is the single clearest signal in this dataset — every
   off-axis recording missed completely, while front-facing recordings hit
   62.5%/87.5%. Confidence and hand-detection rate stayed reasonable in these
   clips (hand-detection was in fact *higher* than average for `left`), so
   the failures look like a genuine viewpoint-generalization gap rather than
   a landmark-extraction failure — the model was trained overwhelmingly on
   front-facing WLASL clips and doesn't generalize the gloss's spatial
   trajectory to a rotated camera.
2. **Two of the ten baseline (front/normal/normal) recordings also failed**
   (`Improve`, `Want`, `White`, `Work` each contributed at least one baseline
   miss), confusing semantically/visually similar signs (want/what,
   white/shirt, work/headache, improve/fault). This indicates some of the
   errors are ordinary top-300-class confusion unrelated to recording
   conditions, not purely a robustness artifact.

## 5. Limitations

- **Sample size per condition is extremely small** (1 Dim, 1 Bright, 1 left,
  3 right, 2 Close, 1 Occlusion). The 100%/0% swings above are consistent
  with, but not statistical proof of, a real effect — a single misread frame
  flips an n=1 cell from 100% to 0%. Treat the lighting and hand-position
  breakdowns as anecdotal; the camera-angle pattern is more suggestive only
  because it recurred across all 4 non-front clips.
- **No "Far" hand-position condition was recorded** — only Normal, Close, and
  Occlusion appear, so the manifest's "Far" category (listed in the task
  brief as a possible label) is untested here.
- **One filename is ambiguous** (`Eat_normal_front_Bright.mp4`, see §1) and
  is excluded from the hand-position-condition table's clean rows to avoid
  polluting that breakdown with a mislabeled cell.
- **This is not a substitute for the WLASL300 signer-disjoint test-split
  evaluation** (`scripts/validate_inference_pipeline.py`,
  `docs/final_experiment_report.md`); it complements it by testing a
  different signer, camera, and room under deliberately varied recording
  conditions, but with far fewer samples and only 10 of 300 classes.
- **10 classes is a small, likely-easier subset** of the full 299-class
  vocabulary (common, distinct everyday signs), so absolute accuracy numbers
  here are not comparable to the full-vocabulary WLASL300 test accuracy.

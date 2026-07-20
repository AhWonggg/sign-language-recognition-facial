# System Integration Report — Milestone 7

Date: 2026-07-20. Production model: **Hand-only Transformer**
(`SingleBranchTransformerSLRModel`, Milestone 6 Experiment A), selected per
`docs/final_experiment_report.md` Section 11 recommendation #4 — it is both
the most accurate model in the full ablation (27.33% test accuracy / 55.00%
top-5, WLASL300, 296 classes) and the simplest to deploy (245K parameters,
132-dim hand-only input, no facial or pose landmark extraction needed at
inference time).

## 1. Final architecture

Facial-landmark fusion was investigated across eight Transformer
architectures (Milestone 6) and found not to help isolated-gloss
recognition (`docs/final_experiment_report.md` Section 9) — the production
system therefore uses **hand landmarks only**. No face or pose model is
loaded at inference time.

```
                         Video input (file upload or webcam recording)
                                        |
                                        v
                    OpenCV frame decode (BGR, native frame rate)
                                        |
                                        v
        MediaPipe HandLandmarker (VIDEO mode, 2 hands, per-frame)
                     src.hand_pose_features.HandLandmarkerModel
                                        |
                                        v
      Engineered hand features (132-dim/frame): wrist-relative,
      hand-size-scaled (x,y,z) x 21 landmarks x 2 hands (126) +
      wrist velocity x2 + openness x2 + detected-flag x2 (6)
                     src.hand_pose_features.BodyFeatureExtractor
                                        |
                                        v
           Pad/truncate to 117 frames, boolean padding mask
                     src.inference.SignPredictor._pad_or_truncate
                    (identical logic to training-time padding)
                                        |
                                        v
      Linear projection + positional embedding -> 2-layer
      nn.TransformerEncoder (d_model=96, nhead=4) -> attention pooling
                  src.models.fusion_variants.SingleBranchTransformerSLRModel
                                        |
                                        v
              Linear classifier (96 -> 296 classes) -> softmax
                                        |
                                        v
                 Top-5 (gloss, confidence) + processing FPS
```

This is exactly the model and feature pipeline evaluated as "Experiment A"
in `docs/final_experiment_report.md` — the inference code
(`src/inference.py`) reuses the same feature-engineering functions
(`src.hand_pose_features.BodyFeatureExtractor`, `HAND_FEATURE_COLUMNS`) and
the same model class as training, rather than reimplementing either, so
there is one source of truth for "what the model expects as input."

## 2. Inference workflow

`src/inference.py::SignPredictor` is the single entry point both demo
surfaces use:

1. **Load once** (`SignPredictor.__init__`): reads the checkpoint
   (`outputs/models/wlasl300_hybrid/exp_a_hand_only_transformer/checkpoint.pt`),
   the gloss label map (`dataset/metadata/wlasl300_id_to_label.json`), and
   the fixed sequence length (`dataset/metadata/wlasl300_sequence_length_stats.json`).
   Raises `PredictorLoadError` with an actionable message (which command to
   run) if the checkpoint is missing, instead of a bare stack trace.
2. **`predict_video(path)`** / **`predict_frames(frames)`**: decodes/accepts
   BGR frames, runs `HandLandmarkerModel` per frame, engineers the 132-dim
   feature row per frame (`BodyFeatureExtractor`), pads/truncates to 117
   frames, and runs one forward pass through the Transformer.
3. Returns an `InferenceResult`: top-k `(gloss, confidence)` predictions,
   frame count, hand-detection rate, extraction/inference/total wall-clock
   time, and **processing FPS** (`num_frames / total_seconds` — pipeline
   throughput, not the source video's native frame rate).
4. If hand detection rate is below 20% across the clip, `InferenceResult.warning`
   is set (e.g. "Hand detected in only 8% of frames...") so callers can
   surface a low-confidence notice instead of presenting a number as if it
   were reliable.

**Flask app** (`app.py` + `templates/index.html`): loads one `SignPredictor`
at process start (not per-request — the checkpoint is not reloaded on every
prediction). `POST /predict` saves the uploaded file to `outputs/uploads/`,
runs `predict_video`, deletes the temp file, and renders top-5 confidence
bars, frame/FPS/detection-rate stats, and appends to an in-memory,
most-recent-first session history (capped at 20 entries, cleared via a
button). Errors (bad file type, corrupt video, inference exception) are
caught and shown as a banner rather than a 500 page.

```
python app.py
# -> http://127.0.0.1:5000
```

**Webcam demo** (`scripts/run_webcam_demo.py`): OpenCV capture loop.
`r` starts buffering frames, `s` stops and runs `predict_frames` on the
buffer (also auto-stops at `--max-record-seconds`, default 8s, so a forgotten
recording doesn't run forever), `c` clears the on-screen result, `q` quits.
Predictions are overlaid on the live feed and appended to a persistent
JSON log (`outputs/webcam_prediction_history.json`) across runs. This is a
**record-then-predict** demo, not continuous streaming recognition — see
Limitations (Section 5) for why.

**Automated pipeline validation** (`scripts/validate_inference_pipeline.py`):
runs `predict_video` over every WLASL300 test-split video directly from the
raw `.mp4` (not the precomputed training features), and compares top-1/top-5
accuracy against the offline-features evaluation in
`docs/final_experiment_report.md`. This is both a live-pipeline correctness
check and, since WLASL300's split is signer-disjoint, an automated
unseen-signer evaluation. See Section 4.

## 3. Screenshots

Not included in this report. The Flask app and webcam demo were verified
functionally (Flask via its test client — `GET /`, `POST /predict` with a
real WLASL video, error paths for missing/wrong-type files, history
clearing, all confirmed working; the webcam demo's prediction/overlay logic
was verified against real recorded frames) but **not visually**, since this
environment has no browser or display to capture from. Run
`python app.py` and open `http://127.0.0.1:5000`, or
`python scripts/run_webcam_demo.py`, to see and screenshot the live UI —
screenshots should be added here from an actual run rather than fabricated.

## 4. Final evaluation

**Automated (unseen-signer, via `scripts/validate_inference_pipeline.py`)**:
every WLASL300 test-split video run through the full live pipeline
(raw `.mp4` -> MediaPipe -> features -> model), not the precomputed
training-time features. Since the split is signer-disjoint, this is a
genuine unseen-signer evaluation, and also validates that the deployed
pipeline reproduces the offline-reported accuracy (a live-pipeline
correctness check — if these numbers diverged sharply from the offline
27.33%/55.00%, it would indicate a bug in feature engineering or padding
between training and inference).

**Result** (`outputs/models/wlasl300_analysis/inference_pipeline_validation.json`,
`python scripts/validate_inference_pipeline.py`):

| Metric | Live pipeline (this integration) | Offline (training-time features, `docs/final_experiment_report.md`) |
|---|---|---|
| Videos | 300 (full WLASL300 test split) | 300 |
| Top-1 accuracy | **27.33%** | 27.33% |
| Top-5 accuracy | **55.00%** | 55.00% |
| Errors (crashes/exceptions) | 0 / 300 | - |
| Low hand-detection warnings | 0 / 300 | - |
| Wall clock | 503.4s total (300 videos, incl. model load) | - |

The live pipeline's accuracy is an **exact match** to the offline
evaluation (27.33%/55.00%) to 4 significant figures, and every one of the
300 signer-disjoint test videos processed without error or a low-detection
warning. This confirms two things at once: (1) `src/inference.py`'s
feature-engineering and padding logic is faithful to the training pipeline
- if it weren't, accuracy would have drifted from the offline number, not
matched it exactly - and (2) since WLASL300's split is signer-disjoint
(`docs/wlasl300_migration_report.md`), this *is* a genuine unseen-signer
evaluation, and the model holds its reported accuracy on signers it never
trained on when run through the real deployed code path, not just the
training harness.

**Manual (lighting / camera angle / hand position) — checklist, not yet run:**
this report does not claim these were tested, since they require a live
human signer and camera, which this environment cannot perform. To
complete this section:

- [ ] Unseen signer, standard webcam framing/lighting (baseline demo run)
- [ ] Low-light / backlit condition
- [ ] Off-angle camera (not front-facing)
- [ ] Hands partially out of frame / non-standard hand position
- [ ] Different distance from camera (close-up vs. full upper body)

For each: run `python scripts/run_webcam_demo.py`, record a known sign,
note whether the correct gloss appears in the top-5 and whether
`InferenceResult.warning` fires (low hand-detection rate), and log the
result here.

## 5. Limitations

1. **Record-then-predict, not streaming.** The model was trained on
   complete, pre-segmented single-sign clips (padded/truncated to 117
   frames); it has no notion of "where does the sign start/end" within a
   continuous stream. A production captioning system would need a separate
   sign-boundary/activity-detection stage, which is out of scope here.
2. **No face/pose fallback.** If a future dataset or use case *does* show a
   facial or pose benefit (e.g. continuous/sentence-level signing — see
   `docs/final_experiment_report.md` Section 11), this pipeline would need
   the face/pose extraction stages re-added; they are fully implemented
   elsewhere in this repo (`src/face_features.py`,
   `src/hand_pose_features.py`) but intentionally not wired into
   `src/inference.py`.
3. **296-class, WLASL300-only vocabulary.** Predictions are only meaningful
   for signs within the 296 WLASL300 gloss classes the model was trained
   on; any other sign will still produce a top-5 list (softmax always sums
   to 1), just not a correct one — there is no explicit "not a recognized
   sign" / open-set rejection.
4. **Accuracy ceiling from Milestone 6 carries over.** 27.33%
   top-1/55.00% top-5 on the offline test set reflects WLASL300's
   ~3.5-samples/class data scarcity (`docs/final_experiment_report.md`
   Section 10), not a defect introduced in this integration step — the
   demo will visibly get most predictions wrong, and that is expected
   given the underlying model, not a pipeline bug.
5. **Visual verification not performed** (Section 3) — functional
   correctness was verified via the Flask test client and direct frame
   buffers, not by a human looking at the rendered page or the webcam
   overlay in a real environment.
6. **Single local camera/CPU environment assumed.** No containerization,
   multi-user session handling, or GPU inference path was built — the
   Flask app's in-memory history is per-process and not safe for multiple
   concurrent users.

## 6. Deployment requirements

- **Python** 3.11 (matches `.venv`), dependencies in `requirements.txt`
  (this milestone added `flask`; everything else — `torch`, `opencv-python`,
  `mediapipe`, `numpy`, `pandas` — was already required for training).
- **Model files**: `models/hand_landmarker.task` (MediaPipe HandLandmarker,
  already in the repo) and the trained checkpoint
  `outputs/models/wlasl300_hybrid/exp_a_hand_only_transformer/checkpoint.pt`
  (produced by `scripts/train_wlasl300_single_modality.py --mode hand
  --run-name exp_a_hand_only_transformer --class-weighted --dropout 0.4
  --weight-decay 1e-3 --label-smoothing 0.1 --augment`, ~450s on CPU).
- **Metadata**: `dataset/metadata/wlasl300_id_to_label.json` and
  `wlasl300_sequence_length_stats.json` (already in the repo) — needed to
  map class indices back to gloss strings and to pad/truncate correctly.
- **Hardware**: CPU-only is sufficient — all Milestone 6 experiments and
  this integration were built and run without CUDA
  (`torch==2.13.0+cpu`). A webcam is required only for
  `scripts/run_webcam_demo.py`, not for `app.py` (file upload).
- **OS**: developed and tested on Windows 11; OpenCV/MediaPipe/Flask are
  all cross-platform, but the webcam demo's camera index handling
  (`--camera-index`) may need adjustment on Linux/macOS.
- **No internet access required at runtime** — the Flask template has no
  external CDN dependencies, and MediaPipe/PyTorch models are loaded from
  local files.

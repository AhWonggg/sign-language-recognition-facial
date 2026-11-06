# Multimodal Sign Language Interpretation Using Hand Gestures and Facial Expressions

Capstone project: recognition of ten isolated American Sign Language signs — **Sorry, What, Really, Okay, Fine,
Wow, No, Stop, Come, Go** — from a short video, reported together with the signer's facial expression. The project
compares a landmark-based Transformer with an ImageNet-pretrained CNN, measures whether facial and pose landmarks
improve sign recognition, and provides a local record-then-predict web prototype.

**Full technical and research documentation: [`docs/PROJECT_DOCUMENTATION.md`](docs/PROJECT_DOCUMENTATION.md)**
(single source of truth; detailed evidence appendices are linked from it).

## Research questions

1. **RQ1** — Does adding facial and pose information improve isolated-sign classification over hand-only modelling?
2. **RQ2** — How do ImageNet-pretrained CNNs compare with landmark-based Transformers in accuracy and computational
   cost when training data is scarce?
3. **RQ3** — Can a web prototype return a result quickly enough for practical use while meeting security, privacy,
   usability and accessibility requirements?

## Results (test split: 126 clips, 13 unseen signers; mean ± SD over seeds 42–46)

| Model | Top-1 | Macro-F1 | End-to-end latency per clip (laptop CPU) |
|---|---|---|---|
| Hand-only Transformer (baseline; website sign model) | 0.878 ± 0.011 | 0.876 ± 0.011 | 1.40 s |
| Hand + pose Transformer | 0.868 ± 0.016 | 0.864 ± 0.017 | — |
| Face-only Transformer | 0.103 ± 0.017 (chance) | 0.019 ± 0.003 | — |
| Face + hand joint Transformer (experimental comparison) | 0.905 ± 0.024 | 0.901 ± 0.027 | 2.08 s |
| Face + hand + pose joint Transformer | 0.856 ± 0.018 | 0.850 ± 0.018 | 2.93 s |
| Fine-tuned MobileNetV3-Small + Transformer head (pixels) | 0.405 ± 0.050 | 0.391 ± 0.054 | 0.26 s |
| Frozen MobileNetV3-Small + Transformer head (pixels) | 0.208 ± 0.064 | 0.176 ± 0.091 | 0.26 s |

- **RQ1:** face + hand is +2.7 points over hand-only, but the signer-cluster bootstrap 95% CI [−0.0, +5.7] touches
  zero (Holm p = 0.18): **no significant improvement**. Face landmarks mainly identify the signer.
- **RQ2:** the landmark Transformer is 47 points more accurate than the fine-tuned CNN; the CNN is 5.4× faster.
- **RQ3:** the website gives the same outputs as the offline pipeline on 126/126 test clips, answers in 2.57 s per
  request on average (sign + expression), and is 92.2% correct on the clips it accepts at the 0.55 threshold.
- **Facial expression:** FER-2013 ResNet-18, test macro-F1 0.754 ± 0.006 on FER-2013 itself; **not validated on
  signing faces**.

## System

```mermaid
flowchart LR
    A[Record or upload<br/>a short video] --> B[Flask app<br/>validate, temp file]
    B --> C[MediaPipe hand landmarks] --> D[Hand-only Transformer<br/>top-5 signs, reject below 0.55]
    B --> E[Face crops → FER-2013 ResNet-18<br/>happy / angry / sad / surprise / neutral]
    D & E --> F["Plain pairing<br/>REALLY · Facial expression: Surprise"]
    F --> G[Result page or JSON<br/>temp file deleted]
```

- **Sign:** MediaPipe HandLandmarker → 132 hand features per frame → small Transformer encoder (d_model 96, 4 heads,
  2 layers) with attention pooling.
- **Facial expression:** an independent FER-2013 classifier on face crops from the same clip. The two outputs are
  shown side by side; no contextual meaning is inferred.
- **Not implemented:** question-marker recognition, continuous signing, sentence translation.

**Technologies:** Python 3.11.9, MediaPipe Tasks 0.10.35, PyTorch 2.13 (CPU) and torchvision, OpenCV, NumPy, pandas,
scikit-learn, SciPy, Flask. A cloud NVIDIA L4 GPU was used only for training the fine-tuned CNN and the FER-2013 model
and for CPU-vs-GPU comparisons.

## Datasets

| Source | Use |
|---|---|
| [WLASL](https://github.com/dxli94/WLASL) | 41 sign clips (research use, no redistribution) |
| ASL Citizen (ASL-LEX glosses) | 316 sign clips (Microsoft Research licence: non-commercial research only, no redistribution) |
| FER-2013 (Kaggle) | Facial-expression training and test (5 of 7 classes) |

357 sign clips in a signer-disjoint split of 185 / 46 / 126 clips (33 / 11 / 13 signers). Videos and every derived
array are **not** in the repository; the clip list with its split is `dataset/manifest.csv`. The developer's own
recordings were used only to self-test the website and are not distributed.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate                  # Windows; source .venv/bin/activate elsewhere
pip install -r requirements-lock.txt    # exact versions (requirements.txt is unpinned)
```

MediaPipe models are in `models/`. The deployed sign checkpoint
(`outputs/models/custom10/hand_only_transformer/checkpoint.pt`) is in the repository. The FER-2013 checkpoint and the
multi-seed/CNN checkpoints are git-ignored; without the FER-2013 checkpoint the website runs sign-only and says so.

## Running

```bash
python app.py                          # http://127.0.0.1:5000  (dashboard: /dashboard/)
set SLR_FACIAL_AFFECT=0                # optional: website without the expression stage (PowerShell: $env:SLR_FACIAL_AFFECT="0")
python scripts/run_webcam_demo.py      # OpenCV window demo (sign only)
```

## Evaluation

With the datasets in place (see [`docs/PROJECT_DOCUMENTATION.md` §16](docs/PROJECT_DOCUMENTATION.md) for the full
sequence):

```bash
python scripts/analyze_custom10_seeds.py    # result tables and paired statistics from saved runs
python scripts/evaluate_custom10.py         # production predictor on the raw test videos
python scripts/check_web_parity.py          # with the website running: website vs offline on 126 clips
python scripts/benchmark_latency.py         # latency per pipeline (idle machine)
```

Tests (data-dependent tests skip without the local dataset):

```bash
python -m pytest tests/test_custom10_vocabulary.py tests/test_custom10_pipeline.py tests/test_frame_preprocessing.py tests/test_stats.py tests/test_cnn_baseline.py tests/test_cnn_finetune.py tests/test_fer2013.py tests/test_app.py tests/test_data_integrity.py tests/test_reported_metrics.py
```

## Repository layout

| Path | Content |
|---|---|
| `app.py`, `templates/`, `dashboard/` | Website, JSON API, static dashboard |
| `src/` | Vocabulary, feature extraction, models, training, inference, facial expression, statistics |
| `scripts/` | Dataset build and audit, extraction, training, analysis, benchmarking |
| `notebooks/` | GPU notebooks (fine-tuned CNN, FER-2013, latency) |
| `outputs/` | Metrics, per-clip predictions, analysis tables, latency and parity results |
| `tests/` | Automated tests (140) |
| `docs/` | `PROJECT_DOCUMENTATION.md` and four evidence appendices |

Scripts and outputs named `wlasl300_*` belong to the archived earlier WLASL300 study (296 classes, 27.3% top-1),
a different task from the ten-sign results above (history: documentation §12.1).

## Known limitations

- Small test set (126 clips, 13 signers, 122 from ASL Citizen): differences of 2–3 points cannot be resolved.
- Sign-variant mapping and exclusions were judged by a non-signer and need confirming by an ASL-fluent person.
- Hands appear in only 43.8% of frames; missing frames are zero-filled.
- The facial-expression model is trained on posed photos of non-signers and is not validated on signing; on sign
  clips its output follows the signer's identity and the lighting.
- Record-then-predict, not continuous interpretation; the full website (sign + expression) takes 2.4 s median and
  3.9 s p95 per request on the laptop CPU.
- Local single-user prototype: no authentication, CSRF protection or rate limiting.

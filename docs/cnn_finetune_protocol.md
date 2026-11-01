# Fine-tuned CNN vs landmark Transformer: experimental protocol

Status: protocol approved 2026-10-31, before any fine-tuned-CNN result existed. All runs completed 2026-11-02;
results are in `docs/capstone2_evaluation_report.md` §7 (device comparison: `scripts/analyze_custom10_devices.py`).

## 1. Why this experiment

RQ2 compares an ImageNet CNN with the landmark Transformer. The current CNN baseline is a **frozen**
MobileNetV3-Small with a trained Transformer head: 0.208 ± 0.064 test top-1 (0.256 with patience 30),
against 0.878 ± 0.011 for the hand-only Transformer (evaluation report §7). A frozen backbone is a weak
version of a pixel model, so the report calls that result a lower bound. This experiment fine-tunes
the backbone under conditions that are as close as possible to the Transformer's, to find out whether
the gap is due to the representation or to the frozen backbone.

## 2. What is compared

| Role | Model | Source of results |
|---|---|---|
| Primary | Fine-tuned MobileNetV3-Small + Transformer head (`cnn:mobilenet_v3_small_finetuned`) | new: 5 seeds, GPU-trained, test scored on CPU |
| Primary baseline | Hand-only landmark Transformer (`transformer:hand`) | existing 5-seed runs; or the grid-selected configuration if the grid selects a non-default one (§4) |
| Reported comparison (Option B) | Face + hand joint Transformer (`transformer:face_hand`) | existing 5-seed runs, plus GPU timing runs; no tuning grid |
| Context | Frozen CNN (`cnn:mobilenet_v3_small`) | existing, unchanged |

## 3. Shared, fixed elements

* **Test set:** the existing signer-independent split. The 126 test clips come from 13 signers who don't appear in
  training or validation. No re-split. Test clips are never uploaded to the GPU host.
* **Seeds:** 42, 43, 44, 45, 46 for every model and configuration.
* **Model selection inside a run:** early stopping on validation loss (the training criterion), patience 15, a cap of
  100 epochs, keeping the best-validation-loss weights. This is the rule in `src/train.py` `fit`; the CNN trainer
  reimplements it line for line, because it also needs resumable runs.
* **Loss and optimiser:** inverse-frequency class-weighted cross-entropy, label smoothing 0.1, Adam with L2 weight
  decay, batch of 16 clips.
* **Head:** the same Transformer head and hyper-parameters (`model_factory.DEFAULT_HPARAMS`: d_model 96, 4 heads,
  2 layers, dropout 0.4).
* **Metrics:** top-1, top-5, macro precision/recall/F1. The paired tests of `scripts/analyze_custom10_seeds.py`
  compare every model against the hand-only Transformer on the same 126 clips.

## 4. Hyper-parameter budget and selection

Both model families get the same small grid (`src/tuning.py`). Neither gets anything else.

| | Values |
|---|---|
| Learning rate | 3e-4, 1e-3 |
| Weight decay | 1e-4, 1e-3 |
| Configurations | 4, which includes the default (1e-3, 1e-3) used by every earlier custom10 run |
| Runs per family | 4 × 5 seeds = 20 |

For the CNN, the learning rate is the head's. The backbone always trains at 0.1 × that rate. The ratio is a fixed part
of the recipe and is not tuned.

**Selection rule (fixed before any grid result was seen):** take the highest mean validation macro-F1 over the 5
seeds, each run measured at its early-stopping checkpoint. The default configuration is kept unless another one
beats it by more than 0.01. Grid runs are trained with `--skip-test`, so no test number exists for any configuration
before selection. `scripts/select_custom10_configs.py` refuses to run if any grid run has test results, and writes
`outputs/custom10/cnn_finetune/selection.json` once. Only the selected configuration is then scored on the test set,
and only once.

## 5. Fine-tuned CNN recipe (approved 2026-10-31)

| Choice | Setting | Reason |
|---|---|---|
| Backbone | MobileNetV3-Small, ImageNet initialisation, **every weight trainable** | The frozen result suggests that generic ImageNet features capture the person and the room rather than hand shape, so the early layers have to adapt too. Training only some blocks would add another setting to tune. |
| BatchNorm | **Running statistics frozen** at the ImageNet values; scale/shift parameters trained | A batch is 16 clips × 32 near-identical frames, so batch statistics would be biased and would differ from inference. Freezing them also makes micro-batching exact. |
| Learning rates | backbone = 0.1 × head | Pretrained weights need small steps; the new head needs large ones. |
| Numerics | fp32; cuDNN deterministic, `cudnn.benchmark = False`; **TF32 off** (`torch.backends.cudnn.allow_tf32 = False`, `torch.backends.cuda.matmul.allow_tf32 = False`) | cuDNN enables TF32 convolutions by default on Ampere/Ada GPUs such as the L4. Turning TF32 off keeps GPU training in true fp32, like CPU training and CPU inference. The same flags are now set in `src/train.py` `set_seed`, so the Transformer's GPU runs use them too; they have no effect on CPU. |
| Frames | 32 per clip, sampled uniformly, whole frame resized to 224×224, identical to the frozen CNN | The only things that change relative to the frozen baseline are fine-tuning and augmentation. |
| Batch | 16 clips. A micro-batch splits a batch for memory, with **exact** gradient accumulation (weighted per-sample loss sum ÷ the whole batch's weight sum). Whole batch on GPU, 2 clips on CPU. | Measured activation memory: 17.3 MB per frame in fp32, so 8.6 GB per 16-clip batch. |

**Augmentation is clip-consistent.** `cnn_baseline.ClipAugmentor` makes every random draw once per clip and applies
it identically to all 32 frames, so a clip stays a coherent video with no frame-to-frame flicker or jumps:

| Step | CNN (per clip) | Landmark Transformer counterpart |
|---|---|---|
| Geometric | Square crop of side U(0.90, 1.00) × frame at a uniformly random position, resized back (zoom 1.00–1.11×, with the small translation that implies) | Global scale ~N(1, 0.05) per clip; no translation |
| Photometric / noise | Brightness × U(0.9, 1.1), then contrast × U(0.9, 1.1) around the clip's mean grey level | Gaussian jitter σ = 0.01 on every feature, **drawn independently per frame** (no pixel equivalent is added) |
| Temporal cutout | p = 0.3; 1–2 consecutive of the 32 steps zeroed at the head input (attention mask unchanged) | p = 0.3; 1–8 consecutive of the 134 padded steps zeroed (attention mask unchanged) |
| Rotation | none | none for hand-only (5° only when face landmarks are used) |
| Horizontal flip | **none**: mirroring changes the signing hand | none |

All augmentation runs on the GPU from a per-seed generator, so runs are reproducible and the host's 2 CPU cores
aren't a bottleneck.

### Masking-strength difference (measured, not equalised)

The two temporal cutouts have the same probability, but their effective strengths differ. The landmark sequence is
padded at the end to 134 steps, while train clips average 72.6 real steps (range 25–134). The cutout's start is drawn
over the whole padded length. Computed exactly over the 185 train clips:

| | Landmark Transformer | Fine-tuned CNN |
|---|---|---|
| Cutouts that touch real frames | 55.5% (44.5% fall entirely in padding) | 100% |
| Mean fraction of the real clip removed per cutout | 3.35% (2.44 real frames) | 4.69% (1.5 of 32 steps) |
| Expected fraction removed per clip per epoch (× 0.3) | 1.01% | 1.41% |

So the CNN's temporal cutout is about **1.4× stronger** than the Transformer's. Both are small: on average about 1% of
a clip per epoch. The recipe keeps 1–2 steps, the same maximum fraction as 8 of 134, rather than retuning it to match.
Read any augmentation-driven difference with this in mind.

## 6. Differences that remain between the inputs

The comparison is between two **pipelines**, not two representations of the same information:

| | Fine-tuned CNN | Hand-only Transformer |
|---|---|---|
| What a frame is | Whole RGB frame: hands, face, body, background, squashed to 224×224 | 2 × 21 hand landmarks (132 values) from MediaPipe |
| Frames per clip | 32, sampled uniformly over the clip | every frame up to 134 (mean 72.6) |
| Missing data | none: pixels are always present | frames without a detected hand are zero-filled (hands are detected in about 44% of frames) |
| Nuisance information | signer identity, clothing and room are all visible | none beyond hand geometry |
| Parameters (all trainable) | 1,179,531 | 219,691 |
| Pre-processing cost | video decode + resize | MediaPipe hand tracking (dominates latency) |

A hand-cropped CNN would narrow the information gap, but it needs MediaPipe and so loses the CNN's latency advantage.
It isn't part of this experiment (see §10).

## 7. Validation protocol, and how to read validation numbers

* The same **46 validation clips from 11 signers** serve two purposes: (a) early stopping inside every run, and
  (b) choosing between the 4 grid configurations. Validation scores are therefore **optimistically biased** and are
  never reported as performance; only test results are.
* One validation clip moves accuracy by 2.2 points. That is why selection uses the mean over 5 seeds plus a 0.01
  margin in favour of the default.
* The Transformer grid runs on CPU and the CNN grid on GPU. Each family is selected only on its own validation
  results. The CNN configuration chosen on GPU is reused unchanged for the CPU-trained CNN runs, and the Transformer
  configuration chosen on CPU is reused unchanged for its GPU runs. The device comparison (§8) is therefore made at a
  fixed configuration and involves no new selection.
* Test results are produced once, after `selection.json` exists: `scripts/evaluate_custom10_cnn_finetune.py` for the
  CNN and `scripts/run_custom10_grid.py --score-only` for Transformer configurations that don't already have test
  results.

## 8. CPU/GPU comparisons: three different questions

| Question | How it is measured | What to expect |
|---|---|---|
| **Inference parity**: do the same weights give the same predictions on CPU as on the training GPU? | `parity.json` per CNN seed. The GPU validation predictions (from the uploaded pre-decoded frames) are compared with CPU predictions made from the raw videos through the deployment path. | Near-identical. Only float rounding should differ, because the frames were decoded by the same CPU code. |
| **Training-device effect**: does a model trained on CPU differ from one trained on GPU? | 5 CPU-trained and 5 GPU-trained runs of each model at the selected configuration, all scored on the same test set | Same-seed runs are **different models**: the CPU and CUDA random generators produce different dropout and augmentation streams, and float operations run in a different order. Compare the **5-seed distributions** (mean, SD), not seed against seed. A difference within the seed-to-seed spread means the device doesn't matter. |
| **Training cost**: how long does each model take to train? | `training_time_seconds` (train + validation per epoch, summed). All GPU runs use one SKU (gpu-2c-l4-1g). CPU timings come from one dedicated session on an otherwise idle laptop, not from runs that shared the machine. | The CNN processes about 40× more data per epoch (measured on CPU: about 66 s vs 1.6 s per epoch). |

The primary RQ2 pairing is the GPU-trained CNN against the existing CPU-trained Transformer. The device table shows
whether mixing training devices affects that comparison. GPU runs are deterministic except for a few CUDA backward
kernels that MobileNetV3 uses (adaptive average pooling), which have no deterministic implementation. Re-running a GPU
run may therefore not reproduce it bit for bit. CPU runs do reproduce: the default-configuration grid runs repeat the
original hand-Transformer runs exactly.

## 9. Latency and hardware

* **Inference latency:** CPU deployment target, `scripts/benchmark_latency.py` (pipeline `cnn_finetuned`), 2 warm-up
  clips excluded, all pipelines in one session on an otherwise idle machine. The architecture is identical to the
  frozen CNN, so its cost should be the same; it is re-measured rather than assumed.
* **GPU:** gpu-2c-l4-1g (1 × NVIDIA L4 24 GB, 2 cores, 16 GB RAM, RM5.04/h, from the provider portal on 2026-10-29).
  The other L4 SKUs have the same GPU and differ only in CPU cores and RAM. The data sits on the GPU as uint8 and
  augmentation runs on the GPU, so extra cores don't speed training up.
* **Timing test before the main runs:** seed 42, default configuration, exactly 10 epochs, plus one hand-Transformer
  run (`notebooks/custom10_gpu.ipynb` Part A). The main runs (Part B) start only after its numbers have been reviewed.
  Cost = hours × RM5.04, rounded up to the provider's billing step. Even if the GPU were no faster than the laptop
  (1.85 h per 100-epoch run), the 20 CNN grid runs would cost about RM186, under 10% of the RM2,000 allocation.

## 10. Not tested here

A hand-cropped CNN; denser frame sampling; other backbones; tuning anything beyond the 2 × 2 grid; and the tuning grid
for the face + hand Transformer (it is reported with its existing recipe).

## 11. Commands, in order

```
python scripts/run_custom10_grid.py                        # Transformer grid, CPU, --skip-test (done 2026-10-31)
python scripts/prepare_custom10_gpu_bundle.py              # train/val-only upload bundle + notebook copy
# GPU session 1: notebooks/custom10_gpu.ipynb Part A (timing test) -> review
# GPU session 2: Part B (CNN grid; Transformer GPU runs) -> download, unzip at the repo root
python scripts/select_custom10_configs.py                  # validation-only selection, both families
python scripts/evaluate_custom10_cnn_finetune.py           # GPU-trained CNN: test scored once, on CPU
python scripts/run_custom10_grid.py --lrs <lr> --wds <wd> --score-only     # only if the Transformer selection is not the default
python scripts/run_custom10_grid.py --modes hand face_hand --lrs <lr> --wds <wd> \
    --root outputs/models/custom10/device_runs/gpu --score-only            # GPU-trained Transformers: test on CPU
python scripts/train_custom10_cnn_finetune.py --device cpu --lrs <lr> --wds <wd> \
    --output-root outputs/custom10/cnn_finetune/runs_cpu   # CPU-trained CNN (idle laptop, overnight)
python scripts/evaluate_custom10_cnn_finetune.py --source cpu
python scripts/benchmark_latency.py                        # idle machine
python scripts/analyze_custom10_seeds.py
```

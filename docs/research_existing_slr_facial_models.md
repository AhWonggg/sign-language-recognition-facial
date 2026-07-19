# Research: Existing SLR and Facial/Non-Manual Recognition Approaches

Phase 1 of the facial-aware multimodal SLR task. Findings are from web research
conducted 2026-07-20 (see Sources at the end of each section); this is not
from training-data recall alone.

## 1. Sign language recognition frameworks

### WLASL dataset and its own baselines
The dataset this project uses (WLASL) was introduced in Li et al., *"Word-level
Deep Sign Language Recognition from Video: A New Large-scale Dataset and
Methods Comparison"* (WACV 2020), official code at
[dxli94/WLASL](https://github.com/dxli94/WLASL). The paper's own baselines are
directly relevant to our architecture choice:
- **I3D** (RGB video, ImageNet+Kinetics-pretrained 3D CNN) - holistic
  appearance-based, ~1024-dim clip embedding.
- **Pose-TGCN** - a temporal graph convolution network over 2D pose
  trajectories.
- Reported result: pose-based and appearance-based models achieve
  **comparable performance** on WLASL (up to 62.6% top-10 on the full
  2,000-class set) despite pose-based models being far cheaper to train.
  This is the key justification for staying skeleton/landmark-based rather
  than moving to raw RGB video (see Phase 2).

### Skeleton-based multi-cue / multi-articulatory models
"Multi-cue temporal modeling for skeleton-based sign language recognition"
(Frontiers in Neuroscience, 2023,
[PMC10113557](https://pmc.ncbi.nlm.nih.gov/articles/PMC10113557/)) proposes
ST-GCN (Spatial-Temporal Graph Convolutional Network) + MC-LSTM branches that
explicitly separate body, hand, and **face** skeleton/landmark streams and
fuse them - i.e. the same three-modality decomposition this project already
uses (face/hand/pose engineered features), but with a graph-convolutional
encoder per stream instead of a flat-vector BiLSTM. This is architecturally
the closest published match to our dataset shape and is the primary influence
on the hybrid architecture chosen in Phase 2/3 (dual sequence encoders +
fusion, rather than a single flat concatenation).

### SignBERT / SignBERT+
[SignBERT](https://arxiv.org/pdf/2110.05382) (ICCV 2021) and its successor
**SignBERT+** (TPAMI 2023,
[arxiv 2305.04868](https://arxiv.org/pdf/2305.04868)) self-supervised
pretrain a hand-pose transformer (masked visual-token reconstruction, hand
prior/kinematics built into the embedding) then fine-tune for SLR. Reported
SOTA on WLASL, MSASL, SLR500, NMFs-CSL. An unofficial reproduction exists at
[joshuasv/signbert_unofficial](https://github.com/joshuasv/signbert_unofficial).
**Not adopted directly** for this project: SignBERT's released pretraining
uses a specific hand-joint parameterization (MANO-style) and large-scale
self-supervised pretraining data/compute neither available nor practical to
reproduce in this CPU-only, no-GPU environment within this task's scope. The
*principle* it demonstrates - a pretrained/attention-based hand encoder
beats a flat-vector LSTM on hand pose alone - is carried into this project's
Transformer-based hand+pose encoder (Phase 3) instead of the literal
checkpoint.

### Two-stream manual + non-manual fusion (closest match to our objective)
"A deep learning-based method combines manual and non-manual features for
sign language recognition" (*Scientific Reports*, 2025,
[nature.com/articles/s41598-025-32768-3](https://www.nature.com/articles/s41598-025-32768-3))
runs a **non-manual stream** (head orientation/face, via CNN) alongside a
**manual stream** (hand+body skeleton, via temporal-attention multi-scale
GCN), reporting 90.5% (AUTSL) / 88.2% (WLASL). This is the template this
project's Phase 2/3 architecture follows most closely: two independent
temporal encoders (facial vs. hand+pose), joined by a learned fusion module
rather than naive early concatenation.

### Video transformers (ViViT / TimeSformer / Video Swin)
These operate on raw RGB clips and require large-scale video pretraining
(Kinetics-400/600 or larger) to be competitive; fine-tuning them from
scratch on ~1,000 training clips spread over 296 classes is not viable, and
downloading/running multi-hundred-million-parameter checkpoints is not
practical in this CPU-only sandboxed environment. **Ruled out** - see Phase 2.

## 2. Facial / non-manual recognition research

- *"The Importance of Facial Features in Vision-based Sign Language
  Recognition: Eyes, Mouth or Full Face?"*
  ([arxiv 2507.20884](https://arxiv.org/html/2507.20884v1)) systematically
  ablates facial regions and finds **the mouth is the single most important
  region** when combined with manual features - full-face vs. mouth-only
  showed no statistically significant difference once manual features are
  present. This matters for feature design: our existing 20-dim engineered
  face features already encode mouth opening/width/velocity, eyebrow
  raise/distance, eye aspect ratio, and head pose - i.e. roughly the right
  feature *categories*, so the WLASL300 failure documented in
  `outputs/models/wlasl300_*` is unlikely to be "wrong features" and more
  likely a capacity/data-scarcity/fusion problem (addressed in Phase 3-7).
- *"Non-manual grammatical marker recognition based on multi-scale,
  spatio-temporal analysis of head pose and facial expressions"*
  (ScienceDirect) and the BU ASLLRP non-manual-marker corpus work confirm
  eyebrows/head-pose carry grammatical (not just lexical) information and are
  most informative when modeled with **explicit temporal structure**
  (multi-scale windows), not a single global pooling - motivating the
  attention-pooled temporal encoder already in this project's face branch,
  kept in the new architecture.

## 3. Data augmentation for small skeleton/landmark datasets

Multiple sources (MDPI 2079-9292/13/4/747, MDPI 2076-3417/11/23/11481, and
others) converge on the same small-set augmentation recipe for skeleton data:
**random rotation, scaling, jitter/noise, and temporal
speed-up/slow-down/time-warping**, applied on the fly per-sample. This
directly informed the augmentation implemented in Phase 3
(`src/preprocessing/landmark_augmentation.py`) given WLASL300's severe
per-class scarcity (~3.5 train samples/class).

## 4. Cross-modal / transformer fusion

TACFN (*Transformer-based Adaptive Cross-modal Fusion Network*, arxiv
2505.06536), Husformer (arxiv 2209.15182), and "Transformer-based
motion-visual integrated fusion for isolated sign language recognition"
(ScienceDirect) all use **cross-attention** (one modality's tokens as query,
the other's as key/value) rather than fixed concatenation or a single scalar
gate, reporting consistent gains over concat/gate baselines when modalities
carry complementary but unequally-reliable signal - exactly the situation
here (hand+pose is reliable, face is comparatively noisy/high-dimensional
relative to sample count). This motivates implementing both a cross-modal
attention fusion and a joint-transformer fusion as candidate "Experiment 6"
architectures (Phase 5).

## 5. Decision summary going into Phase 2

| Candidate | Verdict | Why |
|---|---|---|
| I3D / RGB video CNN | Rejected | WLASL's own paper shows pose-based matches it; no GPU/pretrained-weight budget here |
| ViViT / TimeSformer / Video Swin | Rejected | Needs large-scale video pretraining; infeasible on CPU-only, ~1k-clip dataset |
| SignBERT / SignBERT+ (literal checkpoint reuse) | Rejected | Incompatible hand-joint parameterization + no practical way to fine-tune here; principle reused instead |
| ST-GCN / multi-cue skeleton (body+hand+face streams) | **Adopted (principle)** | Matches our existing 3-stream feature layout; graph structure not directly available from engineered features, so implemented as parallel attention/Transformer encoders per stream instead of literal graph convolutions (documented limitation) |
| Two-stream manual+non-manual with learned fusion | **Adopted** | Closest published match to the project's stated hypothesis; drives Phase 2's architecture choice |
| Cross-modal attention / transformer fusion | **Adopted** | Consistently reported to beat concat/gate fusion in the literature reviewed above; implemented as two of the four Phase 5 fusion variants |

## Sources

- [dxli94/WLASL](https://github.com/dxli94/WLASL) - official WLASL dataset + I3D/Pose-TGCN baselines
- [Word-level Deep Sign Language Recognition from Video (WACV 2020 paper, PDF)](https://openaccess.thecvf.com/content_WACV_2020/papers/Li_Word-level_Deep_Sign_Language_Recognition_from_Video_A_New_Large-scale_WACV_2020_paper.pdf)
- [Multi-cue temporal modeling for skeleton-based sign language recognition (PMC10113557)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10113557/)
- [SignBERT (ICCV 2021, PDF)](https://arxiv.org/pdf/2110.05382)
- [SignBERT+ (TPAMI 2023, PDF)](https://arxiv.org/pdf/2305.04868)
- [joshuasv/signbert_unofficial](https://github.com/joshuasv/signbert_unofficial)
- [A deep learning-based method combines manual and non-manual features for sign language recognition (Sci Reports 2025)](https://www.nature.com/articles/s41598-025-32768-3)
- [The Importance of Facial Features in Vision-based SLR: Eyes, Mouth or Full Face?](https://arxiv.org/html/2507.20884v1)
- [Non-manual grammatical marker recognition (ScienceDirect)](https://www.sciencedirect.com/science/article/abs/pii/S0262885614000468)
- [Enhancing Human Action Recognition with 3D Skeleton Data: augmentation study (MDPI)](https://www.mdpi.com/2079-9292/13/4/747)
- [A Data Augmentation Method for Skeleton-Based Action Recognition with Relative Features (MDPI)](https://www.mdpi.com/2076-3417/11/23/11481)
- [TACFN: Transformer-based Adaptive Cross-modal Fusion Network](https://arxiv.org/pdf/2505.06536)
- [Husformer: A Multi-Modal Transformer for Multi-Modal Human State Recognition](https://arxiv.org/pdf/2209.15182)
- [Transformer-based motion-visual integrated fusion for isolated sign language recognition (ScienceDirect)](https://www.sciencedirect.com/science/article/abs/pii/S0045790625008456)

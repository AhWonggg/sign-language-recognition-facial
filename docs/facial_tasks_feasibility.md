# Facial Affect and Question-Marker Recognition — Feasibility Study

Status: **feasibility-gated, not implemented** (decision 2026-10-22, following
the 9 October 2026 supervisor meeting: "reconsider the facial-expression
component because it may be too difficult to implement and evaluate within the
available time"). No facial classifier has been trained, so the prototype shows
both facial tasks as *not available*. That status is set in
`src/facial_analysis.py`.

**Update 2026-10-29:** an affect-only pilot on FER-2013 was then run as the
stretch goal named in §6 (`docs/fer2013_results.md`). It reports its
classifier on FER-2013's own test set only. In the prototype it was first off
by default; **since 5 Nov 2026 it is on by default in the website** (the
facial-expression half of the multimodal output, `SLR_FACIAL_AFFECT=0` turns
it off), still labelled *not validated on signing*. The question-marker task
is unchanged: not implemented.

## 1. Two tasks, not one

The project breakdown lists six facial categories: happy, angry, sad,
question, fear and disgust. They fall into two kinds of category, and the two
need different labels, data and evaluation:

| | Facial affect | Question marking |
|---|---|---|
| What it is | The signer's emotional expression | A grammatical non-manual marker (NMM), part of ASL syntax |
| Categories | happy, angry, sad, fear, disgust | yes/no question (brows raised, head forward), wh-question (brows furrowed) and none |
| Scope | Usually the whole utterance or clip | Spans the question clause; in a single isolated sign, only when the sign is used as a one-word question ("WHAT?", "REALLY?") |
| Label source | Emotion annotation, posed or perceived | Linguistic annotation by ASL-fluent annotators |
| Confusable with | Grammatical brow movements (a wh-question furrow looks like anger) | Affect (raised brows look like surprise) |

"Question" is therefore taken out of the affect label set. Training one
6-way classifier that mixes the two would teach the model that a wh-question
is an emotion. It would also make every confusion between "angry" and
"question" impossible to interpret.

## 2. What the current data can and cannot support

Both datasets used here (WLASL, ASL Citizen) provide **isolated signs in
citation form**: one sign per clip, labelled only with the gloss. Specifically:

- **No clip has an affect label or an NMM label.** The "Expectation of Facial
  Expression" table in the project breakdown (for example *Sorry + sad →
  remorseful*) describes how a sign *could* be produced. Those renderings are
  not in the data, so the table cannot serve as ground truth.
- **ASL Citizen** clips are self-recorded by community signers, who were asked to
  sign a prompted word; there was no emotional or question context. Most faces
  will be neutral. Labelling them after the fact by looking at the face would
  invent labels, not observe them.
- MediaPipe does detect a face in 99.9% of frames (dataset audit, `outputs/custom10/dataset_audit.md`).
  Face *detection* is therefore not the bottleneck. *Labels* are.

The landmark diagnosis (`scripts/diagnose_face_only.py`,
`outputs/custom10/face_only_diagnosis.json`) adds a further caution:
face-mesh features identify the **signer** with 79% accuracy (5-fold CV over
29 signers, chance 3.4%). A facial classifier trained on a small number of
people risks learning who they are rather than what their face is doing.

## 3. Candidate labelled datasets

The table records what would have to be true before each dataset could be
used. Licence terms change; anything marked *verify* must be confirmed from
the dataset's own page before download.

| Dataset | Task fit | Labels | Domain match | Access / licence | Verdict |
|---|---|---|---|---|---|
| FER2013 | affect | 7 basic emotions, 48×48 greyscale | Web images of non-signers; low resolution, no sign context | Released for a Kaggle challenge; redistribution terms unclear (*verify*) | Possible for an affect-only pilot; large domain gap |
| AffectNet | affect | 8 emotions + valence/arousal | In-the-wild photos of non-signers | Academic licence agreement, non-commercial (*verify*) | Best label quality for affect; needs an agreement and has a domain gap |
| RAF-DB | affect | 7 basic + compound | In-the-wild photos of non-signers | Request by agreement, non-commercial research (*verify*) | As AffectNet, smaller |
| CK+ | affect | 7 emotions on 327 posed sequences | Posed, lab setting, non-signers | Agreement required (*verify*) | Too small and posed to generalise to signers |
| ASLLRP / NCSLGR (Boston University) | **question marking** | Linguistic annotations of ASL sentences, including wh- and yes/no-question NMMs | **ASL, native signers** | Research access via the ASLLRP Data Access Interface (*verify terms*) | The only candidate that fits the question task. Sentence-level, not isolated signs, so it needs a separate pipeline |
| WLASL, ASL Citizen, How2Sign | — | Gloss / translation only | ASL | Already in use | No facial labels |

None of the affect datasets contains signers, and none contains a "question"
class. They could support an affect classifier evaluated *on their own
test sets*. They could not show that the classifier works on signers, because
there are no labelled signer faces to test it on.

## 4. Ethics and consent

- Self-recording a labelled facial dataset is **not** started. The supervisor
  notes say to continue with open-source data, and recording people's faces
  for emotion labelling may need ethics approval. Seek approval first.
- Third-party face datasets are still personal data. ASL Citizen's licence
  (Microsoft Research) restricts use to non-commercial research consistent
  with the participants' consent, forbids redistribution, and forbids
  publishing a substantial portion of the data. Any new dataset's terms must
  be read the same way before use. Confirm with the supervisor whether
  secondary use of a face dataset needs its own ethics review.

## 5. What would make each task scientifically evaluable

**Affect (minimum viable, if time allowed):**
1. Obtain AffectNet or RAF-DB under its licence.
2. Train on MediaPipe face blendshapes or landmarks (the same features the sign
   pipeline already extracts) and report macro-F1 and per-class recall on
   that dataset's held-out test set.
3. Report explicitly that no signer-domain evaluation exists. Do not show the
   output as "validated" in the prototype.

**Question marking:**
1. Obtain ASLLRP/NCSLGR annotations.
2. Define the unit (clip or time span) and the label set (yes/no, wh, none).
3. Split by signer, train, and report macro-F1 and a confusion matrix.
4. Only then evaluate whether the marker output helps sign interpretation.

Neither path fits the remaining Capstone 2 timeline (deadline 14 November
2026) next to the required modality and CNN-vs-Transformer comparisons, which
take priority (RQ1, RQ2).

## 6. Decision and next steps

- **Implemented:** the separation of the two tasks in code
  (`src/facial_analysis.py`). Every prediction response carries both tasks
  with `status: not_available`, `validated: false`, `prediction: null` and the
  reason, and the web page shows them in their own panel, apart from the sign
  prediction. Tests: `tests/test_app.py`.
- **Not implemented:** any facial classifier. No labels were invented, and no
  ground truth was inferred from facial landmarks.
- **Done afterwards (2026-10-29):** step (1) below, as a FER-2013 pilot
  (`docs/fer2013_results.md`). Pixels rather than landmarks were used (§5 step
  2 suggested landmarks), because FER-2013 is 48×48 greyscale. MediaPipe still
  finds a face mesh in 91% of a 500-image sample, so a landmark variant stays
  possible. The pilot does not change the conclusion of §3: there is still no
  signer-domain evaluation.
- **Next steps (future work):** (1) ask the supervisor whether an affect-only
  pilot on a licensed FER dataset is wanted as a stretch goal; (2) request
  ASLLRP access for the question task; (3) if self-recording is ever
  approved, record *sentences* with prompted questions and affect, annotated
  by an ASL-fluent person, not isolated citation-form signs.

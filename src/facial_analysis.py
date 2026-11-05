"""Status of the two facial tasks the project brief proposes, kept separate
from sign prediction and from each other:

* affect      - emotional facial expression (happy, angry, sad, fear, disgust)
* question    - grammatical question marking (a linguistic non-manual
                signal - brow raise/furrow, head tilt - not an emotion)

Neither has a validated classifier: no labelled data compatible with this
project is available (see docs/facial_tasks_feasibility.md). Until a task
has passed a separate evaluation, it is reported here as unavailable with
the reason, and callers (src/inference.py, app.py) show that instead of a
label. Nothing in this module infers an expression from landmarks.

To enable a task later, a trained model must be registered here together
with the path of its evaluation report; `validated` is never set by code.

Affect has one such model: the FER-2013 pilot (EXPERIMENTAL_AFFECT,
src/facial_affect.py, docs/fer2013_results.md). It is on by default in the
website (config.WEBSITE_FACIAL_AFFECT_ENABLED) and off by default elsewhere
(config.FACIAL_AFFECT_ENABLED). Only when it runs does a result's affect
entry become `status: experimental` with a label and scores, still
`validated: False` because it has never been evaluated on signers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from src import fer_labels

FEASIBILITY_DOC = "docs/facial_tasks_feasibility.md"
FER2013_REPORT = "docs/fer2013_results.md"


@dataclass(frozen=True)
class FacialTaskStatus:
    task: str
    label_set: tuple[str, ...]
    available: bool
    validated: bool
    reason: str
    evaluation_report: str | None = None

    def to_json(self) -> dict:
        return asdict(self)


FACIAL_TASKS: dict[str, FacialTaskStatus] = {
    "affect": FacialTaskStatus(
        task="affect",
        label_set=("happy", "angry", "sad", "fear", "disgust"),
        available=False,
        validated=False,
        reason=(
            "No validated affect classifier: WLASL and ASL Citizen carry no expression labels, and general "
            "facial-expression datasets are posed non-signing faces from a different domain. "
            f"See {FEASIBILITY_DOC}."
        ),
    ),
    "question": FacialTaskStatus(
        task="question",
        label_set=("yes_no_question", "wh_question", "none"),
        available=False,
        validated=False,
        reason=(
            "No validated question-marker classifier: question marking is grammatical and needs sign-language "
            "annotations of non-manual markers, which the datasets used here do not have. "
            f"See {FEASIBILITY_DOC}."
        ),
    ),
}


EXPERIMENTAL_AFFECT = FacialTaskStatus(
    task="affect",
    label_set=fer_labels.AFFECT_LABELS,
    available=True,
    validated=False,
    reason=(
        "Experimental: trained on FER-2013 (posed/web photos of non-signers, 5 of its 7 classes) and never "
        "evaluated on signing. ASL grammar moves the face too - a yes/no-question brow raise can read as "
        "'surprise' and a wh-question brow furrow as 'angry'. Not used by the sign prediction. "
        f"See {FER2013_REPORT}."
    ),
    evaluation_report=FER2013_REPORT,
)


def facial_outputs(affect: dict | None = None) -> dict[str, dict]:
    """What a prediction response reports for the facial tasks. Without an
    `affect` entry (the default: the experimental stage is off) this is
    status only - never a label or a score."""
    outputs = {name: {"status": "not_available", **status.to_json(), "prediction": None} for name, status in FACIAL_TASKS.items()}
    if affect is not None:
        outputs["affect"] = affect
    return outputs


def experimental_affect_output(
    scores: dict[str, float] | None, frames_sampled: int, frames_with_face: int, model_name: str, seconds: float
) -> dict:
    """The affect entry when the experimental stage ran on a clip. `scores`
    None = no face found in any sampled frame, so no label."""
    prediction = max(scores, key=scores.get) if scores else None
    return {
        "status": "experimental",
        **EXPERIMENTAL_AFFECT.to_json(),
        "prediction": prediction,
        "scores": scores,
        "frames_sampled": frames_sampled,
        "frames_with_face": frames_with_face,
        "model": model_name,
        "seconds": seconds,
    }


def affect_unavailable_output(reason: str) -> dict:
    """The affect entry when the stage is switched on but could not run."""
    return {"status": "not_available", **FACIAL_TASKS["affect"].to_json(), "reason": reason, "prediction": None}

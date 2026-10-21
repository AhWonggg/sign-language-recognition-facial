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
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

FEASIBILITY_DOC = "docs/facial_tasks_feasibility.md"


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


def facial_outputs() -> dict[str, dict]:
    """What a prediction response reports for the facial tasks. With no
    validated model this is status only - never a label or a score."""
    return {name: {"status": "not_available", **status.to_json(), "prediction": None} for name, status in FACIAL_TASKS.items()}

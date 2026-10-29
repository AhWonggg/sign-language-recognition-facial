"""Authoritative label mapping for the FER-2013 facial-affect pilot
(docs/fer2013_results.md).

FER-2013 has seven classes, one folder each per split. The pilot keeps five
of them and drops Fear and Disgust; those images are excluded from training
and evaluation, never remapped to another class. The project brief's affect
set was happy, angry, sad, fear and disgust - this is a documented deviation:
Disgust has 436 train / 55 test images, Neutral is needed because most signer
faces are neutral, and Surprise is kept (with the warning that a yes/no
question's brow raise looks like surprise - docs/facial_tasks_feasibility.md).

Class ids are the index into AFFECT_LABELS (alphabetical, fixed). Every
checkpoint stores this tuple, and src/facial_analysis.py reads it from here.
This module has no project imports so it can run on the GPU host as-is.
"""

from __future__ import annotations

# Folder names exactly as they appear under train/, val/ and test/.
SOURCE_CLASSES: tuple[str, ...] = ("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise")
EXCLUDED_SOURCE_CLASSES: tuple[str, ...] = ("Disgust", "Fear")

AFFECT_LABELS: tuple[str, ...] = ("angry", "happy", "neutral", "sad", "surprise")
LABEL_TO_ID: dict[str, int] = {label: i for i, label in enumerate(AFFECT_LABELS)}
NUM_CLASSES = len(AFFECT_LABELS)

SPLITS: tuple[str, ...] = ("train", "val", "test")


def source_class_to_label(source_class: str) -> str | None:
    """'Happy' -> 'happy'; an excluded class -> None. An unknown folder name
    raises, so a renamed or extra folder can't slip in silently."""
    if source_class not in SOURCE_CLASSES:
        raise ValueError(f"unknown FER-2013 class folder: {source_class!r}")
    if source_class in EXCLUDED_SOURCE_CLASSES:
        return None
    return source_class.lower()


def source_class_to_id(source_class: str) -> int | None:
    label = source_class_to_label(source_class)
    return None if label is None else LABEL_TO_ID[label]

"""Target vocabulary for the current system: ten ASL signs, and the explicit
mapping from each source dataset's own annotation to them.

Two sources feed this vocabulary and they do not label things the same way:

* WLASL labels an instance with a lower-case English gloss plus a
  `variation_id`. One gloss can cover several different signs (the index's
  variation_id separates them), so a gloss match alone is not enough.
* ASL Citizen labels a clip with an upper-case ASL-LEX gloss and an ASL-LEX
  code (e.g. WHAT1 / D_02_094). Different signs for the same English word get
  different numbered glosses and codes.

A source annotation is mapped to a target word only when it is listed here.
Anything else is left out and reported with a reason by
scripts/build_custom10_dataset.py - nothing is substituted silently. Both
sources are American Sign Language corpora; no clip from another sign
language is mapped.

The variant choices below were made by comparing frames of the clips (see
docs/PROJECT_DOCUMENTATION.md §4.2, "Vocabulary mapping and exclusions"). They are a best effort by a
non-signer and should be confirmed by someone fluent in ASL.
"""

from __future__ import annotations

from dataclasses import dataclass

SOURCE_WLASL = "WLASL"
SOURCE_ASL_CITIZEN = "ASL_Citizen"
SOURCE_SELF_RECORDED = "self_recorded"

# Class order is fixed: class_id == index in this tuple, everywhere.
TARGET_WORDS: tuple[str, ...] = ("sorry", "what", "really", "ok", "fine", "wow", "no", "stop", "come", "go")
LABEL_TO_ID: dict[str, int] = {word: i for i, word in enumerate(TARGET_WORDS)}
ID_TO_LABEL: dict[str, str] = {str(i): word for word, i in LABEL_TO_ID.items()}

# What the UI shows. The class label stays "ok" because that is the gloss both
# source datasets use; "Okay" is only its display form.
DISPLAY_NAMES: dict[str, str] = {
    "sorry": "Sorry",
    "what": "What",
    "really": "Really",
    "ok": "Okay",
    "fine": "Fine",
    "wow": "Wow",
    "no": "No",
    "stop": "Stop",
    "come": "Come",
    "go": "Go",
}


@dataclass(frozen=True)
class GlossRule:
    target: str
    # WLASL: accepted variation_id values. ASL Citizen: accepted ASL-LEX codes.
    accepted_variants: frozenset[str]
    note: str = ""


# gloss as written in WLASL_v0.3.json -> rule
WLASL_RULES: dict[str, GlossRule] = {
    "sorry": GlossRule("sorry", frozenset({"0"})),
    "what": GlossRule(
        "what",
        frozenset({"0"}),
        "variation 0 = index finger drawn across the open palm, the same sign as ASL Citizen WHAT1. "
        "variation 1 = both palms up, shaken (ASL Citizen WHAT2) - a different sign, not mapped.",
    ),
    "really": GlossRule("really", frozenset({"0"})),
    "ok": GlossRule("ok", frozenset({"0"}), "fingerspelled O-K. WLASL has no 'okay' gloss."),
    "fine": GlossRule(
        "fine",
        frozenset({"0"}),
        "variation 0 = open hand, thumb to chest (ASL Citizen FINE1). variation 1 is a two-handed sign "
        "that does not match it, not mapped.",
    ),
    "wow": GlossRule("wow", frozenset({"0"})),
    "no": GlossRule("no", frozenset({"0"})),
    "stop": GlossRule("stop", frozenset({"0"})),
    "come": GlossRule("come", frozenset({"0"})),
    "go": GlossRule("go", frozenset({"0"}), "variation 1 exists in the index but no clip of it is in this dataset."),
}

# ASL-LEX gloss as written in ASL Citizen's split CSVs -> rule
ASL_CITIZEN_RULES: dict[str, GlossRule] = {
    "SORRY": GlossRule("sorry", frozenset({"C_01_020"})),
    "WHAT1": GlossRule("what", frozenset({"D_02_094"}), "index finger across palm; see WLASL_RULES['what']."),
    "REALLY": GlossRule("really", frozenset({"B_02_021"})),
    "OK": GlossRule("ok", frozenset({"F_03_080"})),
    "FINE1": GlossRule("fine", frozenset({"C_01_043"})),
    "WOW": GlossRule("wow", frozenset({"F_01_002"})),
    "NO": GlossRule("no", frozenset({"C_03_041"})),
    "STOP": GlossRule("stop", frozenset({"D_01_010"})),
    "COME": GlossRule("come", frozenset({"C_03_074"})),
    "GO": GlossRule("go", frozenset({"C_03_056"})),
}

# Source glosses that look related to a target word but are deliberately NOT
# mapped, with the reason. Used for reporting only.
NOT_MAPPED: dict[str, dict[str, str]] = {
    SOURCE_ASL_CITIZEN: {
        "WHAT2": "different sign for 'what' (palms up); kept out so the class holds one sign",
        "FINE2": "separate ASL-LEX entry (D_02_067) from FINE1; not merged without confirmation",
        "WHATFOR1": "different lexical item (what-for)",
        "WHATFOR2": "different lexical item (what-for)",
        "WHATFOR3": "different lexical item (what-for)",
        "WHATEVER": "different lexical item",
        "COMEHERE": "different lexical item (come-here)",
        "COMEOUT": "different lexical item",
        "GOAHEAD": "different lexical item (go-ahead)",
        "GOTHROUGH": "different lexical item",
        "GOBACKANDFORTH": "different lexical item",
        "GOTOJAIL": "different lexical item",
        "WILLGO": "different lexical item",
        "LETGO": "different lexical item",
        "REALLYINTO": "different lexical item",
        "ALRIGHT": "related meaning to 'okay' but a different sign; 'ok' maps to OK only",
        "SURE": "related meaning to 'really'/'okay' but a different sign",
        "TRUE": "related meaning to 'really' but a separate ASL-LEX entry",
        "NOT": "negation, but a different sign from NO",
        "NONE": "different lexical item",
        "NOBIGDEAL": "different lexical item",
        "STOPWATCH": "different lexical item",
    },
    SOURCE_WLASL: {
        "come here": "different gloss (come-here)",
        "true": "related meaning to 'really' but a different gloss",
        "real": "related meaning to 'really' but a different gloss",
    },
}

_RULES = {SOURCE_WLASL: WLASL_RULES, SOURCE_ASL_CITIZEN: ASL_CITIZEN_RULES}


def map_annotation(source: str, gloss: str, variant: str | None) -> tuple[str | None, str]:
    """Maps one source annotation to a target word.

    Returns (target_word, "") when the mapping is supported, otherwise
    (None, reason). `variant` is WLASL's variation_id or ASL Citizen's
    ASL-LEX code; a missing variant is treated as unsupported rather than
    assumed to be the accepted one."""
    rules = _RULES.get(source)
    if rules is None:
        return None, f"unknown source {source!r}"
    rule = rules.get(gloss)
    if rule is None:
        reason = NOT_MAPPED.get(source, {}).get(gloss, "gloss is not in the target vocabulary")
        return None, f"gloss {gloss!r} not mapped: {reason}"
    if variant is None or str(variant) == "":
        return None, f"gloss {gloss!r}: variant unknown, cannot confirm it is the accepted sign"
    if str(variant) not in rule.accepted_variants:
        accepted = ", ".join(sorted(rule.accepted_variants))
        return None, f"gloss {gloss!r} variant {variant} is a different sign (accepted: {accepted})"
    return rule.target, ""


def display_name(label: str) -> str:
    return DISPLAY_NAMES.get(label, label)

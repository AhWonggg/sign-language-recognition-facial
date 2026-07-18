"""Filters How2Sign sentence-level annotations down to a short,
category-balanced subset suitable for an ASL facial-expression FYP.

Input:  data/annotations/how2sign_realigned_train.csv (tab-separated)
Output: data/metadata/selected_sentences.csv

Usage:
    python -m src.preprocessing.filter_how2sign
    python -m src.preprocessing.filter_how2sign --min-words 3 --max-words 8 --max-per-category 300
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import pandas as pd

from src import config

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# --- Configurable selection rules (Part 3) ----------------------------------
# Override any of these from the CLI instead of editing the source.
MIN_WORDS = 3
MAX_WORDS = 10
MAX_SAMPLES_PER_CATEGORY = 500
MAX_COMMAS = 2  # crude proxy for "compound / academic explanation" sentences
RANDOM_SEED = 42

DEFAULT_INPUT = config.DATA_ANNOTATIONS_DIR / "how2sign_realigned_train.csv"
DEFAULT_OUTPUT = config.DATA_METADATA_DIR / "selected_sentences.csv"

REQUIRED_COLUMNS = [
    "VIDEO_ID",
    "VIDEO_NAME",
    "SENTENCE_ID",
    "SENTENCE_NAME",
    "START_REALIGNED",
    "END_REALIGNED",
    "SENTENCE",
]

OUTPUT_COLUMNS = [
    "VIDEO_ID",
    "VIDEO_NAME",
    "START_REALIGNED",
    "END_REALIGNED",
    "SENTENCE",
    "CATEGORY",
    "WORD_COUNT",
]

# Category keyword sets, matched against whole word tokens. classify_sentence
# checks these in a fixed priority order (question > negative > positive),
# since a sentence can trip more than one set at once, e.g. "Don't you like
# it?" should read as QUESTION, and "I don't like it" as NEGATIVE, not
# POSITIVE just because it contains "like".
QUESTION_KEYWORDS = {"what", "where", "when", "why", "who", "how", "do", "are", "is", "can", "have"}
QUESTION_FOLLOW_UP = {"you", "your", "i", "we"}  # disambiguates a wh-/aux word that isn't a question
NEGATIVE_KEYWORDS = {"bad", "hate", "don't", "no", "angry", "wrong"}
POSITIVE_KEYWORDS = {"like", "love", "good", "happy", "great", "nice"}

CATEGORY_QUESTION = "QUESTION"
CATEGORY_NEGATIVE = "NEGATIVE"
CATEGORY_POSITIVE = "POSITIVE"
CATEGORY_NEUTRAL = "NEUTRAL"


def load_annotations(csv_path: Path | str) -> pd.DataFrame:
    """Loads the How2Sign realigned annotation file.

    How2Sign ships these as *tab*-separated despite the .csv extension, so
    this tries tab first and falls back to comma if that yields a single
    column (i.e. the wrong delimiter was used).
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {csv_path}\n"
            "Download how2sign_realigned_train.csv from the How2Sign release "
            "and place it at this path — it is not fetched automatically."
        )

    df = pd.read_csv(csv_path, sep="\t")
    if df.shape[1] == 1:
        df = pd.read_csv(csv_path, sep=",")

    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(
            f"Annotation file is missing expected columns: {sorted(missing)}. "
            f"Found columns: {list(df.columns)}"
        )

    df = df.dropna(subset=["SENTENCE"]).copy()
    df["SENTENCE"] = df["SENTENCE"].astype(str).str.strip()
    df = df[df["SENTENCE"] != ""]
    logger.info("Loaded %d annotated sentences from %s", len(df), csv_path)
    return df


def tokenize(sentence: str) -> list[str]:
    """Lowercase word tokens, punctuation stripped but apostrophes kept
    (so contractions like "don't" survive as one token)."""
    return re.findall(r"[a-z']+", sentence.lower())


def classify_sentence(sentence: str) -> str:
    """Assigns one of QUESTION / NEGATIVE / POSITIVE / NEUTRAL, in that
    priority order (see module docstring for why order matters)."""
    tokens = tokenize(sentence)
    if not tokens:
        return CATEGORY_NEUTRAL

    is_question = sentence.strip().endswith("?") or (
        tokens[0] in QUESTION_KEYWORDS and any(t in QUESTION_FOLLOW_UP for t in tokens[1:4])
    )
    if is_question:
        return CATEGORY_QUESTION

    token_set = set(tokens)
    if token_set & NEGATIVE_KEYWORDS:
        return CATEGORY_NEGATIVE
    if token_set & POSITIVE_KEYWORDS:
        return CATEGORY_POSITIVE
    return CATEGORY_NEUTRAL


def is_simple_sentence(sentence: str, max_commas: int) -> bool:
    """Crude proxy for 'not a compound / academic explanation' sentence:
    caps how many comma-separated clauses it may contain."""
    return sentence.count(",") <= max_commas


def filter_by_length(df: pd.DataFrame, min_words: int, max_words: int) -> pd.DataFrame:
    df = df.copy()
    df["WORD_COUNT"] = df["SENTENCE"].str.split().apply(len)
    filtered = df[(df["WORD_COUNT"] >= min_words) & (df["WORD_COUNT"] <= max_words)]
    logger.info("Length filter %d-%d words: %d -> %d rows", min_words, max_words, len(df), len(filtered))
    return filtered


def filter_simple_sentences(df: pd.DataFrame, max_commas: int) -> pd.DataFrame:
    filtered = df[df["SENTENCE"].apply(is_simple_sentence, max_commas=max_commas)]
    logger.info("Complexity filter (<=%d commas): %d -> %d rows", max_commas, len(df), len(filtered))
    return filtered


def assign_categories(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["CATEGORY"] = df["SENTENCE"].apply(classify_sentence)
    return df


def balance_categories(df: pd.DataFrame, max_per_category: int, seed: int) -> pd.DataFrame:
    """Caps each category at max_per_category, sampled without replacement.
    Categories with fewer rows than the cap are kept in full."""
    parts = []
    for _category, group in df.groupby("CATEGORY"):
        if len(group) > max_per_category:
            group = group.sample(n=max_per_category, random_state=seed)
        parts.append(group)
    balanced = pd.concat(parts).sort_values(["VIDEO_ID", "START_REALIGNED"]).reset_index(drop=True)
    logger.info("Balanced to <=%d per category: %d -> %d rows", max_per_category, len(df), len(balanced))
    return balanced


def select_sentences(
    df: pd.DataFrame,
    min_words: int = MIN_WORDS,
    max_words: int = MAX_WORDS,
    max_commas: int = MAX_COMMAS,
    max_per_category: int = MAX_SAMPLES_PER_CATEGORY,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Runs the full filtering strategy (Part 2) and returns the selection."""
    df = filter_by_length(df, min_words, max_words)
    df = filter_simple_sentences(df, max_commas)
    df = assign_categories(df)
    df = balance_categories(df, max_per_category, seed)
    return df[OUTPUT_COLUMNS]


def save_selection(df: pd.DataFrame, output_path: Path | str) -> None:
    output_path = Path(output_path)
    if df.empty:
        raise ValueError("No sentences survived filtering — loosen MIN_WORDS/MAX_WORDS/MAX_COMMAS.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved %d selected sentences to %s", len(df), output_path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter How2Sign sentences for an ASL facial-expression FYP")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--min-words", type=int, default=MIN_WORDS)
    parser.add_argument("--max-words", type=int, default=MAX_WORDS)
    parser.add_argument("--max-commas", type=int, default=MAX_COMMAS)
    parser.add_argument("--max-per-category", type=int, default=MAX_SAMPLES_PER_CATEGORY)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    df = load_annotations(args.input)
    selected = select_sentences(
        df,
        min_words=args.min_words,
        max_words=args.max_words,
        max_commas=args.max_commas,
        max_per_category=args.max_per_category,
        seed=args.seed,
    )
    save_selection(selected, args.output)
    print(selected["CATEGORY"].value_counts())


if __name__ == "__main__":
    main()

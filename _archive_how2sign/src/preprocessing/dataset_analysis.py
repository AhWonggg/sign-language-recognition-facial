"""Generates summary statistics and charts for the filtered How2Sign
selection produced by filter_how2sign.py.

Input:  data/metadata/selected_sentences.csv
Output: reports/preprocessing/dataset_analysis/ (histogram, category
        chart, vocabulary chart, summary.txt)

Usage:
    python -m src.preprocessing.dataset_analysis
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src import config

DEFAULT_INPUT = config.DATA_METADATA_DIR / "selected_sentences.csv"
DEFAULT_OUTPUT_DIR = config.DATASET_REPORT_DIR

TOP_N_WORDS = 20
# Generic function words excluded from the vocabulary chart; pronouns like
# "you"/"your" are kept since direct address matters for ASL phrasing.
STOPWORDS = {
    "the", "a", "an", "and", "to", "of", "in", "on", "that", "this",
    "is", "it", "so", "for", "with", "as", "at", "be",
}

# Fixed-order categorical palette (validated for CVD-safe adjacent pairs).
CATEGORY_COLORS = {
    "QUESTION": "#2a78d6",
    "POSITIVE": "#008300",
    "NEGATIVE": "#e87ba4",
    "NEUTRAL": "#eda100",
}
SEQUENTIAL_BLUE = "#2a78d6"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"


def load_selection(csv_path: Path | str) -> pd.DataFrame:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Selected-sentence file not found: {csv_path}\n"
            "Run `python -m src.preprocessing.filter_how2sign` first."
        )
    return pd.read_csv(csv_path)


def _style_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def compute_summary(df: pd.DataFrame) -> dict:
    return {
        "total_samples": len(df),
        "category_counts": df["CATEGORY"].value_counts().to_dict(),
        "word_count_mean": round(df["WORD_COUNT"].mean(), 2),
        "word_count_min": int(df["WORD_COUNT"].min()),
        "word_count_max": int(df["WORD_COUNT"].max()),
    }


def top_vocabulary(df: pd.DataFrame, top_n: int = TOP_N_WORDS) -> list[tuple[str, int]]:
    counts: Counter[str] = Counter()
    for sentence in df["SENTENCE"].astype(str):
        for word in re.findall(r"[a-z']+", sentence.lower()):
            if word not in STOPWORDS:
                counts[word] += 1
    return counts.most_common(top_n)


def plot_length_histogram(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    bins = range(int(df["WORD_COUNT"].min()), int(df["WORD_COUNT"].max()) + 2)
    ax.hist(df["WORD_COUNT"], bins=bins, color=SEQUENTIAL_BLUE, edgecolor=SURFACE, linewidth=1.5, align="left")
    ax.set_title("Sentence length distribution", color=INK, fontsize=13, loc="left")
    ax.set_xlabel("Word count", color=MUTED)
    ax.set_ylabel("Number of sentences", color=MUTED)
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_category_distribution(df: pd.DataFrame, output_path: Path) -> None:
    counts = df["CATEGORY"].value_counts()
    colors = [CATEGORY_COLORS.get(cat, MUTED) for cat in counts.index]

    fig, ax = plt.subplots(figsize=(6, 4.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    bars = ax.bar(counts.index, counts.to_numpy(), color=colors, width=0.6)
    ax.bar_label(bars, color=INK, fontsize=9, padding=3)
    ax.set_title("Selected sentences per category", color=INK, fontsize=13, loc="left")
    ax.set_ylabel("Sentence count", color=MUTED)
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_top_vocabulary(word_counts: list[tuple[str, int]], output_path: Path) -> None:
    words = [w for w, _ in word_counts][::-1]
    counts = [c for _, c in word_counts][::-1]

    fig, ax = plt.subplots(figsize=(7, 6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.barh(words, counts, color=SEQUENTIAL_BLUE, height=0.65)
    ax.set_title(f"Top {len(words)} vocabulary words", color=INK, fontsize=13, loc="left")
    ax.set_xlabel("Occurrences", color=MUTED)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def write_summary_report(summary: dict, word_counts: list[tuple[str, int]], output_path: Path) -> None:
    lines = [
        "How2Sign selected-sentence dataset report",
        "=" * 42,
        f"Total samples: {summary['total_samples']}",
        f"Word count: mean={summary['word_count_mean']}, "
        f"min={summary['word_count_min']}, max={summary['word_count_max']}",
        "",
        "Samples per category:",
    ]
    for category, count in summary["category_counts"].items():
        lines.append(f"  {category:<10} {count}")
    lines.append("")
    lines.append(f"Top {len(word_counts)} vocabulary words:")
    for word, count in word_counts:
        lines.append(f"  {word:<12} {count}")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Report stats/charts for the filtered How2Sign selection")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_selection(args.input)
    summary = compute_summary(df)
    word_counts = top_vocabulary(df)

    plot_length_histogram(df, output_dir / "sentence_length_histogram.png")
    plot_category_distribution(df, output_dir / "category_distribution.png")
    plot_top_vocabulary(word_counts, output_dir / "top_vocabulary.png")
    write_summary_report(summary, word_counts, output_dir / "summary.txt")

    print(f"Report written to {output_dir}")
    print(summary)


if __name__ == "__main__":
    main()

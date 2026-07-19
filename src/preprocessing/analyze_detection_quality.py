"""Milestone 3, Phase 4: quantitative analysis of MediaPipe face-detection
quality across the dataset, using the `detection_rate` / frame counts
already carried by the master manifest (data/metadata/facial_dataset_manifest.csv).

Detection-quality bands (config.DETECTION_QUALITY_BANDS) are a reporting lens
only - they never delete or reclassify a sample by themselves. Actual
exclusion is decided in validate_facial_dataset.py's documented rule (a
sample needs BOTH a critically low rate AND too few real detections to be
excluded); this script's job is purely descriptive: how much of the dataset
sits in each band, and whether low-detection samples still carry enough
frames to be useful.

Input:  data/metadata/facial_dataset_manifest.csv
Output: reports/preprocessing/facial_detection_quality_analysis.csv
        reports/preprocessing/facial_detection_quality_summary.txt
        outputs/milestone3/detection_rate_distribution.png
        outputs/milestone3/sequence_length_distribution.png
        outputs/milestone3/detection_rate_by_sequence_length.png

Usage:
    python -m src.preprocessing.analyze_detection_quality
"""

from __future__ import annotations

import argparse
import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.preprocessing.build_facial_dataset import load_master_manifest

# Ordered green -> red status ramp for the 5 quality bands (excellent..critical).
_BAND_COLORS = {
    "excellent": "#2E7D32",
    "good": "#66BB6A",
    "moderate": "#FDD835",
    "poor": "#FB8C00",
    "critical": "#E53935",
}
_HIST_COLOR = "#4C78A8"
_FIG_FACE = "#FFFFFF"


def assign_quality_band(rate: float, bands: list[tuple[str, float]] = config.DETECTION_QUALITY_BANDS) -> str:
    for name, lower in bands:
        if rate >= lower:
            return name
    return bands[-1][0]


def build_analysis_table(manifest: pd.DataFrame) -> pd.DataFrame:
    df = manifest.copy()
    df["quality_band"] = df["detection_rate"].apply(assign_quality_band)
    df["flagged_low_detection"] = df["detection_rate"] < config.MIN_DETECTION_RATE
    cols = [
        "sample_id",
        "clip_id",
        "number_of_frames",
        "face_detected_frames",
        "missing_face_frames",
        "detection_rate",
        "quality_band",
        "flagged_low_detection",
        "quality_status",
    ]
    return df[cols]


def compute_statistics(df: pd.DataFrame) -> dict:
    rates = df["detection_rate"].to_numpy(dtype=float)
    stats = {
        "total_samples": len(df),
        "total_frames": int(df["number_of_frames"].sum()),
        "total_detected_frames": int(df["face_detected_frames"].sum()),
        "total_missing_frames": int(df["missing_face_frames"].sum()),
        "mean_detection_rate": float(np.mean(rates)),
        "median_detection_rate": float(np.median(rates)),
        "std_detection_rate": float(np.std(rates)),
        "min_detection_rate": float(np.min(rates)),
        "max_detection_rate": float(np.max(rates)),
        "percentiles": {p: float(np.percentile(rates, p)) for p in (1, 5, 10, 25, 50, 75, 90, 95, 99)},
        "band_counts": df["quality_band"].value_counts().to_dict(),
    }
    return stats


def analyze_low_detection_samples(df: pd.DataFrame) -> pd.DataFrame:
    """Sequence-length profile of flagged low-detection samples: are they
    still long enough (in raw frame count and in *detected* frame count) to
    be useful, independent of the rate itself."""
    low = df[df["flagged_low_detection"]].copy()
    if low.empty:
        return low
    return low.sort_values("detection_rate")[
        ["sample_id", "number_of_frames", "face_detected_frames", "detection_rate", "quality_status"]
    ]


def plot_detection_rate_distribution(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=_FIG_FACE)
    ax.hist(df["detection_rate"], bins=30, color=_HIST_COLOR, edgecolor="white", linewidth=0.5)
    for name, lower in config.DETECTION_QUALITY_BANDS:
        if lower <= 0:
            continue
        ax.axvline(lower, color="#999999", linestyle="--", linewidth=1)
    ax.set_xlabel("Detection rate")
    ax.set_ylabel("Number of samples")
    ax.set_title("Face-detection rate distribution (872 samples)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_sequence_length_distribution(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=_FIG_FACE)
    ax.hist(df["number_of_frames"], bins=40, color=_HIST_COLOR, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Sequence length (frames)")
    ax.set_ylabel("Number of samples")
    ax.set_title("Clip sequence-length distribution")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_detection_rate_by_sequence_length(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5), facecolor=_FIG_FACE)
    band_order = [name for name, _ in config.DETECTION_QUALITY_BANDS]
    for band in band_order:
        subset = df[df["quality_band"] == band]
        if subset.empty:
            continue
        ax.scatter(
            subset["number_of_frames"],
            subset["detection_rate"],
            s=14,
            color=_BAND_COLORS[band],
            label=band,
            alpha=0.75,
            linewidths=0,
        )
    ax.set_xlabel("Sequence length (frames)")
    ax.set_ylabel("Detection rate")
    ax.set_title("Detection rate vs. sequence length")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.2)
    ax.legend(title="Quality band", frameon=False, loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_summary(stats: dict, low_detection: pd.DataFrame, summary_path: Path) -> None:
    lines: list[str] = []
    lines.append("=== Facial Detection Quality Analysis (Phase 4) ===")
    lines.append(f"Generated: {datetime.datetime.now().isoformat(timespec='seconds')}")
    lines.append("")
    lines.append(f"Total samples: {stats['total_samples']}")
    lines.append(f"Total frames: {stats['total_frames']}")
    lines.append(f"Total detected frames: {stats['total_detected_frames']}")
    lines.append(f"Total missing-face frames: {stats['total_missing_frames']}")
    lines.append("")
    lines.append("--- Detection-rate statistics ---")
    lines.append(f"mean:   {stats['mean_detection_rate']:.4f}")
    lines.append(f"median: {stats['median_detection_rate']:.4f}")
    lines.append(f"std:    {stats['std_detection_rate']:.4f}")
    lines.append(f"min:    {stats['min_detection_rate']:.4f}")
    lines.append(f"max:    {stats['max_detection_rate']:.4f}")
    lines.append("")
    lines.append("--- Percentiles ---")
    for p, v in stats["percentiles"].items():
        lines.append(f"  p{p}: {v:.4f}")
    lines.append("")
    lines.append(f"--- Quality bands (config.DETECTION_QUALITY_BANDS) ---")
    for name, lower in config.DETECTION_QUALITY_BANDS:
        count = stats["band_counts"].get(name, 0)
        lines.append(f"  {name} (>= {lower:.0%}): {count} samples ({count / stats['total_samples']:.1%})")
    lines.append("")
    lines.append(f"--- Low-detection samples (rate < {config.MIN_DETECTION_RATE:.0%}) ---")
    lines.append(f"Count: {len(low_detection)}")
    if not low_detection.empty:
        lines.append(
            "Sequence-length profile (raw frames / detected frames), sorted by ascending rate:"
        )
        for _, r in low_detection.iterrows():
            lines.append(
                f"  {r['sample_id']}: rate={r['detection_rate']:.4f} "
                f"frames={int(r['number_of_frames'])} detected_frames={int(r['face_detected_frames'])} "
                f"quality_status={r['quality_status']}"
            )
    lines.append("")
    lines.append(
        "Detection quality and file corruption are treated as separate concerns: a low "
        "detection rate is flagged here for review, but only excluded in "
        "validate_facial_dataset.py when the documented critical-rate + minimum-detected-frames "
        "rule is met (see that script's module docstring)."
    )

    summary_path = Path(summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze facial-detection quality across the dataset")
    parser.add_argument("--manifest", default=str(config.FACIAL_DATASET_MANIFEST_PATH))
    parser.add_argument("--no-plots", action="store_true", help="Skip PNG generation")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = load_master_manifest(Path(args.manifest))

    df = build_analysis_table(manifest)
    df.to_csv(config.FACIAL_DETECTION_QUALITY_ANALYSIS_PATH, index=False)

    stats = compute_statistics(df)
    low_detection = analyze_low_detection_samples(df)
    write_summary(stats, low_detection, config.FACIAL_DETECTION_QUALITY_SUMMARY_PATH)

    if not args.no_plots:
        plot_detection_rate_distribution(df, config.OUTPUTS_MILESTONE3_DIR / "detection_rate_distribution.png")
        plot_sequence_length_distribution(df, config.OUTPUTS_MILESTONE3_DIR / "sequence_length_distribution.png")
        plot_detection_rate_by_sequence_length(
            df, config.OUTPUTS_MILESTONE3_DIR / "detection_rate_by_sequence_length.png"
        )

    print(f"Analyzed {stats['total_samples']} samples")
    print(
        f"mean={stats['mean_detection_rate']:.1%} median={stats['median_detection_rate']:.1%} "
        f"min={stats['min_detection_rate']:.1%} max={stats['max_detection_rate']:.1%}"
    )
    print(f"Band counts: {stats['band_counts']}")
    print(f"Analysis CSV: {config.FACIAL_DETECTION_QUALITY_ANALYSIS_PATH}")
    print(f"Summary: {config.FACIAL_DETECTION_QUALITY_SUMMARY_PATH}")


if __name__ == "__main__":
    main()

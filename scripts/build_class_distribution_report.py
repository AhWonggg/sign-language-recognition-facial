"""Builds a per-class distribution report over the extracted WLASL100 corpus
(dataset/metadata/full_extraction_log.csv, overall_status in {ok,
ok_face_flagged}) ahead of multimodal split preparation.

Does not touch dataset/videos or dataset/processed - reads existing
extraction/metadata CSVs and the WLASL100 class-id mapping only.

Usage:
    python scripts/build_class_distribution_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

NSLT_100_PATH = config.PROJECT_ROOT / "code" / "I3D" / "preprocess" / "nslt_100.json"
EXTRACTION_LOG_CSV = config.DATA_METADATA_DIR / "full_extraction_log.csv"
METADATA_CSV = config.DATA_METADATA_DIR / "wlasl_metadata_updated.csv"

OUT_CSV = config.PREPROCESSING_REPORTS_DIR / "class_distribution_report.csv"
OUT_PNG = config.PREPROCESSING_REPORTS_DIR / "class_distribution.png"

LOW_DATA_MAX = 2
NO_VAL_MAX = 4

# dataviz reference palette (light mode) - see .claude skill "dataviz"
COLOR_SURFACE = "#fcfcfb"
COLOR_TEXT_PRIMARY = "#0b0b0b"
COLOR_TEXT_SECONDARY = "#52514e"
COLOR_MUTED = "#898781"
COLOR_GRID = "#e1e0d9"
COLOR_BASELINE = "#c3c2b7"
COLOR_SERIES_BLUE = "#2a78d6"  # categorical slot 1: >=5 samples, 70/15/15 eligible
COLOR_WARNING = "#fab219"  # status warning: 3-4 samples, train/test only
COLOR_CRITICAL = "#d03b3b"  # status critical: <=2 samples, excluded low-data


def load_gloss_to_class_id() -> dict[str, int]:
    """Maps gloss -> the standard WLASL100 class id (0-99) from nslt_100.json's
    per-instance `action[0]` field, keyed via WLASL_v0.3.json's video_id->gloss
    lookup. Verified 1:1 (no gloss maps to >1 id) before relying on it here."""
    with open(config.WLASL_JSON_PATH) as f:
        wlasl = json.load(f)
    vid_to_gloss = {
        str(inst["video_id"]).zfill(5): item["gloss"]
        for item in wlasl
        for inst in item["instances"]
    }

    with open(NSLT_100_PATH) as f:
        nslt = json.load(f)

    gloss_to_id: dict[str, int] = {}
    for vid, info in nslt.items():
        gloss = vid_to_gloss.get(vid.zfill(5))
        if gloss is not None:
            gloss_to_id[gloss] = info["action"][0]
    return gloss_to_id


def load_extracted_samples() -> pd.DataFrame:
    ext = pd.read_csv(EXTRACTION_LOG_CSV, dtype={"video_id": str})
    ext["video_id"] = ext["video_id"].str.zfill(5)
    ok = ext[ext["overall_status"].isin(["ok", "ok_face_flagged"])].copy()

    meta = pd.read_csv(METADATA_CSV, dtype={"video_id": str})
    meta["video_id"] = meta["video_id"].str.zfill(5)

    merged = ok.merge(meta[["video_id", "signer_id"]], on="video_id", how="left")
    if merged["signer_id"].isna().any():
        missing = merged.loc[merged["signer_id"].isna(), "video_id"].tolist()
        raise ValueError(f"video_ids missing signer_id after merge: {missing}")
    return merged


def build_distribution(samples: pd.DataFrame, gloss_to_id: dict[str, int]) -> pd.DataFrame:
    rows = []
    for gloss, grp in samples.groupby("gloss"):
        rows.append(
            {
                "gloss": gloss,
                "class_id": gloss_to_id[gloss],
                "total_samples": len(grp),
                "unique_signers": grp["signer_id"].nunique(),
                "face_detection_mean": round(grp["face_detection_rate"].mean(), 4),
                "hand_detection_mean": round(grp["hand_detection_rate"].mean(), 4),
                "pose_detection_mean": round(grp["pose_detection_rate"].mean(), 4),
            }
        )
    df = pd.DataFrame(rows).sort_values("class_id").reset_index(drop=True)
    missing_glosses = set(gloss_to_id) - set(df["gloss"])
    if missing_glosses:
        raise ValueError(f"Classes with zero extracted samples: {sorted(missing_glosses)}")
    return df


def tier_color(total_samples: int) -> str:
    if total_samples <= LOW_DATA_MAX:
        return COLOR_CRITICAL
    if total_samples <= NO_VAL_MAX:
        return COLOR_WARNING
    return COLOR_SERIES_BLUE


def plot_distribution(df: pd.DataFrame) -> None:
    ordered = df.sort_values("total_samples").reset_index(drop=True)
    colors = [tier_color(n) for n in ordered["total_samples"]]
    median = ordered["total_samples"].median()

    fig, ax = plt.subplots(figsize=(16, 6.5), dpi=150)
    fig.patch.set_facecolor(COLOR_SURFACE)
    ax.set_facecolor(COLOR_SURFACE)

    x = range(len(ordered))
    ax.bar(x, ordered["total_samples"], width=0.72, color=colors, linewidth=0)

    # Selective direct labels: only the low-data / no-val tiers (<= NO_VAL_MAX),
    # not all 100 bars.
    for i, (gloss, n) in enumerate(zip(ordered["gloss"], ordered["total_samples"])):
        if n <= NO_VAL_MAX:
            ax.annotate(
                gloss,
                (i, n),
                xytext=(0, 4),
                textcoords="offset points",
                rotation=90,
                ha="center",
                va="bottom",
                fontsize=7,
                color=COLOR_TEXT_SECONDARY,
            )

    for y, label in [(LOW_DATA_MAX + 0.5, "low-data cutoff"), (NO_VAL_MAX + 0.5, "no-val cutoff")]:
        ax.axhline(y, color=COLOR_BASELINE, linestyle="--", linewidth=1, zorder=0)
        ax.text(
            len(ordered) - 1, y + 0.15, f"{label} ({y - 0.5:.0f})", fontsize=8,
            color=COLOR_MUTED, va="bottom", ha="right",
        )

    ax.axhline(median, color=COLOR_TEXT_SECONDARY, linestyle=":", linewidth=1, zorder=0)
    ax.text(
        0, median, f"median = {median:.0f} ", fontsize=8, color=COLOR_TEXT_SECONDARY,
        va="bottom", ha="left",
    )

    ax.set_xlim(-1, len(ordered))
    ax.set_ylim(0, ordered["total_samples"].max() + 4)
    ax.set_xlabel("Gloss classes (sorted by sample count)", color=COLOR_TEXT_SECONDARY, fontsize=10)
    ax.set_ylabel("Extracted samples (ok / ok_face_flagged)", color=COLOR_TEXT_SECONDARY, fontsize=10)
    ax.set_title(
        f"WLASL100 class distribution - {len(ordered)} classes, {ordered['total_samples'].sum()} samples",
        color=COLOR_TEXT_PRIMARY, fontsize=13, loc="left", pad=14,
    )
    ax.set_xticks([])
    ax.tick_params(axis="y", colors=COLOR_MUTED, labelsize=9)
    ax.grid(axis="y", color=COLOR_GRID, linewidth=1, zorder=-1)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(COLOR_BASELINE)

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLOR_SERIES_BLUE, label=f"≥{NO_VAL_MAX + 1} samples - 70/15/15 eligible"),
        plt.Rectangle((0, 0), 1, 1, color=COLOR_WARNING, label=f"3-{NO_VAL_MAX} samples - train/test only"),
        plt.Rectangle((0, 0), 1, 1, color=COLOR_CRITICAL, label=f"≤{LOW_DATA_MAX} samples - excluded (low-data)"),
    ]
    legend = ax.legend(
        handles=legend_handles, loc="upper left", frameon=False, fontsize=9,
        labelcolor=COLOR_TEXT_PRIMARY,
    )

    fig.tight_layout()
    fig.savefig(OUT_PNG, facecolor=COLOR_SURFACE, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    gloss_to_id = load_gloss_to_class_id()
    samples = load_extracted_samples()
    df = build_distribution(samples, gloss_to_id)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    plot_distribution(df)

    print("=" * 60)
    print("CLASS DISTRIBUTION REPORT")
    print("=" * 60)
    print(f"Classes:            {len(df)}")
    print(f"Total samples:      {int(df['total_samples'].sum())}")
    print(f"Samples/class:      min={df['total_samples'].min()} "
          f"median={df['total_samples'].median():.0f} "
          f"max={df['total_samples'].max()}")
    print(f"Low-data (<= {LOW_DATA_MAX}):    {(df['total_samples'] <= LOW_DATA_MAX).sum()} classes")
    print(f"No-val tier (3-{NO_VAL_MAX}):    "
          f"{((df['total_samples'] > LOW_DATA_MAX) & (df['total_samples'] <= NO_VAL_MAX)).sum()} classes")
    print(f"Full-split tier (>= {NO_VAL_MAX + 1}): {(df['total_samples'] > NO_VAL_MAX).sum()} classes")
    print("=" * 60)
    print(f"Report: {OUT_CSV}")
    print(f"Chart:  {OUT_PNG}")


if __name__ == "__main__":
    main()

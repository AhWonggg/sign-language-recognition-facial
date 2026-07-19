"""Aggregates every WLASL300 experiment's metrics.json into one comparison
table (Phase 6 requirement: every experiment's accuracy/top-5/macro-F1/
precision/recall/params/training-time in one place). Read-only - does not
retrain or modify anything.

Usage:
    python scripts/summarize_wlasl300_experiments.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

EXPERIMENTS = [
    ("Exp1: Hand only", config.WLASL300_HAND_ONLY_OUTPUT_DIR / "metrics.json"),
    ("Exp2: Hand+Pose baseline", config.WLASL300_BASELINE_OUTPUT_DIR / "metrics.json"),
    ("Exp3: Engineered Face+Hand+Pose (concat)", config.WLASL300_MULTIMODAL_MODEL_OUTPUT_DIR / "metrics.json"),
    ("Exp4: Raw Face+Hand+Pose (concat)", config.WLASL300_RAW_FACE_HAND_POSE_OUTPUT_DIR / "metrics.json"),
    ("Exp5: Deep Facial Encoder + Gated Fusion", config.WLASL300_DEEP_FACIAL_GATED_OUTPUT_DIR / "metrics.json"),
]

# Exp6 candidates/iterations discovered dynamically under WLASL300_HYBRID_OUTPUT_DIR.
if config.WLASL300_HYBRID_OUTPUT_DIR.exists():
    for run_dir in sorted(config.WLASL300_HYBRID_OUTPUT_DIR.iterdir()):
        metrics_path = run_dir / "metrics.json"
        if metrics_path.exists():
            EXPERIMENTS.append((f"Exp6: {run_dir.name}", metrics_path))


def fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def main() -> None:
    header = [
        "Experiment", "Params", "Train time (s)", "Best/Total epoch",
        "Train acc", "Val acc", "Test acc", "Test top-5", "Test macro-F1",
        "Test macro-P", "Test macro-R", "Overfit gap",
    ]
    rows = []
    for name, path in EXPERIMENTS:
        if not path.exists():
            rows.append([name, "MISSING", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"])
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        gap = r["train"]["accuracy"] - r["val"]["accuracy"]
        rows.append([
            name,
            str(r.get("params", "-")),
            f"{r.get('training_time_seconds', float('nan')):.1f}" if "training_time_seconds" in r else "-",
            f"{r['best_epoch']}/{r['epochs_run']}",
            fmt_pct(r["train"]["accuracy"]),
            fmt_pct(r["val"]["accuracy"]),
            fmt_pct(r["test"]["accuracy"]),
            fmt_pct(r["test"]["top5_accuracy"]),
            f"{r['test']['macro_f1']:.4f}",
            f"{r['test'].get('macro_precision', float('nan')):.4f}",
            f"{r['test'].get('macro_recall', float('nan')):.4f}",
            f"{gap:+.4f}",
        ])

    widths = [max(len(str(row[i])) for row in ([header] + rows)) for i in range(len(header))]
    def fmt_row(row):
        return " | ".join(str(v).ljust(widths[i]) for i, v in enumerate(row))

    print(fmt_row(header))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(fmt_row(row))

    print("\nMarkdown:\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join(["---"] * len(header)) + "|")
    for row in rows:
        print("| " + " | ".join(str(v) for v in row) + " |")


if __name__ == "__main__":
    main()

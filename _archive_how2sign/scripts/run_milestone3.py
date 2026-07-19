"""Milestone 3 orchestrator: runs every stage of facial-feature dataset
preparation in the required order, so the whole milestone is reproducible
from a single command.

Order matters: the master manifest (data/metadata/facial_dataset_manifest.csv)
is built once and then progressively enriched in place by each stage -
validation must run before labels/split (quality_status gates both), labels
must run before split (encoded_label drives stratification), and split must
run before preprocessing (train-only scaler fitting needs to know which
samples are "train").

Usage:
    python scripts/run_milestone3.py
    python scripts/run_milestone3.py --skip-plots   # faster re-run, no PNGs
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import (
    analyze_detection_quality,
    build_facial_dataset,
    prepare_facial_labels,
    preprocess_facial_sequences,
    split_facial_dataset,
    validate_facial_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full Milestone 3 pipeline")
    parser.add_argument("--skip-plots", action="store_true", help="Skip Phase 4 PNG generation")
    args = parser.parse_args()

    steps = [
        ("Phase 2  - build master dataset manifest", build_facial_dataset.main),
        ("Phase 3  - validate extracted features", validate_facial_dataset.main),
        ("Phase 4  - analyse detection quality", lambda: _run_detection_quality(args.skip_plots)),
        ("Phase 5-7 - taxonomy, label mapping, encoding", prepare_facial_labels.main),
        ("Phase 11 - split dataset", split_facial_dataset.main),
        ("Phase 8-10 - preprocess, normalize, pad sequences", preprocess_facial_sequences.main),
    ]

    original_argv = sys.argv
    for name, func in steps:
        print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
        sys.argv = [original_argv[0]]
        start = time.time()
        func()
        print(f"[{name}] done in {time.time() - start:.1f}s")
    sys.argv = original_argv

    print("\nMilestone 3 pipeline complete.")


def _run_detection_quality(skip_plots: bool) -> None:
    sys.argv = ["analyze_detection_quality.py"] + (["--no-plots"] if skip_plots else [])
    analyze_detection_quality.main()


if __name__ == "__main__":
    main()

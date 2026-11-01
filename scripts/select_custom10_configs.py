"""Selects one learning-rate / weight-decay configuration per model family
from validation results only (src/tuning.py rule), before any test number
exists for the grid:

    transformer_hand  outputs/models/custom10/grid/hand/<config>/seed<k>/metrics.json
    cnn_finetuned     outputs/custom10/cnn_finetune/runs_cuda/<config>/seed<k>/val_metrics.json

Refuses to run if any grid run already carries test results, and refuses to
overwrite an existing selection (the selection is made once; --force only
for a documented redo). Writes outputs/custom10/cnn_finetune/selection.json.

Usage:
    python scripts/select_custom10_configs.py
    python scripts/select_custom10_configs.py --families transformer_hand     # before the GPU grid exists
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, tuning

SELECTION_PATH = config.CUSTOM10_REPORTS_DIR / "cnn_finetune" / "selection.json"
FAMILIES = {
    "transformer_hand": (config.CUSTOM10_MODELS_OUTPUT_DIR / "grid" / "hand", "metrics.json"),
    "cnn_finetuned": (config.CUSTOM10_REPORTS_DIR / "cnn_finetune" / "runs_cuda", "val_metrics.json"),
}


def val_macro_f1(root: Path, metrics_name: str) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    for lr, wd in tuning.grid():
        name = tuning.config_name(lr, wd)
        out[name] = {}
        for seed in tuning.SEEDS:
            run = root / name / f"seed{seed}"
            if (run / "test_predictions.csv").exists():
                raise SystemExit(f"{run} already has test predictions - the grid must be selected on validation data only.")
            path = run / metrics_name
            if path.exists():
                m = json.loads(path.read_text(encoding="utf-8"))
                if "test" in m:
                    raise SystemExit(f"{path} contains test metrics - the grid must be selected on validation data only.")
                out[name][seed] = m["val"]["macro_f1"] if "val" in m else m["macro_f1"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--families", nargs="+", choices=list(FAMILIES), default=list(FAMILIES))
    parser.add_argument("--force", action="store_true", help="overwrite an existing selection for these families")
    args = parser.parse_args()

    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8")) if SELECTION_PATH.exists() else {}
    for family in args.families:
        if family in selection and not args.force:
            raise SystemExit(f"{SELECTION_PATH} already holds a selection for {family}: {selection[family]['selected']}")
        root, metrics_name = FAMILIES[family]
        per_seed = val_macro_f1(root, metrics_name)
        result = tuning.select({k: list(v.values()) for k, v in per_seed.items()})
        selection[family] = asdict(result) | {
            "per_seed_val_macro_f1": {k: {str(s): f for s, f in v.items()} for k, v in per_seed.items()},
            "source": str(root.relative_to(config.PROJECT_ROOT)).replace("\\", "/"),
            "selected_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "test_results_read": False,
        }
        print(f"{family}: selected {result.selected} (best by mean {result.best_by_mean})")
        for name, value in sorted(result.mean_val_macro_f1.items(), key=lambda kv: -kv[1]):
            print(f"    {name:20s} mean val macro-F1 {value:.4f}")
    SELECTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    SELECTION_PATH.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(f"Wrote {SELECTION_PATH}")


if __name__ == "__main__":
    main()

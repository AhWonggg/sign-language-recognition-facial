"""Runs the landmark Transformer over the shared hyper-parameter grid
(src/tuning.py) with --skip-test, so no test number exists for any
configuration until one has been selected on validation data
(scripts/select_custom10_configs.py).

Each run is scripts/train_custom10.py --class-weighted --augment with only
--lr / --weight-decay / --seed changed, written to
<root>/<mode>/<config>/seed<k>/. Finished runs (metrics.json present) are
skipped, so the grid can be interrupted and resumed. The default
configuration's runs repeat outputs/models/custom10/seeds/<mode>/ exactly on
CPU, which doubles as a reproducibility check.

Also used on the GPU host for the timing / device-comparison runs, with
--lrs/--wds set to the selected configuration only. --score-only adds the
one test evaluation to finished runs (train_custom10.py --score-only) - only
after selection, and only for the selected configuration.

Usage:
    python scripts/run_custom10_grid.py                                  # hand, 4 configs x 5 seeds, CPU
    python scripts/run_custom10_grid.py --modes hand face_hand --lrs 1e-3 --wds 1e-3 \
        --root outputs/models/custom10/device_runs/gpu --device cuda
    python scripts/run_custom10_grid.py --lrs 1e-3 --wds 1e-3 --score-only   # after selection
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, tuning
from src.models import model_factory

ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modes", nargs="+", choices=model_factory.MODES, default=["hand"])
    parser.add_argument("--lrs", nargs="+", type=float, default=list(tuning.GRID_LRS))
    parser.add_argument("--wds", nargs="+", type=float, default=list(tuning.GRID_WEIGHT_DECAYS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(tuning.SEEDS))
    parser.add_argument("--root", type=Path, default=config.CUSTOM10_MODELS_OUTPUT_DIR / "grid")
    parser.add_argument("--device", default="cpu", help="cpu or cuda (passed to train_custom10.py)")
    parser.add_argument("--score-only", action="store_true", help="Score finished runs on all splits incl. test; no training")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    log_dir = args.root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        for lr in args.lrs:
            for wd in args.wds:
                name = tuning.config_name(lr, wd)
                for seed in args.seeds:
                    out = args.root / mode / name / f"seed{seed}"
                    done = out / ("test_predictions.csv" if args.score_only else "metrics.json")
                    if done.exists():
                        print(f"skip {mode} {name} seed {seed} (done)")
                        continue
                    cmd = [
                        sys.executable, str(ROOT / "scripts" / "train_custom10.py"),
                        "--mode", mode, "--run-name", f"{mode}/{name}/seed{seed}", "--output-dir", str(out),
                        "--seed", str(seed), "--device", args.device,
                    ]
                    if args.score_only:
                        cmd.append("--score-only")
                    else:
                        cmd += ["--lr", str(lr), "--weight-decay", str(wd), "--class-weighted", "--augment", "--skip-test"]
                    log_path = log_dir / f"{mode}_{name}_seed{seed}{'_score' if args.score_only else ''}.log"
                    print(f"run  {mode} {name} seed {seed} -> {out}", flush=True)
                    t0 = time.time()
                    with log_path.open("w", encoding="utf-8") as log:
                        result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    status = "ok" if result.returncode == 0 else f"FAILED (exit {result.returncode}, see {log_path})"
                    print(f"     {status} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

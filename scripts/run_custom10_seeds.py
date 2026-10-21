"""Runs the controlled modality comparison: every --modes entry is trained
once per --seeds entry with the same recipe, split and evaluation as the
single-seed runs (scripts/train_custom10.py, --class-weighted --augment,
default hyper-parameters). Only the seed changes between runs of a mode.

Each run goes to outputs/models/custom10/seeds/<mode>/seed<k>/. A run whose
metrics.json already exists is skipped, so the sweep can be interrupted and
resumed. Seed 42 is the seed of the original single runs, so
seeds/hand/seed42 doubles as the reproduction check of the baseline.

Usage:
    python scripts/run_custom10_seeds.py                         # 5 modes x 5 seeds
    python scripts/run_custom10_seeds.py --modes hand face_hand --seeds 42 43
    python scripts/analyze_custom10_seeds.py                     # afterwards
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.models import model_factory

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SEEDS = (42, 43, 44, 45, 46)
SEEDS_SUBDIR = "seeds"


def run_dir(mode: str, seed: int) -> Path:
    return config.CUSTOM10_MODELS_OUTPUT_DIR / SEEDS_SUBDIR / mode / f"seed{seed}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modes", nargs="+", choices=model_factory.MODES, default=list(model_factory.MODES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--epochs", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_dir = config.OUTPUTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        for mode in args.modes:
            out = run_dir(mode, seed)
            if (out / "metrics.json").exists():
                print(f"skip {mode} seed {seed} (done)")
                continue
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "train_custom10.py"),
                "--mode", mode,
                "--run-name", f"{SEEDS_SUBDIR}/{mode}/seed{seed}",
                "--seed", str(seed),
                "--epochs", str(args.epochs),
                "--class-weighted",
                "--augment",
            ]
            log_path = log_dir / f"custom10_seed_{mode}_{seed}.log"
            print(f"run  {mode} seed {seed} -> {out} (log {log_path.name})", flush=True)
            t0 = time.time()
            with log_path.open("w", encoding="utf-8") as log:
                result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            status = "ok" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
            print(f"     {status} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

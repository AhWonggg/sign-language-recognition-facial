"""CPU-trained vs GPU-trained runs of the same model at the same, already
selected configuration (docs/cnn_finetune_protocol.md §8): test accuracy,
training time, and whether the device changes the RQ2 conclusion.

Run sets (5 seeds each, all scored on CPU on the same 126 test clips):

    model                 CPU-trained                                         GPU-trained (L4)
    transformer:hand      device_runs/cpu/hand/<cfg>/  (idle-laptop rerun)      device_runs/gpu/hand/<cfg>/
    transformer:face_hand device_runs/cpu/face_hand/<cfg>/                      device_runs/gpu/face_hand/<cfg>/
    cnn:finetuned         device_runs/cpu/cnn_finetuned/<cfg>/                  cnn/mobilenet_v3_small_finetuned/

(paths under outputs/models/custom10/). The CPU Transformer reruns were
trained in one idle-laptop session for their timings; they are checked
against the original runs in seeds/<mode>/, which supply the reported
accuracies, and any prediction that differs is reported.

Same-seed CPU and GPU runs are different models (different random streams
and float order), so seeds are not paired. Comparisons are of seed-averaged
accuracy on the same clips: signer-cluster bootstrap (src/stats.py), Holm
over the three models, plus a Mann-Whitney U on the 5 vs 5 per-seed
accuracies (smallest attainable two-sided p = 0.008).

Writes outputs/custom10/analysis/device_comparison.json and .md.

Usage:
    python scripts/analyze_custom10_devices.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from src import config, stats, tuning

ANALYSIS_DIR = config.CUSTOM10_REPORTS_DIR / "analysis"
MODELS = config.CUSTOM10_MODELS_OUTPUT_DIR
SELECTION_PATH = config.CUSTOM10_REPORTS_DIR / "cnn_finetune" / "selection.json"


def run_sets() -> dict[str, dict[str, Path]]:
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    tf_cfg = selection["transformer_hand"]["selected"]
    cnn_cfg = selection["cnn_finetuned"]["selected"]
    return {
        "transformer:hand": {
            "cpu": MODELS / "device_runs" / "cpu" / "hand" / tf_cfg,
            "gpu": MODELS / "device_runs" / "gpu" / "hand" / tf_cfg,
            "original": MODELS / "seeds" / "hand",
        },
        "transformer:face_hand": {
            "cpu": MODELS / "device_runs" / "cpu" / "face_hand" / tf_cfg,
            "gpu": MODELS / "device_runs" / "gpu" / "face_hand" / tf_cfg,
            "original": MODELS / "seeds" / "face_hand",
        },
        "cnn:finetuned": {
            "cpu": MODELS / "device_runs" / "cpu" / "cnn_finetuned" / cnn_cfg,
            "gpu": MODELS / "cnn" / "mobilenet_v3_small_finetuned",
        },
    }


def load(root: Path) -> list[dict]:
    runs = []
    for seed in tuning.SEEDS:
        run = root / f"seed{seed}"
        if not (run / "metrics.json").exists() or not (run / "test_predictions.csv").exists():
            raise SystemExit(f"{run} has no scored test results - finish and score that run set first.")
        runs.append({
            "seed": seed,
            "metrics": json.loads((run / "metrics.json").read_text(encoding="utf-8")),
            "predictions": pd.read_csv(run / "test_predictions.csv", dtype={"video_id": str}).set_index("video_id"),
            "dir": run,
        })
    return runs


def correctness(runs: list[dict], video_ids: list[str]) -> np.ndarray:
    return np.vstack([r["predictions"].loc[video_ids, "correct"].astype(bool).to_numpy() for r in runs])


def describe(runs: list[dict]) -> dict:
    acc = [r["metrics"]["test"]["accuracy"] for r in runs]
    f1 = [r["metrics"]["test"]["macro_f1"] for r in runs]
    secs = [r["metrics"]["training_time_seconds"] for r in runs]
    epochs = [r["metrics"]["epochs_run"] for r in runs]
    hw = runs[0]["metrics"].get("hardware", {})
    return {
        "test_accuracy_per_seed": acc,
        "test_accuracy_mean": float(np.mean(acc)), "test_accuracy_sd": float(np.std(acc, ddof=1)),
        "test_macro_f1_mean": float(np.mean(f1)), "test_macro_f1_sd": float(np.std(f1, ddof=1)),
        "epochs_run": epochs,
        "best_epoch": [r["metrics"]["best_epoch"] for r in runs],
        "training_time_seconds": secs,
        "training_time_seconds_mean": float(np.mean(secs)),
        "seconds_per_epoch_mean": float(np.sum(secs) / np.sum(epochs)),
        "device": hw.get("device"), "gpu": hw.get("gpu"), "torch_threads": hw.get("torch_threads"),
        "artifacts": str(runs[0]["dir"].parent.relative_to(config.PROJECT_ROOT)).replace("\\", "/"),
    }


def reproduction_check(rerun: list[dict], original: list[dict], video_ids: list[str]) -> dict:
    """Idle-session CPU reruns vs the original CPU runs of the same seeds."""
    per_seed = {}
    for a, b in zip(rerun, original):
        pa, pb = a["predictions"].loc[video_ids], b["predictions"].loc[video_ids]
        per_seed[a["seed"]] = {
            "test_predictions_differ": int((pa["y_pred"] != pb["y_pred"]).sum()),
            "test_accuracy_rerun": a["metrics"]["test"]["accuracy"],
            "test_accuracy_original": b["metrics"]["test"]["accuracy"],
            "best_epoch_rerun": a["metrics"]["best_epoch"], "best_epoch_original": b["metrics"]["best_epoch"],
        }
    return {"identical": all(v["test_predictions_differ"] == 0 for v in per_seed.values()), "per_seed": per_seed}


def write_markdown(result: dict, path: Path) -> None:
    lines = [
        "# CPU-trained vs GPU-trained runs (generated by scripts/analyze_custom10_devices.py)",
        "",
        "Same configuration on both devices; 5 seeds each; all test scoring on CPU (126 clips, 13 unseen signers).",
        "Seeds are not paired across devices. Diff = GPU − CPU seed-mean accuracy; CI = 95% signer-cluster bootstrap.",
        "",
        "The bootstrap resamples signers with the 10 trained models held fixed, so it ignores training randomness; the",
        "Mann-Whitney U compares the 5 vs 5 per-seed accuracies and is the test of a device effect across training runs.",
        "",
        "| Model | CPU top-1 | GPU top-1 | Diff | 95% CI | bootstrap p (Holm) | Mann-Whitney p (Holm) | CPU macro-F1 | GPU macro-F1 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for model, r in result["models"].items():
        c, g, b = r["cpu"], r["gpu"], r["bootstrap_gpu_minus_cpu"]
        lines.append(
            f"| {model} | {c['test_accuracy_mean']:.3f} ± {c['test_accuracy_sd']:.3f} | {g['test_accuracy_mean']:.3f} ± {g['test_accuracy_sd']:.3f} | "
            f"{b['observed_diff']:+.3f} | [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}] | {b['p_value']:.3f} ({r['holm_bootstrap_p']:.3f}) | "
            f"{r['mann_whitney_p']:.3f} ({r['holm_mann_whitney_p']:.3f}) | {c['test_macro_f1_mean']:.3f} ± {c['test_macro_f1_sd']:.3f} | "
            f"{g['test_macro_f1_mean']:.3f} ± {g['test_macro_f1_sd']:.3f} |"
        )
    lines += [
        "",
        "## Training time (train + validation per epoch, summed; early stopping, so epochs differ per run)",
        "",
        "| Model | CPU s/run (mean) | CPU s/epoch | CPU epochs | GPU s/run (mean) | GPU s/epoch | GPU epochs | GPU speed-up per epoch |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for model, r in result["models"].items():
        c, g = r["cpu"], r["gpu"]
        lines.append(
            f"| {model} | {c['training_time_seconds_mean']:.0f} | {c['seconds_per_epoch_mean']:.2f} | {' / '.join(map(str, c['epochs_run']))} | "
            f"{g['training_time_seconds_mean']:.0f} | {g['seconds_per_epoch_mean']:.2f} | {' / '.join(map(str, g['epochs_run']))} | "
            f"{r['gpu_speedup_per_epoch']:.1f}× |"
        )
    lines += ["", "## CPU rerun reproducibility (idle-session reruns vs the original CPU runs)", ""]
    for model, r in result["models"].items():
        if "cpu_rerun_vs_original" in r:
            chk = r["cpu_rerun_vs_original"]
            diffs = ", ".join(f"{s}: {v['test_predictions_differ']}" for s, v in chk["per_seed"].items())
            lines.append(f"* {model}: identical = {chk['identical']} (test predictions that differ per seed: {diffs})")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    split = pd.read_csv(config.CUSTOM10_SPLIT_PATH, dtype=str)
    test = split[split["split"] == "test"].reset_index(drop=True)
    video_ids = list(test["video_id"])
    signers = (test["source"] + ":" + test["signer_id"]).to_numpy()

    models = {}
    for model, roots in run_sets().items():
        cpu, gpu = load(roots["cpu"]), load(roots["gpu"])
        boot = stats.cluster_bootstrap_diff(correctness(gpu, video_ids), correctness(cpu, video_ids), signers)
        acc_cpu = [r["metrics"]["test"]["accuracy"] for r in cpu]
        acc_gpu = [r["metrics"]["test"]["accuracy"] for r in gpu]
        entry = {
            "cpu": describe(cpu), "gpu": describe(gpu),
            "bootstrap_gpu_minus_cpu": boot.to_json(),
            "mann_whitney_p": float(mannwhitneyu(acc_gpu, acc_cpu, alternative="two-sided").pvalue),
        }
        entry["gpu_speedup_per_epoch"] = entry["cpu"]["seconds_per_epoch_mean"] / entry["gpu"]["seconds_per_epoch_mean"]
        if "original" in roots:
            entry["cpu_rerun_vs_original"] = reproduction_check(cpu, load(roots["original"]), video_ids)
        models[model] = entry
    for entry, p in zip(models.values(), stats.holm([m["bootstrap_gpu_minus_cpu"]["p_value"] for m in models.values()])):
        entry["holm_bootstrap_p"] = p
    for entry, p in zip(models.values(), stats.holm([m["mann_whitney_p"] for m in models.values()])):
        entry["holm_mann_whitney_p"] = p

    result = {
        "generated_by": "scripts/analyze_custom10_devices.py",
        "selection": str(SELECTION_PATH.relative_to(config.PROJECT_ROOT)).replace("\\", "/"),
        "training_time_definition": "CNN: sum of per-epoch train + validation seconds (checkpoint writes excluded); "
        "Transformer: wall-clock of src/train.py fit (per-epoch train + validation, incl. best-checkpoint saves)",
        "models": models,
    }
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    (ANALYSIS_DIR / "device_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_markdown(result, ANALYSIS_DIR / "device_comparison.md")
    print((ANALYSIS_DIR / "device_comparison.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

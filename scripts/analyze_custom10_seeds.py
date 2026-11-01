"""Aggregates the multi-seed runs and compares every model group against the
hand-only Transformer baseline on the same 126 test clips.

Groups are discovered from disk:
    outputs/models/custom10/seeds/<mode>/seed<k>/    -> "transformer:<mode>"
    outputs/models/custom10/cnn/<variant>/seed<k>/   -> "cnn:<variant>"
Each run directory needs metrics.json and test_predictions.csv.

Writes outputs/custom10/analysis/:
    seed_runs.csv            one row per run (all metrics, params, training time)
    summary.csv / summary.md mean, SD, min, max per group
    per_class_f1.csv         per-class test F1, mean (SD) over seeds
    confusion_<group>.csv    test confusion matrix summed over seeds
    comparisons.json/.csv    paired tests vs the baseline (see src/stats.py), plus
                             the SECONDARY pairs (comparisons.json, summary.md)

Only groups with at least one complete run are reported, and the number of
seeds behind every figure is written next to it - nothing is filled in.

Usage:
    python scripts/analyze_custom10_seeds.py
    python scripts/analyze_custom10_seeds.py --baseline transformer:hand_pose
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from src import config, stats, vocabulary

ANALYSIS_DIR = config.CUSTOM10_REPORTS_DIR / "analysis"
METRICS = ("accuracy", "top5_accuracy", "macro_precision", "macro_recall", "macro_f1")
LABELS = list(vocabulary.TARGET_WORDS)
# (other, reference) pairs reported next to, not inside, the Holm family vs the baseline
SECONDARY = [("cnn:mobilenet_v3_small_finetuned", "cnn:mobilenet_v3_small")]


def discover_runs() -> list[dict]:
    runs = []
    roots = {
        "transformer": config.CUSTOM10_MODELS_OUTPUT_DIR / "seeds",
        "cnn": config.CUSTOM10_MODELS_OUTPUT_DIR / "cnn",
    }
    for family, root in roots.items():
        if not root.exists():
            continue
        for metrics_path in sorted(root.glob("*/seed*/metrics.json")):
            run = metrics_path.parent
            preds_path = run / "test_predictions.csv"
            if not preds_path.exists():
                print(f"warning: {run} has metrics.json but no test_predictions.csv - skipped")
                continue
            runs.append(
                {
                    "group": f"{family}:{run.parent.name}",
                    "seed": int(run.name.removeprefix("seed")),
                    "metrics": json.loads(metrics_path.read_text(encoding="utf-8")),
                    "predictions": pd.read_csv(preds_path, dtype={"video_id": str}),
                    "dir": run,
                }
            )
    return runs


def run_table(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        m = r["metrics"]
        row = {"group": r["group"], "seed": r["seed"]}
        row |= {f"test_{k}": m["test"][k] for k in METRICS}
        row |= {"val_accuracy": m["val"]["accuracy"], "train_accuracy": m["train"]["accuracy"]}
        row |= {
            "params": m.get("params"),
            "trainable_params": m.get("trainable_params", m.get("params")),
            "best_epoch": m.get("best_epoch"),
            "epochs_run": m.get("epochs_run"),
            "training_time_seconds": m.get("training_time_seconds"),
        }
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["group", "seed"]).reset_index(drop=True)


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    cols = [f"test_{k}" for k in METRICS] + ["val_accuracy", "training_time_seconds"]
    out = []
    for group, g in table.groupby("group", sort=False):
        row = {"group": group, "n_seeds": len(g), "seeds": " ".join(map(str, g["seed"])), "params": g["params"].iloc[0]}
        for c in cols:
            row[f"{c}_mean"] = g[c].mean()
            row[f"{c}_sd"] = g[c].std(ddof=1) if len(g) > 1 else float("nan")
            row[f"{c}_min"] = g[c].min()
            row[f"{c}_max"] = g[c].max()
        out.append(row)
    return pd.DataFrame(out)


def correctness_matrix(runs: list[dict], video_ids: list[str]) -> np.ndarray:
    """(n_seeds, n_clips) correctness, columns aligned to video_ids."""
    rows = []
    for r in sorted(runs, key=lambda r: r["seed"]):
        p = r["predictions"].set_index("video_id")
        missing = set(video_ids) - set(p.index)
        if missing:
            raise SystemExit(f"{r['dir']} is missing predictions for {len(missing)} test clips - not paired.")
        rows.append(p.loc[video_ids, "correct"].astype(bool).to_numpy())
    return np.vstack(rows)


def per_class_f1(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        p = r["predictions"]
        f1 = f1_score(p["y_true"], p["y_pred"], labels=list(range(len(LABELS))), average=None, zero_division=0)
        rows.append({"group": r["group"], "seed": r["seed"]} | dict(zip(LABELS, f1)))
    df = pd.DataFrame(rows)
    mean = df.groupby("group")[LABELS].mean()
    sd = df.groupby("group")[LABELS].std(ddof=1)
    return mean.round(3).astype(str) + " (" + sd.round(3).astype(str) + ")"


def compare(base_runs: list[dict], other_runs: list[dict], video_ids: list[str], signers: np.ndarray) -> dict:
    a = correctness_matrix(base_runs, video_ids)
    b = correctness_matrix(other_runs, video_ids)
    boot = stats.cluster_bootstrap_diff(b, a, signers)  # other - baseline
    base_by_seed = {r["seed"]: r for r in base_runs}
    per_seed = []
    for r in sorted(other_runs, key=lambda r: r["seed"]):
        if r["seed"] not in base_by_seed:
            continue
        ca = correctness_matrix([base_by_seed[r["seed"]]], video_ids)[0]
        cb = correctness_matrix([r], video_ids)[0]
        res = stats.mcnemar_exact(cb, ca)
        per_seed.append({"seed": r["seed"], **res.to_json()})
    paired_seeds = [s["seed"] for s in per_seed]
    acc_a = [base_by_seed[s]["metrics"]["test"]["accuracy"] for s in paired_seeds]
    acc_b = [next(r for r in other_runs if r["seed"] == s)["metrics"]["test"]["accuracy"] for s in paired_seeds]
    return {
        "bootstrap_seed_mean_accuracy_diff": boot.to_json(),
        "mcnemar_per_seed": per_seed,
        "wilcoxon_seed_accuracy": stats.wilcoxon_paired(acc_b, acc_a),
    }


def write_markdown(summary: pd.DataFrame, comparisons: dict, baseline: str, path: Path, secondary: dict) -> None:
    lines = [
        "# Custom10 multi-seed results (generated by scripts/analyze_custom10_seeds.py)",
        "",
        "Test split: 126 clips, 13 unseen signers. Mean ± SD over seeds; n = number of seeds actually run.",
        "",
        "| Group | n | Top-1 | Top-5 | Macro-P | Macro-R | Macro-F1 | Params | Train s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in summary.iterrows():
        def ms(c: str) -> str:
            sd = r[f"{c}_sd"]
            return f"{r[f'{c}_mean']:.3f} ± {sd:.3f}" if not np.isnan(sd) else f"{r[f'{c}_mean']:.3f}"

        lines.append(
            f"| {r['group']} | {r['n_seeds']} | {ms('test_accuracy')} | {ms('test_top5_accuracy')} | "
            f"{ms('test_macro_precision')} | {ms('test_macro_recall')} | {ms('test_macro_f1')} | "
            f"{int(r['params']):,} | {r['training_time_seconds_mean']:.0f} |"
        )
    lines += [
        "",
        f"## Paired comparisons against `{baseline}` (difference = other − baseline)",
        "",
        "| Other | Seed-mean acc. diff | 95% signer-cluster CI | bootstrap p | Holm p | McNemar p per seed (other-only / base-only) | Wilcoxon p (min attainable) |",
        "|---|---|---|---|---|---|---|",
    ]
    for other, c in comparisons.items():
        bt = c["bootstrap_seed_mean_accuracy_diff"]
        mc = ", ".join(f"{s['p_value']:.3f} ({s['a_only_correct']}/{s['b_only_correct']})" for s in c["mcnemar_per_seed"])
        w = c["wilcoxon_seed_accuracy"]
        lines.append(
            f"| {other} | {bt['observed_diff']:+.3f} | [{bt['ci_low']:+.3f}, {bt['ci_high']:+.3f}] | "
            f"{bt['p_value']:.3f} | {c['holm_bootstrap_p']:.3f} | {mc} | {w['p_value']:.3f} ({w['min_attainable_p']:.3f}) |"
        )
    if secondary:
        lines += [
            "",
            "## Secondary paired comparisons (outside the Holm family; difference = other − reference)",
            "",
            "| Other vs reference | Seed-mean acc. diff | 95% signer-cluster CI | bootstrap p | McNemar p per seed (other-only / ref-only) | Wilcoxon p (min attainable) |",
            "|---|---|---|---|---|---|",
        ]
        for name, c in secondary.items():
            bt = c["bootstrap_seed_mean_accuracy_diff"]
            mc = ", ".join(f"{s['p_value']:.3f} ({s['a_only_correct']}/{s['b_only_correct']})" for s in c["mcnemar_per_seed"])
            w = c["wilcoxon_seed_accuracy"]
            lines.append(
                f"| {name} | {bt['observed_diff']:+.3f} | [{bt['ci_low']:+.3f}, {bt['ci_high']:+.3f}] | "
                f"{bt['p_value']:.3f} | {mc} | {w['p_value']:.3f} ({w['min_attainable_p']:.3f}) |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # report tables use ±, −, ≤
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", default="transformer:hand")
    args = parser.parse_args()

    runs = discover_runs()
    if not runs:
        raise SystemExit("No multi-seed runs found - run scripts/run_custom10_seeds.py first.")
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    table = run_table(runs)
    table.to_csv(ANALYSIS_DIR / "seed_runs.csv", index=False)
    summary = summarize(table)
    summary.to_csv(ANALYSIS_DIR / "summary.csv", index=False)
    per_class_f1(runs).to_csv(ANALYSIS_DIR / "per_class_f1.csv")

    split = pd.read_csv(config.CUSTOM10_SPLIT_PATH, dtype=str)
    test = split[split["split"] == "test"].reset_index(drop=True)
    video_ids = list(test["video_id"])
    signers = (test["source"] + ":" + test["signer_id"]).to_numpy()

    by_group: dict[str, list[dict]] = {}
    for r in runs:
        by_group.setdefault(r["group"], []).append(r)
    for group, group_runs in by_group.items():
        total = None
        for r in group_runs:
            p = r["predictions"]
            cm = confusion_matrix(p["y_true"], p["y_pred"], labels=list(range(len(LABELS))))
            total = cm if total is None else total + cm
        pd.DataFrame(total, index=LABELS, columns=LABELS).to_csv(ANALYSIS_DIR / f"confusion_{group.replace(':', '_')}.csv")

    comparisons = {}
    if args.baseline not in by_group:
        print(f"Baseline {args.baseline} has no runs - paired comparisons skipped.")
    else:
        for group, group_runs in by_group.items():
            if group != args.baseline:
                comparisons[group] = compare(by_group[args.baseline], group_runs, video_ids, signers)
        adjusted = stats.holm([c["bootstrap_seed_mean_accuracy_diff"]["p_value"] for c in comparisons.values()])
        for c, p in zip(comparisons.values(), adjusted):
            c["holm_bootstrap_p"] = p
    secondary = {
        f"{other} vs {ref}": compare(by_group[ref], by_group[other], video_ids, signers)
        for other, ref in SECONDARY
        if other in by_group and ref in by_group
    }
    (ANALYSIS_DIR / "comparisons.json").write_text(
        json.dumps({"baseline": args.baseline, "comparisons": comparisons, "secondary": secondary}, indent=2), encoding="utf-8"
    )
    flat = [
        {"other": g, **{f"bootstrap_{k}": v for k, v in c["bootstrap_seed_mean_accuracy_diff"].items()}, "holm_p": c["holm_bootstrap_p"]}
        for g, c in comparisons.items()
    ]
    pd.DataFrame(flat).to_csv(ANALYSIS_DIR / "comparisons.csv", index=False)
    write_markdown(summary, comparisons, args.baseline, ANALYSIS_DIR / "summary.md", secondary)
    write_experiment_summary(by_group, summary, comparisons, args.baseline)
    print((ANALYSIS_DIR / "summary.md").read_text(encoding="utf-8"))


def _rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(config.PROJECT_ROOT)).replace("\\", "/")


def write_experiment_summary(by_group: dict, summary: pd.DataFrame, comparisons: dict, baseline: str) -> None:
    """One machine-readable file tying every reported number to its
    configuration and artifact paths (experiment_summary.json)."""
    groups = {}
    for group, runs in by_group.items():
        runs = sorted(runs, key=lambda r: r["seed"])
        first = runs[0]["metrics"]
        s = summary.set_index("group").loc[group]
        groups[group] = {
            "mode": first.get("mode"),
            "params": first.get("params"),
            "trainable_params": first.get("trainable_params", first.get("params")),
            "training_args": {k: v for k, v in first.get("args", {}).items() if k not in ("seed", "run_name", "output_dir", "output_root")},
            "seeds": [r["seed"] for r in runs],
            "test_mean": {m: float(s[f"test_{m}_mean"]) for m in METRICS},
            "test_sd": {m: float(s[f"test_{m}_sd"]) for m in METRICS},
            "runs": [
                {
                    "seed": r["seed"],
                    "test": {m: r["metrics"]["test"][m] for m in METRICS},
                    "val_accuracy": r["metrics"]["val"]["accuracy"],
                    "best_epoch": r["metrics"].get("best_epoch"),
                    "training_time_seconds": r["metrics"].get("training_time_seconds"),
                    "artifacts": _rel(r["dir"]),
                }
                for r in runs
            ],
        }

    sensitivity = {}
    sens_root = config.CUSTOM10_MODELS_OUTPUT_DIR / "sensitivity"
    for run_root in sorted(sens_root.glob("*")) if sens_root.exists() else []:
        ms = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(run_root.glob("seed*/metrics.json"))]
        if ms:
            acc = [m["test"]["accuracy"] for m in ms]
            sensitivity[run_root.name] = {
                "note": "post-hoc sensitivity check, not part of the primary comparison",
                "args": {k: v for k, v in ms[0].get("args", {}).items() if k != "seed"},
                "test_accuracy_per_seed": acc,
                "test_accuracy_mean": float(np.mean(acc)),
                "test_accuracy_sd": float(np.std(acc, ddof=1)) if len(acc) > 1 else None,
                "test_macro_f1_mean": float(np.mean([m["test"]["macro_f1"] for m in ms])),
                "artifacts": _rel(run_root),
            }

    other = {
        "dataset_audit": config.CUSTOM10_REPORTS_DIR / "dataset_audit.json",
        "detection_summary": config.CUSTOM10_DETECTION_SUMMARY_PATH,
        "face_only_diagnosis": config.CUSTOM10_REPORTS_DIR / "face_only_diagnosis.json",
        "latency_benchmark": config.CUSTOM10_REPORTS_DIR / "latency" / "summary.md",
        "missing_data_robustness": config.CUSTOM10_REPORTS_DIR / "robustness" / "summary.md",
    }
    out = {
        "generated_by": "scripts/analyze_custom10_seeds.py",
        "test_split": {"path": _rel(config.CUSTOM10_SPLIT_PATH), "clips": 126, "signers": 13},
        "metrics_definition": "top-1/top-5 accuracy; macro precision/recall/F1 over the 10 classes, zero_division=0; "
        "means and sample SDs (ddof=1) over seeds computed from unrounded per-run values",
        "groups": groups,
        "paired_comparisons": {"baseline": baseline, "family_for_holm": sorted(comparisons), "results": comparisons},
        "sensitivity_checks": sensitivity,
        "other_artifacts": {k: _rel(v) for k, v in other.items() if Path(v).exists()},
    }
    (ANALYSIS_DIR / "experiment_summary.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()

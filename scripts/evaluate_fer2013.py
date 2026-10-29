"""F4c of the FER-2013 affect pilot: local (CPU) checks, model selection on
validation only, then a single test evaluation. Run the stages in order:

    python scripts/evaluate_fer2013.py val      # CPU re-evaluation of every run vs. the GPU's val outputs + CPU latency
    python scripts/evaluate_fer2013.py select   # selection.json from validation macro-F1 only
    python scripts/evaluate_fer2013.py test     # test split, once, both models (decision D6)

Runs are read from outputs/fer2013/runs/<arch>/seed<k>/ (downloaded from the
GPU host). Selection rule, fixed before any test result exists: the arch with
the highest mean validation macro-F1 over its seeds; within it, the seed with
the highest validation macro-F1 becomes the deployed checkpoint. `test`
refuses to run without selection.json, and refuses a second run (test_*.json
already present) unless --rerun-test is given - which is then recorded.

Outputs (outputs/fer2013/):
* val_parity.json, latency_cpu.json                          (val)
* selection.json                                             (select)
* runs/<arch>/seed<k>/test_metrics.json, test_confusion_matrix.csv,
  test_predictions.csv; test_summary.json; test_confusion_matrix_<arch>_sum.csv;
  excluded_class_probe.json (selected model on the Fear/Disgust test images)  (test)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch

from src import config, fer2013_data, fer_affect, fer_labels

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

OUT = config.FER2013_OUTPUT_DIR
RUNS = config.FER2013_RUNS_DIR
TRAINVAL = config.FER2013_DATA_DIR / "fer5_48_trainval.npz"
TEST = config.FER2013_DATA_DIR / "fer5_48_test.npz"
SELECTION = OUT / "selection.json"
ARCH_ORDER = ("small_cnn", "resnet18")
LATENCY_REPEATS = 200


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_dirs() -> list[Path]:
    dirs = sorted((p for p in RUNS.glob("*/seed*") if (p / "val_metrics.json").exists()), key=lambda p: (ARCH_ORDER.index(p.parent.name), p.name))
    if not dirs:
        raise SystemExit(f"No finished runs under {RUNS} - unpack fer2013_runs.zip there first.")
    return dirs


def load_model(run_dir: Path) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    if tuple(ckpt["label_names"]) != fer_labels.AFFECT_LABELS:
        raise SystemExit(f"{run_dir}: checkpoint labels {ckpt['label_names']} != src/fer_labels.py")
    model = fer_affect.build_model(ckpt["arch"], fer_labels.NUM_CLASSES)
    model.load_state_dict(ckpt["model"])
    return model.eval(), ckpt


@torch.no_grad()
def predict_probs(model: torch.nn.Module, arch: str, images: np.ndarray, batch_size: int = 512) -> np.ndarray:
    out = []
    for start in range(0, len(images), batch_size):
        x = fer_affect.to_model_input(fer_affect.to_unit_float(torch.from_numpy(images[start : start + batch_size])), arch)
        out.append(torch.softmax(model(x), dim=1).numpy())
    return np.concatenate(out)


def load_split(path: Path, split: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as npz:
        mask = npz["splits"] == split
        return {k: npz[k][mask] for k in ("images", "labels", "relpaths")}


def write_outputs(run_dir: Path, prefix: str, data: dict, probs: np.ndarray, metrics: dict) -> None:
    names = fer_labels.AFFECT_LABELS
    pd.DataFrame(metrics["confusion_matrix"], index=pd.Index(names, name="true\\pred"), columns=names).to_csv(run_dir / f"{prefix}_confusion_matrix.csv")
    preds = pd.DataFrame({"relpath": data["relpaths"], "label_id": data["labels"], "pred_id": probs.argmax(1)})
    for i, n in enumerate(names):
        preds[f"p_{n}"] = probs[:, i].round(6)
    preds.to_csv(run_dir / f"{prefix}_predictions.csv", index=False)


def cpu_latency_ms(model: torch.nn.Module, arch: str) -> dict:
    """One 48x48 face crop -> probabilities, batch 1, after 20 warm-up passes."""
    x = torch.randint(0, 256, (1, 48, 48), dtype=torch.uint8)
    times = []
    with torch.no_grad():
        for i in range(20 + LATENCY_REPEATS):
            t0 = time.perf_counter()
            torch.softmax(model(fer_affect.to_model_input(fer_affect.to_unit_float(x), arch)), dim=1)
            if i >= 20:
                times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {"median_ms": statistics.median(times), "p95_ms": times[int(0.95 * len(times)) - 1], "repeats": LATENCY_REPEATS}


def stage_val(args: argparse.Namespace) -> None:
    val = load_split(TRAINVAL, "val")
    data_sha = sha256_file(TRAINVAL)
    parity, latency = [], {}
    for run_dir in run_dirs():
        model, ckpt = load_model(run_dir)
        arch, seed = ckpt["arch"], ckpt["config"]["seed"]
        if ckpt["config"]["data_sha256"] != data_sha:
            raise SystemExit(f"{run_dir}: trained on a different data file than {TRAINVAL}")
        probs = predict_probs(model, arch, val["images"])
        gpu = pd.read_csv(run_dir / "val_predictions.csv", keep_default_na=False)
        if gpu["relpath"].tolist() != val["relpaths"].tolist():
            raise SystemExit(f"{run_dir}: validation rows differ from the local data file")
        gpu_probs = gpu[[f"p_{n}" for n in fer_labels.AFFECT_LABELS]].to_numpy()
        local = fer_affect.classification_metrics(val["labels"], probs.argmax(1), fer_labels.AFFECT_LABELS)
        remote = json.loads((run_dir / "val_metrics.json").read_text(encoding="utf-8"))
        parity.append({
            "arch": arch, "seed": seed,
            "gpu_val_macro_f1": remote["macro_f1"], "cpu_val_macro_f1": local["macro_f1"],
            "macro_f1_abs_diff": abs(remote["macro_f1"] - local["macro_f1"]),
            "prediction_agreement": float((probs.argmax(1) == gpu["pred_id"].to_numpy()).mean()),
            "max_abs_prob_diff": float(np.abs(probs - gpu_probs).max()),
            "gpu": remote["hardware"].get("gpu"), "gpu_torch": remote["hardware"]["torch"], "cpu_torch": torch.__version__,
        })
        if arch not in latency:
            latency[arch] = cpu_latency_ms(model, arch) | {"parameters": fer_affect.count_parameters(model)}
        logger.info("%s seed %d: val macro-F1 GPU %.4f / CPU %.4f, agreement %.4f", arch, seed, remote["macro_f1"], local["macro_f1"], parity[-1]["prediction_agreement"])
    ok = all(p["macro_f1_abs_diff"] < 0.002 and p["prediction_agreement"] > 0.995 for p in parity)
    (OUT / "val_parity.json").write_text(json.dumps({"tolerance": "macro-F1 diff < 0.002 and agreement > 99.5%", "all_within_tolerance": ok, "runs": parity}, indent=2), encoding="utf-8")
    (OUT / "latency_cpu.json").write_text(json.dumps({"device": "local CPU", "torch_threads": torch.get_num_threads(), "per_arch": latency}, indent=2), encoding="utf-8")
    logger.info("CPU/GPU parity within tolerance: %s. CPU latency: %s", ok, {a: round(v["median_ms"], 2) for a, v in latency.items()})


def stage_select(args: argparse.Namespace) -> None:
    if SELECTION.exists() and not args.force:
        raise SystemExit(f"{SELECTION} already exists - selection is made once (pass --force only if no test result exists yet).")
    if args.force and any(RUNS.glob("*/seed*/test_metrics.json")):
        raise SystemExit("Test results already exist - re-selecting now would use the test set indirectly.")
    per_arch: dict[str, dict] = {}
    for run_dir in run_dirs():
        m = json.loads((run_dir / "val_metrics.json").read_text(encoding="utf-8"))
        per_arch.setdefault(m["arch"], {})[m["seed"]] = m["macro_f1"]
    summary = {
        arch: {"seeds": seeds, "mean_val_macro_f1": statistics.mean(seeds.values()), "sd_val_macro_f1": statistics.stdev(seeds.values()) if len(seeds) > 1 else 0.0}
        for arch, seeds in per_arch.items()
    }
    chosen = max(summary, key=lambda a: summary[a]["mean_val_macro_f1"])
    seed = max(per_arch[chosen], key=per_arch[chosen].get)
    selection = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rule": "arch = highest mean validation macro-F1 over seeds; deployed seed = highest validation macro-F1 within that arch",
        "uses": "validation split only (FER-2013 PublicTest); no test result existed when this file was written",
        "per_arch": summary,
        "selected_arch": chosen,
        "selected_seed": seed,
        "selected_checkpoint": (RUNS / chosen / f"seed{seed}" / "best.pt").relative_to(config.PROJECT_ROOT).as_posix(),
        "selected_checkpoint_sha256": sha256_file(RUNS / chosen / f"seed{seed}" / "best.pt"),
    }
    SELECTION.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    logger.info("Selected %s (seed %d): %s", chosen, seed, {a: round(s["mean_val_macro_f1"], 4) for a, s in summary.items()})


def excluded_class_probe(model: torch.nn.Module, arch: str, root: Path) -> dict | None:
    """What the 5-class model says about test images of the excluded classes
    (closed-set behaviour). Reads FER2013_ROOT; skipped if it isn't there."""
    if not (root / "test").is_dir():
        logger.warning("FER2013_ROOT not found (%s) - skipping the excluded-class probe.", root)
        return None
    manifest = pd.read_csv(config.FER2013_MANIFEST_PATH, keep_default_na=False)
    rows = manifest[(manifest["split"] == "test") & (manifest["excluded_reason"] == "excluded_class")]
    out = {}
    for source_class, group in rows.groupby("source_class"):
        images = []
        for row in group.itertuples():
            pixels, _ = fer2013_data.load_greyscale(root / row.relpath)
            if fer2013_data.pixel_sha256(pixels) != row.sha256:
                raise SystemExit(f"{row.relpath}: pixels changed since the audit")
            images.append(pixels)
        preds = predict_probs(model, arch, np.stack(images)).argmax(1)
        counts = np.bincount(preds, minlength=fer_labels.NUM_CLASSES)
        out[source_class] = {"n": len(preds), "predicted_share": {n: round(float(c) / len(preds), 4) for n, c in zip(fer_labels.AFFECT_LABELS, counts)}}
    return out


def stage_test(args: argparse.Namespace) -> None:
    if not SELECTION.exists():
        raise SystemExit("selection.json not found - run the `select` stage first. The test split is evaluated only after selection.")
    existing = sorted(RUNS.glob("*/seed*/test_metrics.json"))
    if existing and not args.rerun_test:
        raise SystemExit(f"Test results already exist ({existing[0]} ...) - the test split is evaluated once.")
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    test = load_split(TEST, "test")
    per_arch: dict[str, list[dict]] = {}
    selected_model = None
    for run_dir in run_dirs():
        model, ckpt = load_model(run_dir)
        arch, seed = ckpt["arch"], ckpt["config"]["seed"]
        probs = predict_probs(model, arch, test["images"])
        metrics = fer_affect.classification_metrics(test["labels"], probs.argmax(1), fer_labels.AFFECT_LABELS)
        result = {"arch": arch, "seed": seed, "split": "test", **metrics, "selection_sha256": sha256_file(SELECTION), "device": "local CPU", "torch": torch.__version__}
        (run_dir / "test_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        write_outputs(run_dir, "test", test, probs, metrics)
        per_arch.setdefault(arch, []).append(result)
        if arch == selection["selected_arch"] and seed == selection["selected_seed"]:
            selected_model = model
        logger.info("%s seed %d: test macro-F1 %.4f, accuracy %.4f", arch, seed, metrics["macro_f1"], metrics["accuracy"])

    def mean_sd(values: list[float]) -> dict:
        return {"mean": statistics.mean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0, "per_seed": values}

    summary = {"selection": selection, "test_file_sha256": sha256_file(TEST), "n_test": int(len(test["labels"])), "rerun": bool(existing), "per_arch": {}}
    for arch, results in per_arch.items():
        cm = np.sum([r["confusion_matrix"] for r in results], axis=0)
        pd.DataFrame(cm, index=pd.Index(fer_labels.AFFECT_LABELS, name="true\\pred"), columns=fer_labels.AFFECT_LABELS).to_csv(OUT / f"test_confusion_matrix_{arch}_sum.csv")
        summary["per_arch"][arch] = {
            "seeds": [r["seed"] for r in results],
            "macro_f1": mean_sd([r["macro_f1"] for r in results]),
            "accuracy": mean_sd([r["accuracy"] for r in results]),
            "recall": {n: mean_sd([r["per_class"][n]["recall"] for r in results]) for n in fer_labels.AFFECT_LABELS},
        }
    (OUT / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if selected_model is not None:
        probe = excluded_class_probe(selected_model, selection["selected_arch"], args.root)
        if probe is not None:
            (OUT / "excluded_class_probe.json").write_text(json.dumps({"model": f"{selection['selected_arch']} seed {selection['selected_seed']}", "classes": probe}, indent=2), encoding="utf-8")
            logger.info("Excluded-class probe: %s", probe)
    logger.info("Test summary: %s", {a: round(s["macro_f1"]["mean"], 4) for a, s in summary["per_arch"].items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["val", "select", "test"])
    parser.add_argument("--root", type=Path, default=config.FER2013_ROOT, help="FER-2013 images, for the excluded-class probe")
    parser.add_argument("--force", action="store_true", help="select: overwrite selection.json (refused once test results exist)")
    parser.add_argument("--rerun-test", action="store_true", help="test: evaluate again (recorded as a rerun)")
    args = parser.parse_args()
    {"val": stage_val, "select": stage_select, "test": stage_test}[args.stage](args)


if __name__ == "__main__":
    main()

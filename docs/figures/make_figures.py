"""Generate the report figures for Chapters 3-5 from saved experiment outputs.

Reads only files already in the repository (outputs/...). Trains nothing,
loads no checkpoint, writes PNGs (300 dpi) and figure_data.json next to this
script. Run from the repository root:

    python docs/figures/make_figures.py

Every plotted number is also written to figure_data.json so the report text
can be checked against it.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
A = ROOT / "outputs" / "custom10" / "analysis"
M = ROOT / "outputs" / "models" / "custom10"

SEEDS = [42, 43, 44, 45, 46]
CLASSES = ["sorry", "what", "really", "ok", "fine", "wow", "no", "stop", "come", "go"]
NAMES = ["Sorry", "What", "Really", "Okay", "Fine", "Wow", "No", "Stop", "Come", "Go"]

GROUPS = {  # analysis group -> (label, colour)  Okabe-Ito, colour-blind safe
    "cnn:mobilenet_v3_small": ("Frozen CNN", "#F2B58C"),
    "cnn:mobilenet_v3_small_finetuned": ("Fine-tuned CNN", "#D55E00"),
    "transformer:hand": ("Hand", "#0072B2"),
    "transformer:hand_pose": ("Hand + Pose", "#56B4E9"),
    "transformer:face": ("Face", "#999999"),
    "transformer:face_hand": ("Face + Hand", "#E69F00"),
    "transformer:face_hand_pose": ("Face + Hand + Pose", "#CC79A7"),
}
TF = ["transformer:hand", "transformer:hand_pose", "transformer:face", "transformer:face_hand", "transformer:face_hand_pose"]
CNN = ["cnn:mobilenet_v3_small", "cnn:mobilenet_v3_small_finetuned"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E5E5E5",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "savefig.dpi": 300, "savefig.bbox": "tight",
})
W = 6.3  # inches: A4 text width
DATA: dict = {}


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- data
runs = read_csv(A / "seed_runs.csv")
summary = {r["group"]: r for r in read_csv(A / "summary.csv")}


def per_seed(group, col):
    rows = {int(r["seed"]): float(r[col]) for r in runs if r["group"] == group}
    return [rows[s] for s in SEEDS]


def ms(group, col):
    return float(summary[group][f"{col}_mean"]), float(summary[group][f"{col}_sd"])


per_class = {}
for r in read_csv(A / "per_class_f1.csv"):
    vals = [re.match(r"([\d.]+) \(([\d.]+)\)", r[c]).groups() for c in CLASSES]
    per_class[r["group"]] = (np.array([float(v[0]) for v in vals]), np.array([float(v[1]) for v in vals]))


def confusion(group):
    rows = read_csv(A / f"confusion_{group.replace(':', '_')}.csv")
    first = list(rows[0].keys())[0]
    mat = np.array([[int(r[c]) for c in CLASSES] for r in rows], dtype=float)
    assert [r[first] for r in rows] == CLASSES
    return mat


def history_json(path):
    return json.loads(Path(path).read_text())


def history_jsonl(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    keys = ["train_loss", "train_accuracy", "val_loss", "val_accuracy"]
    return {k: [r[k] for r in rows] for k in keys}


# ------------------------------------------------- shared table values
DATA["common_metrics"] = {
    GROUPS[g][0]: {m: ms(g, f"test_{m}") for m in ["accuracy", "top5_accuracy", "macro_precision", "macro_recall", "macro_f1"]}
    for g in CNN + TF
}
DATA["per_seed_top1"] = {GROUPS[g][0]: per_seed(g, "test_accuracy") for g in CNN + TF}
DATA["per_seed_macro_f1"] = {GROUPS[g][0]: per_seed(g, "test_macro_f1") for g in CNN + TF}
DATA["best_epoch"] = {GROUPS[g][0]: per_seed(g, "best_epoch") for g in CNN + TF}
DATA["epochs_run"] = {GROUPS[g][0]: per_seed(g, "epochs_run") for g in CNN + TF}
DATA["train_accuracy_best_ckpt"] = {GROUPS[g][0]: per_seed(g, "train_accuracy") for g in CNN + TF}
DATA["val_accuracy_best_ckpt"] = {GROUPS[g][0]: per_seed(g, "val_accuracy") for g in CNN + TF}
DATA["params"] = {GROUPS[g][0]: [int(float(per_seed(g, "params")[0])), int(float(per_seed(g, "trainable_params")[0]))] for g in CNN + TF}
DATA["per_class_f1"] = {GROUPS[g][0]: per_class[g][0].round(3).tolist() for g in CNN + TF}

# ---------------------------------------------------------- Figure: CNN per seed
fig, ax = plt.subplots(figsize=(W, 2.8))
x = np.arange(len(SEEDS))
for i, g in enumerate(CNN):
    v = per_seed(g, "test_accuracy")
    b = ax.bar(x + (i - 0.5) * 0.36, v, 0.36, color=GROUPS[g][1], label=GROUPS[g][0], edgecolor="white")
    ax.bar_label(b, labels=[f"{y:.3f}" for y in v], fontsize=7, padding=2)
hand_mean = ms("transformer:hand", "test_accuracy")[0]
ax.axhline(hand_mean, color=GROUPS["transformer:hand"][1], lw=1, ls="--")
ax.text(4.45, hand_mean + 0.015, f"Hand Transformer mean {hand_mean:.3f}", ha="right", fontsize=7.5, color=GROUPS["transformer:hand"][1])
ax.axhline(0.1, color="#777777", lw=0.8, ls=":")
ax.text(4.45, 0.11, "chance (0.100)", ha="right", fontsize=7, color="#555555")
ax.set_xticks(x, [f"Seed {s}" for s in SEEDS])
ax.set_ylim(0, 1)
ax.set_ylabel("Test top-1 accuracy")
ax.legend(loc="upper left", ncol=2, frameon=False)
ax.set_title("CNN variants per seed: fine-tuning helps every seed; seed 45 of the frozen CNN collapsed")
save(fig, "cnn_seed_comparison.png")

# --------------------------------------------------- Figure: CNN training curves
cnn_hist = {
    "Frozen CNN": [history_json(M / f"cnn/mobilenet_v3_small/seed{s}/history.json") for s in SEEDS],
    "Fine-tuned CNN": [history_jsonl(ROOT / f"outputs/custom10/cnn_finetune/runs_cuda/lr0.0003_wd0.001/seed{s}/history.jsonl") for s in SEEDS],
}
fig, axes = plt.subplots(2, 2, figsize=(W, 4.6), sharex="col")
DATA["cnn_history_epochs"] = {}
for col, (name, hs) in enumerate(cnn_hist.items()):
    group = CNN[col]
    best = per_seed(group, "best_epoch")
    lens = [len(h["val_loss"]) for h in hs]
    DATA["cnn_history_epochs"][name] = {"epochs_run": lens, "best_epoch": best}
    for s, h, be in zip(SEEDS, hs, best):  # history must agree with the saved run
        assert int(be) == int(np.argmin(h["val_loss"])) + 1, (name, s)
    n_common = min(lens)
    for row, (metric, ylab) in enumerate([("loss", "Cross-entropy loss"), ("accuracy", "Accuracy")]):
        ax = axes[row, col]
        for split, ls_, c in [("train", "-", "#555555"), ("val", "-", GROUPS[group][1])]:
            arr = [h[f"{split}_{metric}"] for h in hs]
            for a in arr:
                ax.plot(range(1, len(a) + 1), a, color=c, lw=0.5, alpha=0.35, ls=ls_)
            n_max = max(len(a) for a in arr)
            mu, sd, n = [], [], []
            for ep in range(n_max):
                vals = [a[ep] for a in arr if len(a) > ep]
                mu.append(np.mean(vals)); sd.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0); n.append(len(vals))
            mu, sd, n = np.array(mu), np.array(sd), np.array(n)
            e = np.arange(1, n_max + 1)
            full = n == 5
            part = (n >= 3)
            ax.plot(e[full], mu[full], color=c, lw=1.6, label=f"{split}, mean of 5 seeds")
            ax.plot(e[part & ~full], mu[part & ~full], color=c, lw=1.3, ls="--", label=f"{split}, mean of 3–4 seeds")
            ax.fill_between(e[part], (mu - sd)[part], (mu + sd)[part], color=c, alpha=0.13, lw=0)
        for _seed, h, be in zip(SEEDS, hs, best):
            v = h[f"val_{metric}"][int(be) - 1]
            ax.plot(be, v, "v", color=GROUPS[group][1], ms=4, mec="black", mew=0.4)
        if metric == "loss":
            ax.axhline(np.log(10), color="#777777", lw=0.8, ls=":")
            ax.text(0.98, 0.04, "dotted line: ln 10 (chance level)", transform=ax.transAxes, fontsize=6.5, color="#555555", ha="right")
        ax.set_ylabel(ylab)
        if row == 0:
            ax.set_title(name)
        if row == 1:
            ax.set_xlabel("Epoch")
            ax.set_ylim(0, 1.02)
    axes[1, col].legend(frameon=False, loc="upper left", fontsize=6.5)
fig.suptitle("Thin lines = individual seeds; solid = mean ± SD over 5 seeds, dashed = over the 3–4 seeds still training; ▼ = best (restored) epoch", fontsize=8, y=1.0)
fig.tight_layout()
save(fig, "cnn_training_curves.png")

# --------------------------------------------------- Figure: CNN per-class F1
fig, ax = plt.subplots(figsize=(W, 2.8))
x = np.arange(10)
for i, g in enumerate(CNN):
    mu, sd = per_class[g]
    ax.bar(x + (i - 0.5) * 0.38, mu, 0.38, yerr=sd, capsize=2, color=GROUPS[g][1], label=GROUPS[g][0],
           error_kw={"lw": 0.7, "ecolor": "#444444"}, edgecolor="white")
ax.set_xticks(x, NAMES)
ax.set_ylim(0, 1)
ax.set_ylabel("Test F1 (mean ± SD, 5 seeds)")
ax.legend(frameon=False, loc="upper left")
ax.set_title("CNN per-class F1: fine-tuning lifts 9 of 10 signs; Come falls from 0.18 to 0.10")
save(fig, "cnn_per_class_f1.png")

# ------------------------------------------- Figure: frozen CNN seed-45 sensitivity
p15 = per_seed("cnn:mobilenet_v3_small", "test_accuracy")
p30, p30_f1 = [], []
for s in SEEDS:
    m = json.loads((M / f"sensitivity/cnn_mobilenet_v3_small_patience30/seed{s}/metrics.json").read_text())
    p30.append(m["test"]["accuracy"])
    p30_f1.append(m["test"]["macro_f1"])
DATA["frozen_patience15_top1"] = p15
DATA["frozen_patience30_top1"] = p30
DATA["frozen_patience30_mean_sd"] = [float(np.mean(p30)), float(np.std(p30, ddof=1))]
DATA["frozen_patience30_macro_f1_mean_sd"] = [float(np.mean(p30_f1)), float(np.std(p30_f1, ddof=1))]
h15 = history_json(M / "cnn/mobilenet_v3_small/seed45/history.json")
h30 = history_json(M / "sensitivity/cnn_mobilenet_v3_small_patience30/seed45/history.json")
DATA["seed45_epochs_run"] = {"patience15": len(h15["val_loss"]), "patience30": len(h30["val_loss"])}
DATA["seed45_best_epoch"] = {"patience15": int(np.argmin(h15["val_loss"])) + 1, "patience30": int(np.argmin(h30["val_loss"])) + 1}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.7), gridspec_kw={"width_ratios": [1.05, 1]})
x = np.arange(5)
b1 = a1.bar(x - 0.19, p15, 0.38, color="#F2B58C", label="Primary: patience 15", edgecolor="white")
b2 = a1.bar(x + 0.19, p30, 0.38, color="#FFFFFF", edgecolor="#D55E00", hatch="///", label="Post-hoc: patience 30")
a1.bar_label(b1, labels=[f"{v:.3f}" for v in p15], fontsize=6.5, padding=2, rotation=90)
a1.bar_label(b2, labels=[f"{v:.3f}" for v in p30], fontsize=6.5, padding=2, rotation=90)
a1.set_xticks(x, [str(s) for s in SEEDS])
a1.set_xlabel("Seed")
a1.set_ylim(0, 0.5)
a1.set_ylabel("Frozen CNN test top-1")
a1.legend(frameon=False, loc="upper left", fontsize=7)
a1.set_title("(a) Only seed 45 changes")
for h, lab, c, ls_, lw_, z in [(h30, "patience 30 (post-hoc)", "#777777", "--", 1.0, 2), (h15, "patience 15 (primary)", "#D55E00", "-", 2.2, 3)]:
    be = int(np.argmin(h["val_loss"])) + 1
    a2.plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], color=c, ls=ls_, lw=lw_, zorder=z,
            label=f"{lab}: stopped ep. {len(h['val_loss'])}, best ep. {be}")
    a2.plot(be, h["val_loss"][be - 1], "v", color=c, ms=6, mec="black", mew=0.4, zorder=4)
a2.axhline(np.log(10), color="#777777", lw=0.8, ls=":")
a2.text(64, 2.64, "dotted line: ln 10 (chance)", fontsize=6.5, ha="right", color="#555555")
a2.set_xlabel("Epoch")
a2.set_ylabel("Validation loss")
a2.set_ylim(1.7, 2.7)
a2.legend(frameon=False, fontsize=6.2, loc="lower left")
a2.set_title("(b) Seed 45 stopped on the plateau")
fig.tight_layout()
save(fig, "cnn_seed45_sensitivity.png")

# ----------------------------------------------- Figure: Transformer per seed
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw={"width_ratios": [1, 1.35]})
offs = np.linspace(-0.24, 0.24, 5)
for j, g in enumerate(TF):
    v = per_seed(g, "test_accuracy")
    a1.plot(np.arange(5) + offs[j], v, "o", color=GROUPS[g][1], ms=4, label=GROUPS[g][0])
    if g != "transformer:face":
        a2.plot(np.arange(5), v, "-o", color=GROUPS[g][1], ms=4, lw=1.2, label=GROUPS[g][0])
        a2.axhline(np.mean(v), color=GROUPS[g][1], lw=0.7, ls=":")
a1.axhline(0.1, color="#777777", lw=0.8, ls=":")
a1.text(4.4, 0.12, "chance", fontsize=7, ha="right", color="#555555")
a1.set_ylim(0, 1)
a1.set_xticks(range(5), [str(s) for s in SEEDS])
a1.set_xlabel("Seed")
a1.set_ylabel("Test top-1 accuracy")
a1.set_title("(a) Full scale, all five inputs")
a2.set_ylim(0.80, 0.95)
a2.set_xticks(range(5), [str(s) for s in SEEDS])
a2.set_xlabel("Seed")
a2.set_title("(b) Zoomed 0.80–0.95; dotted = mean")
a2.legend(frameon=False, fontsize=7, loc="lower left", ncol=2)
a1.legend(frameon=False, fontsize=6.5, loc="center right")
fig.tight_layout()
save(fig, "transformer_seed_performance.png")

# ------------------------------------------- Figure: Transformer per-class F1
four = ["transformer:hand", "transformer:hand_pose", "transformer:face_hand", "transformer:face_hand_pose"]
fig, ax = plt.subplots(figsize=(W, 2.9))
x = np.arange(10)
wd = 0.2
for i, g in enumerate(four):
    mu, sd = per_class[g]
    ax.bar(x + (i - 1.5) * wd, mu, wd, yerr=sd, capsize=1.5, color=GROUPS[g][1], label=GROUPS[g][0],
           error_kw={"lw": 0.6, "ecolor": "#444444"}, edgecolor="white", linewidth=0.3)
ax.set_xticks(x, NAMES)
ax.set_ylim(0, 1.08)
ax.set_ylabel("Test F1 (mean ± SD, 5 seeds)")
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
save(fig, "transformer_per_class_f1.png")
d = per_class["transformer:face_hand"][0] - per_class["transformer:hand"][0]
DATA["face_hand_minus_hand_per_class_f1"] = dict(zip(NAMES, d.round(3).tolist()))


# ------------------------------------------------------- Confusion matrices
def plot_cm(ax, mat, title, cbar=True):
    norm = mat / mat.sum(1, keepdims=True)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            if mat[i, j] > 0:
                ax.text(j, i, int(mat[i, j]), ha="center", va="center", fontsize=6.5,
                        color="white" if norm[i, j] > 0.55 else "#222222")
    ax.set_xticks(range(10), NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10), NAMES)
    ax.set_xlabel("Predicted sign")
    ax.set_ylabel("Actual sign")
    ax.set_title(title)
    ax.grid(False)
    return im


cms = {g: confusion(g) for g in CNN + TF}
for g, fname in [("transformer:hand", "confusion_hand_only.png"), ("transformer:face_hand", "confusion_face_hand.png")]:
    fig, ax = plt.subplots(figsize=(3.9, 3.6))
    im = plot_cm(ax, cms[g], f"{GROUPS[g][0]} Transformer (5 seeds, 630 predictions)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Row-normalised share (cell text = count)")
    save(fig, fname)

diff = cms["transformer:face_hand"] - cms["transformer:hand"]
fig, ax = plt.subplots(figsize=(3.9, 3.6))
lim = np.abs(diff).max()
im = ax.imshow(diff, cmap="RdBu", vmin=-lim, vmax=lim)
for i in range(10):
    for j in range(10):
        if diff[i, j] != 0:
            ax.text(j, i, f"{int(diff[i, j]):+d}", ha="center", va="center", fontsize=6.5)
ax.set_xticks(range(10), NAMES, rotation=45, ha="right")
ax.set_yticks(range(10), NAMES)
ax.set_xlabel("Predicted sign")
ax.set_ylabel("Actual sign")
ax.set_title("Face + Hand minus Hand (counts over 5 seeds)")
ax.grid(False)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.set_label("Change in count (blue = more, red = fewer)")
save(fig, "confusion_difference_face_hand_minus_hand.png")

fig, axes = plt.subplots(1, 2, figsize=(W, 3.3))
for k, (ax, g) in enumerate(zip(axes, CNN)):
    im = plot_cm(ax, cms[g], f"{GROUPS[g][0]} (5 seeds)")
    ax.tick_params(labelsize=6.5)
    if k == 1:
        ax.set_ylabel("")
fig.colorbar(im, ax=axes, fraction=0.025, pad=0.03).set_label("Row-normalised share")
save(fig, "confusion_cnn.png")


def top_conf(mat, k=6):
    off = [(int(mat[i, j]), NAMES[i], NAMES[j]) for i in range(10) for j in range(10) if i != j]
    return [f"{a}→{b} ({n})" for n, a, b in sorted(off, reverse=True)[:k]]


DATA["top_confusions"] = {GROUPS[g][0]: top_conf(cms[g]) for g in CNN + TF}
DATA["confusion_correct_counts"] = {GROUPS[g][0]: dict(zip(NAMES, np.diag(cms[g]).astype(int).tolist())) for g in CNN + TF}
pairs = [("what", "stop"), ("stop", "what"), ("no", "ok"), ("really", "go"), ("what", "fine"), ("what", "come")]
DATA["tracked_confusions"] = {
    GROUPS[g][0]: {f"{NAMES[CLASSES.index(a)]}→{NAMES[CLASSES.index(b)]}": int(cms[g][CLASSES.index(a), CLASSES.index(b)]) for a, b in pairs}
    for g in ["transformer:hand", "transformer:face_hand"]
}

# ----------------------------------------- Figure: accuracy comparison (all)
order = CNN + TF
labels = [GROUPS[g][0] for g in order]
fig, ax = plt.subplots(figsize=(W, 3.0))
x = np.arange(len(order))
for i, (col, lab, hatch) in enumerate([("test_accuracy", "Top-1", None), ("test_macro_f1", "Macro-F1", "///")]):
    mu = [ms(g, col)[0] for g in order]
    sd = [ms(g, col)[1] for g in order]
    ax.bar(x + (i - 0.5) * 0.38, mu, 0.38, yerr=sd, capsize=2, color=[GROUPS[g][1] for g in order],
           hatch=hatch, edgecolor="white" if hatch is None else "black", linewidth=0.3,
           error_kw={"lw": 0.7}, label=lab)
ax.axhline(0.1, color="#777777", lw=0.8, ls=":")
ax.set_xticks(x, labels, rotation=20, ha="right")
ax.set_ylim(0, 1)
ax.set_ylabel("Test score (mean ± SD, 5 seeds)")
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(facecolor="#BBBBBB", label="Top-1 accuracy"),
                   Patch(facecolor="#BBBBBB", hatch="///", edgecolor="black", label="Macro-F1")],
          frameon=False, loc="upper left")
save(fig, "model_accuracy_comparison.png")

# ------------------------------------------------ Figure: paired differences
comp = json.loads((A / "comparisons.json").read_text())
cdict = comp["comparisons"]
fp_order = ["transformer:face_hand", "transformer:hand_pose", "transformer:face_hand_pose",
            "cnn:mobilenet_v3_small_finetuned", "cnn:mobilenet_v3_small", "transformer:face"]
DATA["paired_vs_hand"] = {}
fig, ax = plt.subplots(figsize=(W, 2.6))
for i, g in enumerate(fp_order):
    b = cdict[g]["bootstrap_seed_mean_accuracy_diff"]
    diff_, lo, hi = b["observed_diff"] * 100, b["ci_low"] * 100, b["ci_high"] * 100
    DATA["paired_vs_hand"][GROUPS[g][0]] = {"diff_pts": round(diff_, 1), "ci_pts": [round(lo, 1), round(hi, 1)],
                                            "holm_p": cdict[g]["holm_bootstrap_p"], "bootstrap_p": b["p_value"]}
    y = len(fp_order) - 1 - i
    ax.plot([lo, hi], [y, y], color=GROUPS[g][1], lw=2)
    ax.plot(diff_, y, "o", color=GROUPS[g][1], ms=6, mec="black", mew=0.4)
    hp = cdict[g]["holm_bootstrap_p"]
    ax.text(14, y, f"{diff_:+.1f} [{lo:+.1f}, {hi:+.1f}]   Holm p {'< 0.001' if hp < 0.001 else f'{hp:.3f}'}",
            va="center", fontsize=7.5)
ax.axvline(0, color="#555555", lw=0.9, ls="--")
ax.set_yticks(range(len(fp_order)), [GROUPS[g][0] for g in reversed(fp_order)])
ax.set_xlim(-90, 12)
ax.set_xlabel("Difference in top-1 vs Hand Transformer (percentage points), 95% signer-cluster CI")
ax.grid(axis="y", visible=False)
save(fig, "paired_differences_forest.png")

# ------------------------------------------- Figure: computational comparison
lat = {}
for key, lab in [("hand", "Hand"), ("hand_app", "Hand (as website runs it)"), ("face_hand", "Face + Hand"),
                 ("face_hand_pose", "Face + Hand + Pose"), ("cnn", "Frozen CNN"), ("cnn_finetuned", "Fine-tuned CNN")]:
    j = json.loads((ROOT / f"outputs/custom10/latency/{key}.json").read_text())
    L = j["latency_s"]
    lat[lab] = {"decode": L["decode_s"]["mean"], "features": L["extract_s"]["mean"], "model": L["forward_s"]["mean"],
                "total_mean": L["total_s"]["mean"], "total_median": L["total_s"]["median"], "total_p95": L["total_s"]["p95"],
                "clips_per_s": j["throughput_clips_per_s"], "peak_rss_mb": j["memory_mb"]["peak"],
                "state_dict_mb": j["state_dict_mb"], "params": j["params"], "trainable_params": j["trainable_params"],
                "mean_frames": j["mean_frames"], "clips": j["clips_measured"]}
DATA["latency_1nov"] = lat
fig, ax = plt.subplots(figsize=(W, 2.6))
names = list(lat)[::-1]
left = np.zeros(len(names))
for part, c, lab in [("decode", "#BBBBBB", "Video decoding"), ("features", "#0072B2", "Feature extraction (MediaPipe / frame resize)"),
                     ("model", "#E69F00", "Model forward pass (2–4 ms, too small to see)")]:
    v = np.array([lat[n][part] for n in names])
    ax.barh(names, v, left=left, color=c, label=lab, edgecolor="white", linewidth=0.4)
    left += v
for i, n in enumerate(names):
    ax.plot(lat[n]["total_median"], i, "|", color="black", ms=14, mew=1.6, zorder=4)
    ax.text(3.05, i, f"mean {lat[n]['total_mean']:.2f} | median {lat[n]['total_median']:.2f} | p95 {lat[n]['total_p95']:.2f} s",
            va="center", fontsize=6.8)
ax.axvline(2.0, color="#D55E00", lw=0.9, ls="--")
ax.text(1.98, 5.55, "threshold: median ≤ 2.0 s", fontsize=6.8, color="#D55E00", ha="right")
ax.set_xlabel("End-to-end latency per clip, laptop CPU (s): bars = mean split by stage, black tick = median")
ax.set_xlim(0, 4.9)
ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=3)
ax.grid(axis="y", visible=False)
save(fig, "model_inference_comparison.png")

dev = json.loads((A / "device_comparison.json").read_text())["models"]
tc = {
    "Hand Transformer": (dev["transformer:hand"]["cpu"]["training_time_seconds_mean"], dev["transformer:hand"]["gpu"]["training_time_seconds_mean"]),
    "Face + Hand Transformer": (dev["transformer:face_hand"]["cpu"]["training_time_seconds_mean"], dev["transformer:face_hand"]["gpu"]["training_time_seconds_mean"]),
    "Fine-tuned CNN": (dev["cnn:finetuned"]["cpu"]["training_time_seconds_mean"], dev["cnn:finetuned"]["gpu"]["training_time_seconds_mean"]),
    "Frozen CNN (head only)": (ms("cnn:mobilenet_v3_small", "training_time_seconds")[0], None),
}
DATA["training_seconds_per_run"] = {k: {"cpu": v[0], "gpu": v[1]} for k, v in tc.items()}
fig, ax = plt.subplots(figsize=(W, 2.4))
names = list(tc)[::-1]
y = np.arange(len(names))
cpu = [tc[n][0] for n in names]
gpu = [tc[n][1] if tc[n][1] else np.nan for n in names]
for yi, c, g in zip(y, cpu, gpu):
    if not np.isnan(g):
        ax.plot([g, c], [yi, yi], color="#BBBBBB", lw=1, zorder=1)
ax.plot(cpu, y, "o", color="#555555", ms=7, label="Laptop CPU", zorder=3)
ax.plot(gpu, y, "s", color="#56B4E9", ms=7, label="NVIDIA L4 GPU", zorder=3)
for yi, c, g in zip(y, cpu, gpu):
    ax.text(c * 1.25, yi, f"{c:,.0f} s", va="center", fontsize=7)
    if not np.isnan(g):
        ax.text(g / 1.25, yi, f"{g:,.0f} s", va="center", ha="right", fontsize=7)
ax.set_xscale("log")
ax.set_xlim(4, 40000)
ax.set_ylim(-0.6, len(names) - 0.4)
ax.set_yticks(y, names)
ax.set_xlabel("Mean training time per run (s, logarithmic scale)")
ax.legend(frameon=False, loc="lower right")
ax.grid(axis="y", visible=False)
save(fig, "model_training_cost.png")

# ------------------------------------------------ Figure: missing-hand robustness
st = read_csv(ROOT / "outputs/custom10/robustness/stress_test.csv")
fig, ax = plt.subplots(figsize=(W * 0.62, 2.7))
DATA["robustness"] = {}
for mode, g in [("hand", "transformer:hand"), ("hand_pose", "transformer:hand_pose"), ("face_hand", "transformer:face_hand"),
                ("face_hand_pose", "transformer:face_hand_pose")]:
    xs, mus, sds = [], [], []
    for frac in ["0.0", "0.25", "0.5", "0.75"]:
        v = [float(r["accuracy"]) for r in st if r["mode"] == mode and r["face_removed"] == "False" and float(r["hand_frames_dropped"]) == float(frac)]
        assert len(v) == 5, (mode, frac, len(v))
        xs.append(float(frac) * 100)
        mus.append(np.mean(v))
        sds.append(np.std(v, ddof=1))
    DATA["robustness"][GROUPS[g][0]] = [round(m, 3) for m in mus]
    ax.errorbar(xs, mus, yerr=sds, marker="o", ms=4, capsize=2, lw=1.3, color=GROUPS[g][1], label=GROUPS[g][0])
ax.set_xticks([0, 25, 50, 75])
ax.set_xlabel("Hand-detected frames removed (%)")
ax.set_ylabel("Test top-1 (mean ± SD)")
ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=7, loc="lower left")
save(fig, "missing_hand_robustness.png")

# ------------------------------------------------ Figure: FER-2013
fer_classes = ["angry", "happy", "neutral", "sad", "surprise"]
rec = {}
for arch in ["small_cnn", "resnet18"]:
    r = np.array([[json.loads((ROOT / f"outputs/fer2013/runs/{arch}/seed{s}/test_metrics.json").read_text())["per_class"][c]["recall"]
                   for c in fer_classes] for s in [42, 43, 44]])
    f1 = [json.loads((ROOT / f"outputs/fer2013/runs/{arch}/seed{s}/test_metrics.json").read_text())["macro_f1"] for s in [42, 43, 44]]
    acc = [json.loads((ROOT / f"outputs/fer2013/runs/{arch}/seed{s}/test_metrics.json").read_text())["accuracy"] for s in [42, 43, 44]]
    rec[arch] = r
    DATA[f"fer_{arch}"] = {"recall_mean": dict(zip(fer_classes, r.mean(0).round(3).tolist())),
                           "recall_sd": dict(zip(fer_classes, r.std(0, ddof=1).round(3).tolist())),
                           "test_macro_f1": [round(v, 4) for v in f1], "test_accuracy": [round(v, 4) for v in acc]}
with open(ROOT / "outputs/fer2013/runs/resnet18/seed44/test_confusion_matrix.csv", newline="") as f:
    _rows = list(csv.reader(f))
assert _rows[0][1:] == fer_classes and [r[0] for r in _rows[1:]] == fer_classes
cmf = np.array([[int(v) for v in r[1:]] for r in _rows[1:]], dtype=float)
DATA["fer_resnet18_seed44_confusion"] = cmf.astype(int).tolist()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.8), gridspec_kw={"width_ratios": [1.3, 1]})
x = np.arange(5)
for i, (arch, lab, c) in enumerate([("small_cnn", "Small CNN @48", "#BBBBBB"), ("resnet18", "ResNet-18 @112 (selected)", "#009E73")]):
    b = a1.bar(x + (i - 0.5) * 0.38, rec[arch].mean(0), 0.38, yerr=rec[arch].std(0, ddof=1), capsize=2, color=c, label=lab,
               error_kw={"lw": 0.7}, edgecolor="white")
a1.set_xticks(x, [c.capitalize() for c in fer_classes])
a1.set_ylim(0, 1)
a1.set_ylabel("FER-2013 test recall (mean ± SD, 3 seeds)")
a1.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
a1.set_title("(a) Per-class recall")
norm = cmf / cmf.sum(1, keepdims=True)
im = a2.imshow(norm, cmap="Greens", vmin=0, vmax=1)
for i in range(5):
    for j in range(5):
        a2.text(j, i, int(cmf[i, j]), ha="center", va="center", fontsize=6.5, color="white" if norm[i, j] > 0.55 else "#222222")
a2.set_xticks(range(5), [c.capitalize() for c in fer_classes], rotation=45, ha="right")
a2.set_yticks(range(5), [c.capitalize() for c in fer_classes])
a2.set_xlabel("Predicted")
a2.set_ylabel("Actual")
a2.set_title("(b) Deployed ResNet-18 (seed 44)")
a2.grid(False)
fig.colorbar(im, ax=a2, fraction=0.046, pad=0.04)
fig.tight_layout()
save(fig, "fer2013_per_class_performance.png")

(OUT / "figure_data.json").write_text(json.dumps(DATA, indent=1, default=float), encoding="utf-8")
print("wrote figure_data.json")

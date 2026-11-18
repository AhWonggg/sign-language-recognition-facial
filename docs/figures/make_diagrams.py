"""Draw the two methodology diagrams (Figures 3.1 and 3.2) as PNGs.

No data is read; the boxes restate the implemented workflow and the prototype
architecture (app.py, src/inference.py, src/facial_affect.py,
src/interpretation.py). Run from the repository root:

    python docs/figures/make_diagrams.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300, "savefig.bbox": "tight"})
EDGE, ACCENT, FILL_A = "#555555", "#0072B2", "#E8F1F8"


def box(ax, x, y, w, h, title, lines=(), accent=False, fill=None, ts=8.5, ls=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill or (FILL_A if accent else "white"), ec=ACCENT if accent else EDGE,
                                lw=1.6 if accent else 1.0))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=ts, fontweight="bold")
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.55 - i * 0.29, line, ha="center", va="top", fontsize=ls, color="#333333")


def arrow(ax, x1, y1, x2, y2, label=None, connectionstyle="arc3"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, color=EDGE, lw=1,
                                 connectionstyle=connectionstyle))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.08, label, ha="center", va="bottom", fontsize=6.5, color="#555555")


# ---------------------------------------------------------------- Figure 3.1
fig, ax = plt.subplots(figsize=(7.6, 4.6))
ax.set_xlim(0, 13.2)
ax.set_ylim(0, 8.8)
ax.axis("off")
lanes = [(5.95, 2.6, "A  Sign-recognition experiments (WLASL + ASL Citizen)", "#F5F5F5"),
         (2.95, 2.6, "B  Facial-expression experiments (FER-2013)", "#F3F8F3"),
         (0.05, 2.6, "C  Prototype integration (no joint training)", "#F8F3EE")]
for y, h, label, c in lanes:
    ax.add_patch(FancyBboxPatch((0.05, y), 13.1, h, boxstyle="round,pad=0,rounding_size=0.1", fc=c, ec="#DDDDDD", lw=0.8))
    ax.text(0.2, y + h - 0.12, label, fontsize=7.5, fontweight="bold", va="top", color="#444444")
bw, bh, yA = 2.85, 1.6, 6.15
xs = [0.25, 3.5, 6.75, 10.0]
K = dict(ts=7.6, ls=6.4)
box(ax, xs[0], yA, bw, bh, "1 Dataset", ["357 clips, 10 signs", "6 variant clips excluded", "duplicate audit"], **K)
box(ax, xs[1], yA, bw, bh, "2 Signer split", ["185 / 46 / 126 clips", "33 / 11 / 13 signers", "0 shared signers"], **K)
box(ax, xs[2], yA, bw, bh, "3 Preprocessing", ["MediaPipe landmarks", "(Transformer track)", "32 frames (CNN track)"], **K)
box(ax, xs[3], yA, bw, bh, "4 Train, test once", ["5 landmark inputs +", "2 CNN variants", "seeds 42-46; paired tests"], accent=True, **K)
for a, b in zip(xs[:-1], xs[1:]):
    arrow(ax, a + bw, yA + bh / 2, b, yA + bh / 2)
yB = 3.15
box(ax, xs[0], yB, bw, bh, "5 FER-2013 audit", ["duplicates removed", "5 classes kept", "test split untouched"], **K)
box(ax, xs[1], yB, bw, bh, "6 Train 2 recipes", ["small CNN @48 px", "ResNet-18 @112 px", "3 seeds each (GPU)"], **K)
box(ax, xs[2], yB, bw, bh, "7 Select on val", ["ResNet-18, seed 44", "choice saved first", "one test pass"], accent=True, **K)
arrow(ax, xs[0] + bw, yB + bh / 2, xs[1], yB + bh / 2)
arrow(ax, xs[1] + bw, yB + bh / 2, xs[2], yB + bh / 2)
yC = 0.3
box(ax, 4.6, yC, 4.0, bh, "8 Web prototype", ["hand-only sign model + FER model", "run independently, plainly paired", "parity 126/126, latency, self-test"], accent=True, **K)
xv = xs[3] + bw / 2
ax.plot([xv, xv], [yA, yC + bh / 2], color=EDGE, lw=1)
arrow(ax, xv, yC + bh / 2, 8.6, yC + bh / 2)
ax.text(xv - 0.12, 2.35, "hand-only sign\ncheckpoint", ha="right", fontsize=6.3, color="#555555")
arrow(ax, xs[2] + bw / 2, yB, 7.4, yC + bh)
ax.text(xs[2] + bw / 2 - 0.55, 2.45, "expression\ncheckpoint", ha="right", fontsize=6.3, color="#555555")
fig.savefig(OUT / "research_workflow.png")
plt.close(fig)
print("wrote research_workflow.png")

# ---------------------------------------------------------------- Figure 3.2
fig, ax = plt.subplots(figsize=(6.0, 6.6))
ax.set_xlim(0, 12)
ax.set_ylim(0, 13.2)
ax.axis("off")
W2, H2 = 5.2, 1.25
cx = 6
box(ax, cx - 3, 11.7, 6, H2, "Browser", ["webcam recording (WebM) or file upload"])
box(ax, cx - 3, 10.0, 6, H2, "Flask app.py (127.0.0.1)", ["type and size checks; fresh temp directory"])
box(ax, cx - 3, 8.3, 6, H2, "OpenCV decode", ["undecodable or > 450 frames rejected"])
arrow(ax, cx, 11.7, cx, 10.0 + H2)
arrow(ax, cx, 10.0, cx, 8.3 + H2)
lx, rx = 0.5, 6.3
ax.text(lx + W2 / 2, 7.75, "Sign recognition", ha="center", fontsize=7.5, fontweight="bold", color="#444444")
ax.text(rx + W2 / 2, 7.75, "Facial expression (separate model)", ha="center", fontsize=7.5, fontweight="bold", color="#444444")
for i, (t, l) in enumerate([("MediaPipe HandLandmarker", "VIDEO mode, new tracker per request"),
                            ("Hand features", "132 per frame; 134 frames + mask"),
                            ("Hand-only Transformer", "top-5 signs; top-1 < 0.55 = no result")]):
    box(ax, lx, 6.2 - i * 1.7, W2, H2, t, [l])
for i, (t, l) in enumerate([("Face crops", "16 sampled frames; 1.2 x face box"),
                            ("FER-2013 ResNet-18", "48 x 48 grey; scores averaged"),
                            ("Facial expression", "happy, angry, sad, surprise, neutral")]):
    box(ax, rx, 6.2 - i * 1.7, W2, H2, t, [l])
arrow(ax, cx, 8.3, lx + W2 / 2, 6.2 + H2, connectionstyle="arc3,rad=0.1")
arrow(ax, cx, 8.3, rx + W2 / 2, 6.2 + H2, connectionstyle="arc3,rad=-0.1")
for x0 in (lx, rx):
    arrow(ax, x0 + W2 / 2, 6.2, x0 + W2 / 2, 4.5 + H2)
    arrow(ax, x0 + W2 / 2, 4.5, x0 + W2 / 2, 2.8 + H2)
box(ax, cx - 3.4, 1.1, 6.8, H2, "Plain pairing", ["e.g. REALLY · Facial expression: Surprise"], accent=True)
arrow(ax, lx + W2 / 2, 2.8, cx - 1.0, 1.1 + H2)
arrow(ax, rx + W2 / 2, 2.8, cx + 1.0, 1.1 + H2)
ax.text(cx, 0.55, "Result page / JSON with timings and detection rates; temp directory deleted", ha="center", fontsize=7, color="#333333")
arrow(ax, cx, 1.1, cx, 0.8)
fig.savefig(OUT / "prototype_architecture.png")
plt.close(fig)
print("wrote prototype_architecture.png")

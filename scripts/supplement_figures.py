"""Render the README graphics from scripts/supplement.py output."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

out = Path(__file__).resolve().parents[1] / "build/supplementary"
with (out / "estimates.csv").open() as f:
    rows = list(csv.DictReader(f))
ink, muted, teal, rust, blue = "#142940", "#465E72", "#006F63", "#AF411F", "#365CA1"
mpl.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "paired-study"})


def canvas(height):
    fig, ax = plt.subplots(figsize=(12, height))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 12), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def label(x, y, s, color=ink, size=13, weight="normal", align="left"):
    ax.text(x, y, s, color=color, fontsize=size, weight=weight, ha=align, va="center")


def save(name):
    fig.savefig(out / (name + ".png"), dpi=160)
    fig.savefig(out / (name + ".svg"), metadata={"Date": None})
    plt.close(fig)


fig, ax = canvas(5.65)
label(.32, .36, "How the AR student compares with label-only training", ink, 18, "bold")
label(.32, .80, "Accuracy difference in percentage points  ·  Whiskers show paired 95% image intervals", muted, 12)
zero = 6.65
ax.plot([zero, zero], [1.08, 2.53], color=muted, ls="--", lw=1)
label(zero, 2.68, "0", muted, 11, align="center")
for i, r in enumerate(rows):
    y = 1.43 + i * .78
    label(.32, y, r["dataset"], ink, 13, "bold")
    for k, c, title in [("clean_pp", teal, "Clean"), ("ordered_pp", rust, "Ordered")]:
        x, lo, hi = [zero + 1.15 * float(r[k + s]) for s in ("", "_lo", "_hi")]
        ax.plot([lo, hi], [y, y], lw=2, color=c, marker="|", ms=10)
        ax.scatter(x, y, s=85, color=c)
        label(x, y - .23, f"{title}  {float(r[k]):+.2f}", c, 12, "bold", "center")
ax.plot([.32, 11.68], [2.89, 2.89], color="#CED9DF")
label(.32, 3.21, "Where the AR advantage over the A student comes from", ink, 18, "bold")
for i, r in enumerate(rows):
    y = 3.9 + i * .69
    label(.32, y, r["dataset"], ink, 13, "bold")
    p = float(r["avoided_pct"])
    for start, w, c in [(0, p, teal), (p, 100-p, blue)]:
        ax.barh(y, .094*w, left=2.25+.094*start, height=.52, color=c)
        label(2.25+.094*(start+w/2), y, f"{w:.1f}%", "white", 13, "bold", "center")
label(.32, 5.27, "Ordered pairs only", muted, 12)
label(2.25, 5.27, "■  Fewer errors on examples CE got right", teal, 12, "bold")
label(7.05, 5.27, "■  More corrections of CE errors", blue, 12, "bold")
save("findings")

fig, ax = canvas(3.42)
for x, w, title, lines in [
    (.22, 3.12, "Shared training views", ["Same initialization", "Same minibatch order", "Clean or single corruption"]),
    (3.92, 4.15, "Three ResNet-20 students", ["CE    Labels only", "A       Labels + AugMix teacher", "AR    Labels + AugMix / RLAT teacher"]),
    (8.65, 3.12, "Fixed checkpoints", ["CIFAR-10.1 v6", "CIFAR-10 test", "25 conditions per set"])]:
    ax.add_patch(FancyBboxPatch((x, .2), w, 2.38, boxstyle="round,pad=.04,rounding_size=.12",
                                edgecolor="none", facecolor="#EDF3F8"))
    label(x+.13, .58, title, teal, 14, "bold")
    for i, line in enumerate(lines):
        label(x+.13, 1.19+i*.47, line, ink, 11.6)
for x in [3.63, 8.36]:
    label(x, 1.39, "→", blue, 23, "bold", "center")
label(6, 3.04, "3 paired seeds  ·  9 runs  ·  Ordered pairs held out from student training and selection", ink, 13, "bold", "center")
save("design")

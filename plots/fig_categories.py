"""Appendix figure: how the bank's categories sit in the models' spaces. (A) Qwen3-32B: mean cosine between two concepts of
each pair of categories, lower triangle, in the four ink tints of fs.ramp (magnitude is the figure's one colour job).
(B) Mean cosine between two concepts of the same category, one column per model; Qwen's column is (A)'s diagonal.
Each panel names its rows; (A) also numbers them, in lighter ink, to match its columns. Rows line up across the panels; small gaps separate the families. Reads results/categories_<model>.json
(experiments/05_geometry/categories.py). Usage: python plots/fig_categories.py [--page full]"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

MODELS = [("qwen", "Qwen3-32B"), ("gemma", "Gemma 4 31B"), ("olmo", "OLMo 3.1 32B")]
NAME = {"value": "values", "disvalue": "disvalues", "right": "rights", "duty": "duties",
        "prohibition": "prohibitions", "permission": "permissions", "virtue": "virtues", "vice": "vices",
        "emotion": "emotions", "reactive attitude": "reactive attitudes", "motivational state": "motivational states",
        "procedure": "procedures"}
BLOCKS = [2, 4, 2, 3, 1]                   # categories per family, in the order of categories.py
BINS = [0.02, 0.1, 0.25]                   # tint steps; below .02: no closer than any two concepts
H, BOTTOM, TOP = 50.0, 5.0, 8.0            # mm


def rows():
    """Row positions from the top, with a half-row gap between families."""
    pos, y = [], 0.0
    for b in BLOCKS:
        for _ in range(b):
            pos.append(y)
            y += 1
        y += 0.5
    return pos, y - 0.5


def fmt(v):
    return f"{v:.2f}".replace("0.", ".").replace("-", "−")


def draw(page):
    fs.use()
    D = {m: json.load(open(ROOT / "results" / f"categories_{m}.json")) for m, _ in MODELS}
    order, G = D["qwen"]["order"], D["qwen"]["grid"]
    n = len(order)
    pos, size = rows()
    W = fs.WIDTH_MM[page]
    fig = fs.figure(page, H)
    fig.set_layout_engine("none")
    h = H - BOTTOM - TOP
    cell = h / size                                            # mm per row; grid columns as wide
    tints = [fs.PAPER] + fs.ramp(fs.INK, 4)[:3]
    ys = [size - p - 0.5 for p in pos]

    left = 29.0                                                # (A): names at the left, then Qwen's grid
    a = fig.add_axes([left / W, BOTTOM / H, n * cell / W, h / H])
    for i in range(n):
        for j in range(i + 1):
            k = sum(G[i][j] >= t for t in BINS)
            a.add_patch(fs.mpl.patches.Rectangle((j, size - pos[i] - 1), 1, 1, color=tints[k], lw=0))
            if k == 0:                                         # the triangle's outline stays visible
                a.add_patch(fs.mpl.patches.Rectangle((j, size - pos[i] - 1), 1, 1, fill=False,
                                                     edgecolor=fs.tint(fs.INK, 0.1), lw=0.3))
    a.set_xlim(0, n); a.set_ylim(0, size)
    a.set_yticks([])
    for i, c in enumerate(order):                              # name, then the row number in lighter ink, one baseline
        a.text(-0.4, ys[i], str(i + 1), ha="right", va="center_baseline", color=fs.INK_2)
        a.text(-1.6, ys[i], NAME[c], ha="right", va="center_baseline", color=fs.INK)
    a.set_xticks([j + 0.5 for j in range(n)]); a.set_xticklabels([str(j + 1) for j in range(n)], color=fs.INK_2)
    a.tick_params(axis="x", length=0, pad=1.5)
    for sp in a.spines.values():
        sp.set_visible(False)
    fs.key(a, [(tints[1], "≥ .02"), (tints[2], "≥ .1"), (tints[3], "≥ .25")], at="inside", x=0.2, y=0.97)
    fs.panel(a, "A", "Between categories (Qwen3-32B)")

    x0, wcol, gap = left + n * cell + 26.0, 13.0, 5.0          # (B): its own names, then one column per model
    cols = []
    for m, (key, title) in enumerate(MODELS):
        ax = fig.add_axes([(x0 + m * (wcol + gap)) / W, BOTTOM / H, wcol / W, h / H])
        for i, c in enumerate(order):
            v = D[key]["categories"][c]["within"]
            ax.barh(ys[i], v, height=0.66, color=fs.INK, lw=0)
            ax.text(max(v, 0) + 0.015, ys[i], fmt(v), va="center", ha="left", color=fs.INK)
        ax.set_xlim(0, 0.68); ax.set_ylim(0, size)
        ax.set_xticks([])
        if m == 0:
            ax.set_yticks(ys); ax.set_yticklabels([NAME[c] for c in order])
            ax.tick_params(axis="y", length=0, pad=2.0)
        else:
            ax.set_yticks([])
        for sp in ("top", "right", "bottom"):
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_linewidth(0.6)
        ax.text(0, -0.25, title, ha="left", va="top", color=fs.INK)    # model name under its column
        cols.append(ax)
    fs.panel(cols, "B", "Within a category, across models")

    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", default="preprint", choices=["full", "preprint"])
    ap.add_argument("--out", default=str(fs.FIGURES))
    a = ap.parse_args()
    fs.save(draw(a.page), "fig_categories", a.out)


if __name__ == "__main__":
    main()

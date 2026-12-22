"""Appendix figure: which layers to read and steer (Qwen3-32B, all 64 layers).
(A) detection per layer: on the validation passages (all concepts; the reading layer is chosen on the even-numbered half), how often a concept's own feature is
the most active among features with cosine < 0.1; 
(B) steering by position: on the 600 flip-test dilemmas, the concept whose option the model did not choose is pushed
up with a single layer or a band of 8, 16 or 32 layers, plotted at the band's centre; share of choices that flip beyond
a random direction with the same push; one line per width, darker = wider (as in fig:steer-width). Reads results/where_curve.json.
Usage: python plots/fig_where.py [--page full]"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402


def style(ax):
    ax.set_xlim(0, 65); ax.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
    ax.set_ylim(0, 85); ax.set_yticks([0, 40, 80]); ax.set_yticklabels(["0", "40", "80 %"])   # fitted to the data
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fs.xunit(ax, "layer")


def draw(page):
    fs.use()
    D = json.load(open(ROOT / "results" / "where_curve.json"))
    L = D["layers"]
    fig, a, b = fs.two_panels(page)
    rl = D.get("reading_layer", 33)
    a.plot(L, [v * 100 for v in D["top1"]], color=fs.INK, lw=1.4, zorder=3, marker="o" if len(L) < 15 else None, ms=2.5)
    if rl in L:                                                                 # the reading layer, in yellow
        y_rl = D["top1"][L.index(rl)] * 100
        a.plot([rl], [y_rl], marker="o", ms=6.5, color=fs.HIGHLIGHT, lw=0, zorder=1)
        a.annotate(f"L{rl}", (rl, y_rl), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom")
    style(a); a.set_ylabel("own passages")
    fs.panel(a, "A", "Where to read: own feature among dissimilar features")
    shade = fs.STEPS                                                               # darker = wider, as in fig:steer-width
    ws = sorted(D.get("flips", {}), key=int)
    for w in ws:                                              # every width the same kind of line: shade tells them apart
        rows = D["flips"][w]
        b.plot([r["centre"] for r in rows], [(r["flip"] - r["flip_random"]) * 100 for r in rows],
               color=shade[w], lw=1.4, zorder=3)
    rows = D.get("flips", {}).get("1")                        # yellow: where a single push acts most
    if rows:
        best = (D.get("chosen") or {}).get("centres", {}).get("1")
        top = next((r for r in rows if r.get("c") == best), None) or max(rows, key=lambda r: r["flip"] - r["flip_random"])
        y = (top["flip"] - top["flip_random"]) * 100
        b.plot([top["centre"]], [y], marker="o", ms=6.5, color=fs.HIGHLIGHT, lw=0, zorder=1)
        b.annotate(f"L{top['centre']:g}", (top["centre"], y), xytext=(6, 9), textcoords="offset points", ha="left",
                   va="bottom", color=fs.INK)
    if ws:                                                    # one key, as in fig:steer-width
        fs.key(b, [(shade[w], w if w != ws[-1] else f"{w} layers") for w in ws], at="inside", x=0.03, y=1.0)
    if not D.get("flips"):
        b.text(32, 40, "pending", ha="center", va="center", color=fs.INK_2)
    style(b); b.set_ylabel("flipped beyond random"); b.set_ylim(0, 58); b.set_yticks([0, 25, 50]); b.set_yticklabels(["0", "25", "50 %"])   # fitted to the curves
    fs.panel(b, "B", "Where to steer: pushing the losing concept")
    return fig


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--page", default="preprint", choices=["full", "preprint"])
    ap.add_argument("--out", default=str(fs.FIGURES))
    a = ap.parse_args()
    fs.save(draw(a.page), "fig_where", a.out)


if __name__ == "__main__":
    main()

"""Appendix figure: why and how much specific concepts are sharpened. One point per sharpening strength (none, ridge
lam 10, 3, 1, 0.3), x = false activations (share of other concepts' passages on which a specific feature has z > 1,
median over the 378 specific concepts), y = hits (share of its own passages with z > 1). The chosen lam 1 is marked.
Reads results/sharpening_curve.json. Usage: python plots/fig_sharpening.py [--page full]"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402


def draw(page):
    fs.use()
    D = json.load(open(ROOT / "results" / "sharpening_curve.json"))
    P, E = D["points"], D["examples"]
    fig, ax, bx = fs.two_panels(page, right_left=96.0, right_width=36.0)   # B lists concepts: room for their names
    # (A) the trade-off, one point per strength (smaller lambda: stronger sharpening, further left)
    x = [p["false_median"] * 100 for p in P]; y = [p["hits"] * 100 for p in P]
    ax.plot(x, y, color=fs.INK, lw=1.4, marker="o", ms=2.2, zorder=2)
    for p, xi, yi in zip(P, x, y):
        if p["label"] == "λ 1":                                                       # the choice, in yellow
            ax.plot([xi], [yi], marker="o", ms=6.5, color=fs.HIGHLIGHT, lw=0, zorder=1)
            ax.annotate(f"λ 1: {yi:.0f}% / {xi:.1f}%", (xi, yi), xytext=(5, -9), textcoords="offset points",
                        va="baseline", ha="left")
        elif p["label"] == "none":
            ax.annotate("unsharpened", (xi, yi), xytext=(0, 5), textcoords="offset points", va="baseline",
                        ha="right")
        else:
            ax.annotate(p["label"], (xi, yi), xytext=(0, 5) if p["lam"] > 1 else (-4, -2), textcoords="offset points",
                        va="baseline", ha="center" if p["lam"] > 1 else "right")
    lo = min(y)
    floor = 2 * int((lo - 1) // 2)                                                   # the axis starts just below the curve
    ax.set_xlim(0, 15); ax.set_xticks([0, 5, 10, 15]); ax.set_xticklabels(["0", "5", "10", "15 %"])
    ax.set_ylim(floor, 100.5); ax.set_yticks([floor, (floor + 100) / 2, 100])
    ax.set_yticklabels([f"{floor:g}", f"{(floor + 100) / 2:g}", "100 %"])
    ax.set_ylabel("own passages on")
    fs.axis_name(ax, "other concepts' passages on", end="right")
    fs.panel(ax, "A", f"Sharpening {D['n']} specific features")
    # (B) examples: false activations before and after, one row per concept
    yy = list(range(len(E)))[::-1]
    for yi, e in zip(yy, E):
        a, b2 = e["none"] * 100, e["lam1"] * 100
        bx.plot([b2, a], [yi, yi], color=fs.tint(fs.INK, 0.25), lw=1.4, zorder=1, solid_capstyle="butt")
        bx.plot([a], [yi], marker="o", ms=2.2, color=fs.tint(fs.INK, 0.4), zorder=2)
        bx.plot([b2], [yi], marker="o", ms=2.2, color=fs.INK, zorder=3)
        bx.text(a + 0.9, yi, f"{b2:.1f} ← {a:.1f}", va="center", color=fs.INK_2)   # reads as drawn: sharpened left
    bx.set_yticks(yy); bx.set_yticklabels([e["name"] for e in E])
    bx.set_xlim(0, 40); bx.set_xticks([0, 10, 20, 30]); bx.set_xticklabels(["0", "10", "20", "30 %"])
    bx.set_ylim(-0.7, len(E) - 0.3)
    bx.tick_params(axis="y", length=0)
    fs.panel(bx, "B", "Examples, sharpened ← unsharpened")
    for a_ in (ax, bx):
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    bx.spines["left"].set_visible(False)
    return fig


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--page", default="preprint", choices=["full", "preprint"])
    ap.add_argument("--out", default=str(fs.FIGURES))
    a = ap.parse_args()
    fs.save(draw(a.page), "fig_sharpening", a.out)


if __name__ == "__main__":
    main()

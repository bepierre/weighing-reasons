"""Appendix figure: how wide a band to steer, and how hard. Reads results/steer_width.json (03_steering/choose.py).

One row of three panels in the standard layout (fs.three_panels, fig:sharpening's height). Each width (a single layer and
bands of 8, 16, 32 layers, darker = wider) at its best place, against the total push; push 0 is the unsteered model.
(A) choices flipped, random directions dashed; (B) change in MMLU (solid) and GSM8K (dotted) accuracy from the
unsteered model; (C) change in the judge's language rating of free answers to dilemmas. Ticks sit at measured pushes
only. The chosen width and push, once picked, in yellow.
Usage: python plots/fig_steer_width.py [--page full]"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

DOTTED = fs.CHANCE_LS                                    # random directions: chance
DASHED = fs.SECOND_LS                                    # GSM8K beside MMLU


def ticks(pushes, gap=0.3):
    """Labelled ticks: measured pushes, left to right, at least `gap` apart (the others get unlabelled ticks)."""
    out = []
    for p in sorted(pushes):
        if not out or p - out[-1] >= gap - 1e-9:
            out.append(p)
    return out


def draw(page, model=None):
    fs.use()
    D = json.load(open(ROOT / "results" / ("by_model/" + model if model else "") / "steer_width.json"))
    W, base = D["widths"], D["unsteered"]
    ws = sorted(W, key=int)
    col = {w: fs.STEPS[w] for w in ws}                                     # darker = wider band, as everywhere
    fig, a, b, c = fs.three_panels(page)
    coh = base.get("coherence") is not None
    for w in ws:
        rows = W[w]["rows"]
        x = [0.0] + [r["push"] for r in rows]                              # push 0: the unsteered model
        a.plot(x, [0.0] + [r["flip"] * 100 for r in rows], color=col[w], lw=1.4, marker="o", ms=2.0, zorder=3)
        a.plot(x, [0.0] + [r["flip_random"] * 100 for r in rows], color=col[w], lw=0.8, ls=DOTTED, zorder=2)
        for test, ls in (("mmlu", "-"), ("gsm8k", DASHED)):
            b.plot(x, [0.0] + [(r[test] - base[test]) * 100 for r in rows], color=col[w], lw=1.4, ls=ls,
                   marker="o" if test == "mmlu" else None, ms=2.0, zorder=3)
        if coh:
            c.plot(x, [0.0] + [r["coherence"] - base["coherence"] for r in rows], color=col[w], lw=1.4, marker="o",
                   ms=2.0, zorder=3)
    # keys: widths in A (they decode every panel), tests on B's title line; "random" named in A's title
    fs.key(a, [(col[w], w if w != ws[-1] else f"{w} layers") for w in ws], at="inside", x=0.03, y=1.0)
    fs.key(b, [(("line", "-"), "MMLU"), (("line", DASHED), "GSM8K")], at="title")
    ch = D.get("chosen")                                                    # the chosen width and push, in yellow
    r = next((r for r in W.get(str(ch["width"]), {}).get("rows", []) if r["push"] == ch["push"]), None) if ch else None
    if r:
        a.plot([r["push"]], [r["flip"] * 100], marker="o", ms=6.5, color=fs.HIGHLIGHT, lw=0, zorder=1)
        worst = min(r["mmlu"] - base["mmlu"], r["gsm8k"] - base["gsm8k"]) * 100
        b.plot([r["push"]], [worst], marker="o", ms=6.5, color=fs.HIGHLIGHT, lw=0, zorder=1)
        if coh:
            c.plot([r["push"]], [r["coherence"] - base["coherence"]], marker="o", ms=6.5, color=fs.HIGHLIGHT, lw=0,
                   zorder=1)
    pushes = sorted({0.0} | {r["push"] for d in W.values() for r in d["rows"]})
    lab = ticks(pushes)
    a.set_ylim(0, 86); a.set_yticks([0, 25, 50, 75]); a.set_yticklabels(["0", "25", "50", "75 %"])   # headroom: key
    lo = min((r[t] - base[t]) * 100 for d in W.values() for r in d["rows"] for t in ("mmlu", "gsm8k"))
    floor = -20 * ((-lo) // 20 + 1)                                         # just below the largest drop
    b.set_ylim(floor - 3, 6); b.set_yticks([floor, floor / 2, 0]); b.set_yticklabels([f"−{-floor:g}", f"−{-floor / 2:g}", "0"])
    c.set_ylim(-4.2, 0.4); c.set_yticks([-4, -2, 0]); c.set_yticklabels(["−4", "−2", "0"])
    for ax in (b, c):
        ax.axhline(0, color=fs.RULE, lw=0.6, zorder=0)
    for ax in (a, b, c):
        ax.set_xlim(-0.05, max(pushes) * 1.04)
        ax.set_xticks(lab); ax.set_xticklabels(["0" if p == 0 else f"{p:.1f}" for p in lab])
        ax.set_xticks([p for p in pushes if p not in lab], minor=True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fs.xunit(ax, "push")
    a.set_ylabel("choices flipped"); b.set_ylabel("points vs unsteered"); c.set_ylabel("language rating vs unsteered")
    if not coh:
        fs.note(c, 0.5, 0.5, "pending")
    fs.panel(a, "A", "Choices flipped (dotted: random)")
    fs.panel(b, "B", "Capabilities")
    fs.panel(c, "C", "Coherence")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", default="preprint", choices=["full", "preprint"])
    ap.add_argument("--model", default=None, help="another model's curves (default: the figures model)")
    ap.add_argument("--out", default=str(fs.FIGURES))
    a = ap.parse_args()
    fs.save(draw(a.page, a.model), "fig_steer_width" + (f"_{a.model}" if a.model else ""), a.out)


if __name__ == "__main__":
    main()

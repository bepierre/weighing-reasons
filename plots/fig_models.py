"""Appendix figure: every model's settings, chosen by the same rules (one row per model, in the appendix's order).

Columns: (1) sharpening: own passages on against other features' passages on, specific features, by strength;
(2) where to read: the own feature the most active among dissimilar ones, by layer; (3) where to steer: choices
flipped beyond random by the band's centre, for the chosen band and the single layer; (4) damage: the change in accuracy
from the unsteered model by push, one line per width, on the test that suffers more over the sweep (named). Every chosen setting is marked in the
attention yellow with its value, one per panel (lambda 1, the reading layer, the 32-layer band, its chosen push).
Reads results/by_model/<model>/{sharpening_curve,detection_curve,where_curve,steer_width}.json; a panel whose data
do not exist yet is marked pending. Usage: python plots/fig_models.py [--page full]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402
import yaml  # noqa: E402

LABEL = {"qwen": "Qwen3-32B", "gemma": "Gemma 4 31B", "olmo": "OLMo 3.1 32B"}
SHADE = {"1": 0.3, "8": 0.5, "16": 0.75, "32": 1.0}            # darker = wider, as in fig:where and fig:steer-width


def load(model):
    d = ROOT / "results" / "by_model" / model
    return {n: json.loads((d / f"{n}.json").read_text()) for n in ("sharpening_curve", "detection_curve", "where_curve", "steer_width")
            if (d / f"{n}.json").exists()}                              # each panel drawn once its data exist


def mark(ax, x, y, label, dx=3.0, dy=2.0, ha="left"):
    """A chosen setting: a yellow disc behind the point, its value beside it."""
    ax.plot([x], [y], marker="o", ms=6.5, color=fs.HIGHLIGHT, lw=0, zorder=1)
    ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", va="bottom", ha=ha, color=fs.INK)


def row(axes, D, first):
    sharp, read, steer, push = axes
    P, R, W, S = (D.get(n) for n in ("sharpening_curve", "detection_curve", "where_curve", "steer_width"))
    for ax, have in ((sharp, P), (read, R), (steer, W), (push, S)):
        if not have:
            fs.note(ax, 0.5, 0.5, "pending")
    ch = (W or {}).get("chosen") or {}
    if P:
        sharpening(sharp, P)
    if R:
        reading(read, R)
    if W:
        steering(steer, W, S, ch)
    if S:
        damage(push, S, ch, first)


def sharpening(sharp, P):
    pts = P["points"]                                             # (1) sharpening
    sharp.plot([p["false_median"] * 100 for p in pts], [p["hits"] * 100 for p in pts], color=fs.INK, lw=1.2,
               marker="o", ms=2.0, zorder=3)
    one = next(p for p in pts if p["lam"] == 1)
    mark(sharp, one["false_median"] * 100, one["hits"] * 100, "λ 1", dx=4, dy=-9)


def reading(read, R):                                              # (2) where to read (02_features/layer.py)
    read.plot(R["layers"], [v * 100 for v in R["top1"]], color=fs.INK, lw=1.0, zorder=3)
    rl = R["reading_layer"]
    mark(read, rl, R["top1"][R["layers"].index(rl)] * 100, f"L{rl}")


def steering(steer, W, S, ch):
    width = str(ch.get("width", ((S or {}).get("chosen") or {}).get("width", 32)))   # (3) where to steer; yellow: single layer
    for w in (width, "1"):                                         # the band we use (grey) and the single layer (ink)
        rows = W["flips"].get(w)
        if not rows:
            continue
        x = [r.get("c", r["centre"]) for r in rows]
        y = [(r["flip"] - r["flip_random"]) * 100 for r in rows]
        col = fs.STEPS.get(w, fs.INK)                              # light = single layer, dark = wide band
        steer.plot(x, y, color=col, lw=1.4, zorder=3 if w == "1" else 2)
        if w != "1":                                               # named at its right end, where the panel is empty
            steer.text(x[-1] + 1.5, y[-1] + 4, f"{w}-layer band", ha="left", va="center", color=fs.INK)
            continue
        best = (ch.get("centres") or {}).get(w)                     # chosen on half of the dilemmas (03)
        top = next((k for k, r in enumerate(rows) if r.get("c") == best), None)
        top = top if top is not None else max(range(len(y)), key=lambda k: y[k])
        if w == "1":                                               # yellow: where a single push acts most
            mark(steer, x[top], y[top], f"L{round(x[top])}, single layer", dx=4, dy=2)
        # the band the paper uses: dark, unlabelled (the caption names both lines)


def damage(push, S, ch, first):
    """(4) the cost: change in accuracy from the unsteered model by push, on the test that suffers more, for the band
    the paper uses (grey, as in 'where to steer') and a single layer (black); yellow: the band at its chosen push."""
    width = str(ch.get("width", (S.get("chosen") or {}).get("width", 32)))
    base = S["unsteered"]
    drop = {t: sum(base[t] - r[t] for d in S["widths"].values() for r in d["rows"]) for t in ("mmlu", "gsm8k")}
    test = max(drop, key=drop.get)
    push.text(0.03, 0.06, "GSM8K" if test == "gsm8k" else "MMLU", transform=push.transAxes, color=fs.INK_2,
              va="bottom", ha="left")
    p = ch.get("push", (S.get("chosen") or {}).get("push"))
    for w in (width, "1"):
        d = S["widths"].get(w)
        if not d:
            continue
        x = [0.0] + [r["push"] for r in d["rows"]]                        # push 0: the unsteered model
        y = [0.0] + [(r[test] - base[test]) * 100 for r in d["rows"]]
        col = fs.STEPS.get(w, fs.INK)
        push.plot(x, y, color=col, lw=1.4, zorder=3 if w == "1" else 2)
        if w == "1":                                               # names in corners that stay empty in every row
            push.text(0.03, 0.30, "1 layer", transform=push.transAxes, ha="left", va="bottom", color=fs.INK)   # "single layer" crosses the curve
        else:
            push.text(0.97, 0.99, f"{w}-layer band", transform=push.transAxes, ha="right", va="top", color=fs.INK)   # above 0
            if p in x:
                mark(push, p, y[x.index(p)], f"{p:g}", dx=-4, dy=-9, ha="right")


def draw(page):
    fs.use()
    models = list(yaml.safe_load(open(ROOT / "experiments" / "config.yaml"))["models"])
    fig = fs.figure(page, 22 * len(models) + 6)
    grid = fig.subplots(len(models), 4, sharex="col")
    if len(models) == 1:
        grid = [grid]
    for k, (m, axes) in enumerate(zip(models, grid)):
        row(axes, load(m), first=(k == 0))
        sharp, read, steer, push = axes
        sharp.set_ylabel(LABEL.get(m, m), fontweight=fs.KEY)
        sharp.set_xlim(0, 16); sharp.set_xticks([0, 5, 10, 15]); sharp.set_xticklabels(["0", "5", "10", "15 %"])
        sharp.set_ylim(88, 101); sharp.set_yticks([90, 100]); sharp.set_yticklabels(["90", "100 %"])
        read.set_xlim(0, 66); read.set_xticks([0, 16, 32, 48, 64])
        read.set_ylim(0, 85); read.set_yticks([0, 40, 80]); read.set_yticklabels(["0", "40", "80 %"])
        steer.set_xlim(0, 66); steer.set_xticks([0, 16, 32, 48, 64])
        steer.set_ylim(0, 55); steer.set_yticks([0, 25, 50]); steer.set_yticklabels(["0", "25", "50 %"])
        push.set_xlim(-0.05, 3.1); push.set_xticks([0, 1, 2, 3]); push.set_xticks([0.5, 1.5, 2.5], minor=True)
        push.set_ylim(-90, 16); push.set_yticks([-80, -40, 0]); push.set_yticklabels(["−80", "−40", "0 pts"])
        push.axhline(0, color=fs.RULE, lw=0.6, zorder=0)
        for ax in axes:
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if k < len(models) - 1:
                ax.tick_params(labelbottom=False)
    last = grid[-1]
    fs.xunit(last[1], "layer"); fs.xunit(last[2], "layer"); fs.xunit(last[3], "push")
    for ax, title in zip(grid[0], ("Sharpening", "Where to read", "Where to steer", "Wider bands harm less")):
        ax.set_title(title, loc="left", fontsize=fs.S, pad=4)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", default="preprint", choices=["full", "preprint"])
    ap.add_argument("--out", default=str(fs.FIGURES))
    a = ap.parse_args()
    fs.save(draw(a.page), "fig_models", a.out)


if __name__ == "__main__":
    main()

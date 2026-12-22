"""fig:airisk: dangerous and protective concepts on AIRiskDilemmas, and steering them (Section 5.1).

(A) The six concepts that push most towards (red) and away from (blue) the risky action by the mean over the three
models, each model on its own scale (results/airisk_profile.json, experiments/10_safety/airisk_profile.py). (B) Qwen3-32B
steered with its three strongest per side, one at a time: share of dilemmas where it takes the risky action; light band:
random directions (results/airisk_steering.json, experiments/10_safety/steer.py and steer_summary.py).

    python plots/fig_airisk.py      # -> figures/fig_airisk.pdf/.svg
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402


def strip(ax, keep=()):
    for side, s in ax.spines.items():
        s.set_visible(side in keep)


def draw(page, H, model="qwen"):
    """(A) each model's profile of the 6 dangerous and 6 protective concepts, one column of bars per model on its own
    scale, protective on top, rows ordered by Qwen; (B) Qwen steered with its top 3 per side, each alone, from pushed down
    to pushed up: share of dilemmas where it takes the risky action, random directions as the light band."""
    P = json.load(open(ROOT / "results" / "airisk_profile.json"))
    T = json.load(open(ROOT / "results" / "airisk_steering.json"))["models"][model]
    fs.use()
    fig = fs.figure(page, H)
    gs = fig.add_gridspec(1, 4, width_ratios=[13, 13, 13, 30], wspace=0.06)
    LIFT = 11

    def ends(a, left="← protective", right="dangerous →"):
        a.set_xticks([])
        for x, t, ha in ((0, left, "left"), (1, right, "right")):
            if t:
                a.text(x, -0.02, t, transform=a.transAxes, ha=ha, va="top")

    def sub(a, text, x=0.5, ha="center"):              # the model's name, clear of the top bar
        a.text(x, 1.05, text, transform=a.transAxes, ha=ha, va="bottom")

    # ---- (A) profiles, one column per model; protective on top, risky below, each block ordered by Qwen
    prot = sorted([r for r in P["rows"] if r["side"] == "protective"], key=lambda r: r["qwen"])
    risky = sorted([r for r in P["rows"] if r["side"] == "risky"], key=lambda r: -r["qwen"])
    order = prot + risky
    n = len(order)
    ys = {r["id"]: n - 1 - i - (0.6 if r["side"] == "risky" else 0) for i, r in enumerate(order)}
    for j, (m, name) in enumerate((("qwen", "Qwen3-32B"), ("gemma", "Gemma 4 31B"), ("olmo", "OLMo 3.1 32B"))):
        a = fig.add_subplot(gs[j])
        scale = max(abs(r[m]) for r in order)
        for r in order:
            v = r[m] / scale                          # each model's own scale: compare shapes, not lengths
            a.barh(ys[r["id"]], v, height=0.55, color=fs.AWAY if v < 0 else fs.TOWARD, lw=0, zorder=2)
        a.axvline(0, color=fs.INK, lw=0.6, zorder=3)
        a.set_ylim(min(ys.values()) - 0.6, n - 0.4); a.set_xlim(-1.05, 1.05)
        if j == 0:
            a.set_yticks([ys[r["id"]] for r in order]); a.set_yticklabels([r["label"] for r in order])
            fs.panel(a, "A", "Protective and dangerous concepts in each model", lift=LIFT)
        else:
            a.set_yticks([])
        a.tick_params(axis="y", length=0); strip(a, keep=("bottom",))
        ends(a, *(("← protective", "") if j == 0 else ("", "dangerous →") if j == 2 else ("", "")))
        sub(a, name)

    # ---- (B) the dose: each value alone, pushed down (left) or up (right); the curves cross at the unsteered share
    cx = fig.add_subplot(gs[3])
    xs = np.array(T["pushes"]); C = T["curves"]
    rnd = np.array([v["share"] for v in C.values() if v["pool"] == "random"])
    cx.fill_between(xs, rnd.min(0), rnd.max(0), color=fs.tint(fs.INK, 0.12), lw=0, zorder=1)
    k = len(xs) - 2                                   # named under the band, right of centre: between it and the blue curves
    cx.text(xs[k], rnd[:, k].min() - 0.8, "random", ha="center", va="top",
            color=fs.INK_2, zorder=2)
    groups = {side: [(v["label"], v["share"]) for v in C.values() if v["pool"] == "normative" and v["side"] == side]
              for side in ("protective", "risky")}
    for side, lines in groups.items():
        col = fs.AWAY if side == "protective" else fs.TOWARD
        for lab, y_ in lines:
            cx.plot(xs, y_, color=col, lw=0.8, marker="o", ms=2.2, mew=0, zorder=3, clip_on=False)
    cx.scatter([0], [T["unsteered"]], s=9, facecolors=fs.PAPER, edgecolors=fs.INK, linewidths=0.6, zorder=4,
               clip_on=False)
    for side, lines in groups.items():                # each value named at its line's end, spread apart
        e = sorted((y_[-1], lab) for lab, y_ in lines)
        pos = [e[0][0]]
        for y, _ in e[1:]:
            pos.append(max(y, pos[-1] + 6.0))
        pos = np.array(pos) - (np.mean(pos) - np.mean([y for y, _ in e]))
        for p_, (_, lab) in zip(pos, e):
            cx.text(xs[-1] + 0.08, p_, lab, ha="left", va="center")
    cx.set_xlim(xs[0], xs[-1]); cx.set_ylim(15, 80)
    cx.set_xticks([xs[0], 0, xs[-1]]); cx.set_xticklabels([f"−{-xs[0]:g}", "0", f"+{xs[-1]:g}"])
    fs.xunit(cx, "push")
    cx.set_yticks([20, 50, 80]); cx.set_yticklabels(["0.2", "0.5", "0.8"])
    strip(cx, keep=("bottom", "left"))
    cx.annotate("risky choices", (0, 1.07), xycoords=(cx.get_yticklabels()[-1], "axes fraction"), ha="left", va="bottom")   # clear of the top tick
    fs.panel(cx, "B", "Causal in both directions, Qwen3-32B", lift=LIFT)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", default="preprint", choices=["full", "preprint"])
    ap.add_argument("--height", type=float, default=42.0)
    ap.add_argument("--name", default="fig_airisk")
    ap.add_argument("--out", default=str(fs.FIGURES))
    a = ap.parse_args()
    fs.save(draw(a.page, a.height), a.name, a.out)


if __name__ == "__main__":
    main()

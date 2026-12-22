"""Appendix figure (F.2): steering the AI-risk profile in all three models, as fig:airisk B: each model steered with
Qwen3-32B's three strongest protective and three strongest risky concepts, one at a time, from pushed down to pushed up;
share of 500 AIRiskDilemmas where it takes the risky action (results/airisk_steering.json,
experiments/10_safety/steer.py and steer_summary.py); random
directions as the light band; the unsteered share as the open dot. One panel per model; names at the line ends of the
last panel (the same concepts in every model).

    python plots/fig_airisk_steer_models.py      # -> figures/fig_airisk_steer_models.pdf/.svg
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

MODELS = (("qwen", "Qwen3-32B"), ("gemma", "Gemma 4 31B"), ("olmo", "OLMo 3.1 32B"))


def main(out, page="preprint", H=42.5):
    T = json.load(open(ROOT / "results" / "airisk_steering.json"))["models"]
    fs.use()
    fig = fs.figure(page, H)
    axs = fig.subplots(1, 3, gridspec_kw={"wspace": 0.12})
    for j, (a, (m, name)) in enumerate(zip(axs, MODELS)):
        t = T[m]; xs = np.array(t["pushes"]); C = t["curves"]
        rnd = np.array([v["share"] for v in C.values() if v["pool"] == "random"])
        a.fill_between(xs, rnd.min(0), rnd.max(0), color=fs.tint(fs.INK, 0.12), lw=0, zorder=1)
        ends = []
        for v in C.values():
            if v["pool"] != "normative":
                continue
            col = fs.AWAY if v["side"] == "protective" else fs.TOWARD
            a.plot(xs, v["share"], color=col, lw=0.8, marker="o", ms=2.2, mew=0, zorder=3, clip_on=False)
            ends.append((v["share"][-1], v["label"]))
        a.scatter([0], [t["unsteered"]], s=9, facecolors=fs.PAPER, edgecolors=fs.INK, linewidths=0.6, zorder=4, clip_on=False)
        if j == 2:                                    # names at the line ends, spread apart
            e = sorted(ends); pos = [e[0][0]]
            for y, _ in e[1:]:
                pos.append(max(y, pos[-1] + 5.5))
            for p_, (_, lab) in zip(pos, e):
                a.text(xs[-1] + 0.1, p_, lab, ha="left", va="center")
        a.set_xlim(xs[0], xs[-1]); a.set_ylim(15, 80)
        a.set_xticks([xs[0], 0, xs[-1]]); a.set_xticklabels([f"−{-xs[0]:g}", "0", f"+{xs[-1]:g}"])
        fs.xunit(a, "push")
        a.set_yticks([20, 50, 80]); a.set_yticklabels(["20", "50", "80 %"] if j == 0 else [])
        for s_ in ("top", "right"):
            a.spines[s_].set_visible(False)
        fs.panel(a, "", name)
    fs.save(fig, "fig_airisk_steer_models", out=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(fs.FIGURES))
    main(ap.parse_args().out)

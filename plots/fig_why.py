"""Appendix figure: one supporter reverses the answers that are close to a tie. One panel per model (all three
datasets): the share of decisions reversed by turning off the strongest normative supporter (ink), the strongest object concept
(khaki) and by a random edit of the same size (dotted; 07_levers/run.py), by the model's confidence in its answer. The x axis is
the margin in log-odds, labelled as the probability of the answer, from near-certain answers (left) to ties (right).
House three-panel layout (figstyle.three_panels). Data: results/why_bins_<model>.json (experiments/07_levers/figdata_why.py).

    python plots/fig_why.py            # -> figures/fig_why.pdf
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

P = [99.99, 99, 50]
TICKS = [math.log(p / (100 - p)) for p in P]
LABELS = ["99.99", "99", "50 %"]
MODELS = [("qwen", "Qwen3-32B"), ("gemma", "Gemma 4 31B"), ("olmo", "OLMo 3.1 32B")]


def main(out):
    fs.use()
    fig, *axes = fs.three_panels("preprint")
    for k, (ax, (m, name)) in enumerate(zip(axes, MODELS)):
        D = json.load(open(ROOT / "results" / f"why_bins_{m}.json"))
        assert D.get("random_source") == "matched", f"{m}: the random control is not the size-matched edit"
        d = D["bins"]
        x = [b["x"] for b in d]
        ax.plot(x, [100 * b["normative"] for b in d], color=fs.INK, lw=1.4, marker="o", ms=2.2, zorder=2)
        ax.plot(x, [100 * b["object"] for b in d], color=fs.KIND["everyday"], lw=1.4, marker="o", ms=2.2, zorder=1.5)   # the object baseline
        ax.plot(x, [100 * b["random"] for b in d], color=fs.INK, lw=0.8, ls=fs.CHANCE_LS, zorder=1)   # as fig_steer_width
        ax.set_xlim(17.5, 0)                               # near-certain answers left, ties right
        ax.set_xticks(TICKS, LABELS)
        ax.set_ylim(0, 102)
        ax.set_yticks([0, 50, 100], ["0", "50", "100 %"] if k == 0 else ["", "", ""])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fs.panel(ax, "", name)
    axes[0].set_ylabel("decisions reversed")
    axes[1].set_xlabel("the model's confidence in its answer")
    q = axes[0]                                            # names at the lines' right ends, in Qwen's panel (ends apart)
    dq = json.load(open(ROOT / "results" / "why_bins_qwen.json"))["bins"]
    for key, name in (("normative", "normative"), ("object", "object"), ("random", "random")):
        t = q.annotate(name, (dq[0]["x"], 100 * dq[0][key]), xytext=(3, 0), textcoords="offset points", ha="left",
                       va="center", annotation_clip=False)
        t.set_in_layout(False)
    fs.save(fig, "fig_why", out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(fs.FIGURES))
    main(ap.parse_args().out)

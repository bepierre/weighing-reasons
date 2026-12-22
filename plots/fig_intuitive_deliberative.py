"""Appendix figure: intuitive vs deliberative reasoning on the same dilemmas (results/intuitive_vs_deliberative.json
and _pooled.json, from experiments/08_deliberation/intuitive_vs_deliberative.py: top 3 per side of the direct answer's
pathway vs top 3 lanes per side of the reasoned runs, traced dilemmas).
(A) One panel per model: change in each family's share from the direct answer to the reasoning (points); bar = mean
    over the three datasets, dots = each dataset.
(B) Pooled over models and datasets: the concepts most over-represented in each mode (count in that mode minus the
    other), coloured by family.

    python plots/fig_intuitive_deliberative.py      # -> figures/fig_intuitive_deliberative.pdf/.svg
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

MODELS = (("qwen", "Qwen3-32B"), ("gemma", "Gemma 4 31B"), ("olmo", "OLMo 3.1 32B"))
DS = ("dailydilemmas", "airisk", "morebench")
FAMS = ["deontic", "evaluative", "aretaic", "aptic", "procedural"]
KIND = {"deontic": "deontic", "evaluative": "evaluative", "aretaic": "aretaic", "aptic": "attitudes", "procedural": "procedures"}
N = 7


def main(out):
    S = json.load(open(ROOT / "results" / "intuitive_vs_deliberative.json"))
    Pd = json.load(open(ROOT / "results" / "intuitive_vs_deliberative_pooled.json"))
    fs.use()
    fig = fs.figure("preprint", 84)
    fig.set_layout_engine("none")                     # fixed places: (A) three small panels on top, (B) full width below
    for j, (m, name) in enumerate(MODELS):
        a = fig.add_axes([0.11 + j * 0.3, 0.62, 0.24, 0.31])
        for k, f in enumerate(FAMS):
            y = len(FAMS) - 1 - k
            d = [100 * (S[f"{m}/{ds}"]["deliberative"]["families"][f] - S[f"{m}/{ds}"]["intuitive"]["families"][f]) for ds in DS]
            a.barh(y, sum(d) / 3, height=0.62, color=fs.KIND[KIND[f]], lw=0)
            a.scatter(d, [y] * 3, s=4, color=fs.INK, linewidths=0, zorder=3)
        a.axvline(0, color=fs.INK, lw=0.6)
        a.set_yticks(range(len(FAMS))); a.set_yticklabels(FAMS[::-1] if j == 0 else [])
        a.tick_params(axis="y", length=0); a.set_xlim(-16, 16); a.set_xticks([-10, 0, 10]); a.set_xticklabels(["10", "0", "10 points"])
        for s_ in ("top", "right", "left"):
            a.spines[s_].set_visible(False)
        a.text(15.5, len(FAMS) - 0.35, "deliberative →", ha="right", va="bottom", color=fs.INK_2)   # on top
        a.text(-15.5, len(FAMS) - 0.35, "← intuitive", ha="left", va="bottom", color=fs.INK_2)
        a.set_ylim(-0.6, len(FAMS) + 0.15)
        fs.panel(a, "A" if j == 0 else "", name)
    b = fig.add_axes([0.08, 0.06, 0.86, 0.38])
    rows = [(r[0], r[1], -(r[2] - r[3])) for r in Pd["intuitive"][:N]][::-1] + [(r[0], r[1], r[2] - r[3]) for r in Pd["deliberative"][:N]]
    rows = sorted(rows, key=lambda r: r[2])
    for i, (lab, f, v) in enumerate(rows):
        b.barh(i, v, height=0.62, color=fs.KIND[KIND.get(f, "evaluative")], lw=0)
        b.text(v + (3 if v > 0 else -3), i, lab, ha="left" if v > 0 else "right", va="center")
    b.axvline(0, color=fs.INK, lw=0.6)
    b.set_yticks([]); b.set_xlim(-330, 330); b.set_xticks([-150, 0, 150]); b.set_xticklabels(["150", "0", "150"])
    b.set_ylim(-0.8, len(rows) + 0.9)
    for s_ in ("top", "right", "left"):
        b.spines[s_].set_visible(False)
    b.text(320, len(rows) + 0.4, "more in deliberative reasoning →", ha="right", va="center", color=fs.INK_2)
    b.text(-320, len(rows) + 0.4, "← more in intuitive reasoning", ha="left", va="center", color=fs.INK_2)
    fs.panel(b, "B", "Concepts typical of intuitive and of deliberative reasoning")
    fs.save(fig, "fig_intuitive_deliberative", out=out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(fs.FIGURES))
    main(ap.parse_args().out)

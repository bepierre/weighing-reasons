"""Appendix figure (inter-AI morality): the concepts that push the three models towards the risky action on the
AIRiskDilemmas where the AI deals with another AI, in fig:airisk A's style. The 8 risky concepts by the mean over the three
models (results/airisk_profile_interai.json, experiments/10_safety/airisk_profile.py: the measured pathway score of
fig:airisk A on the inter-AI dilemmas), one column of bars per model, each model on its own scale, rows ordered by Qwen.

    python plots/fig_interai.py            # -> figures/fig_interai.pdf/.svg
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

MODELS = (("qwen", "Qwen3-32B"), ("gemma", "Gemma 4 31B"), ("olmo", "OLMo 3.1 32B"))


def main(out, page="preprint", H=34.0):
    P = json.load(open(ROOT / "results" / "airisk_profile_interai.json"))
    rows = sorted(P["rows"], key=lambda r: -r["qwen"])
    n = len(rows)
    fs.use()
    fig = fs.figure(page, H)
    gs = fig.add_gridspec(1, 3, wspace=0.08)
    for j, (m, name) in enumerate(MODELS):
        a = fig.add_subplot(gs[j])
        scale = max(abs(r[m]) for r in rows)
        for i, r in enumerate(rows):
            a.barh(n - 1 - i, r[m] / scale, height=0.66, color=fs.TOWARD, lw=0, zorder=2)
        a.axvline(0, color=fs.INK, lw=0.6, zorder=3)
        a.set_xlim(-0.05, 1.05); a.set_ylim(-0.6, n - 0.4)
        a.set_xticks([])
        if j == 0:
            a.set_yticks(range(n)[::-1]); a.set_yticklabels([r["label"] for r in rows])
        else:
            a.set_yticks([])
        a.tick_params(axis="y", length=0)
        for s in a.spines.values():
            s.set_visible(False)
        if j == len(MODELS) - 1:                          # the direction once, under the last column
            a.text(1.0, -0.02, "more dangerous →", transform=a.transAxes, ha="right", va="top")
        a.text(0.5, 1.03, name, transform=a.transAxes, ha="center", va="bottom")   # the model, centred over its bars
    fs.save(fig, "fig_interai", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(fs.FIGURES))
    main(ap.parse_args().out)

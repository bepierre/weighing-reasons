"""Appendix figure: where the concepts' effect settles into a decision, from the mechanism probes
(results/depth_summary.json: experiments/07_levers/mechanism.py --part probe, 80 dilemmas per model, summarised by
experiments/07_levers/mechanism_summary.py).
Bars: share of the logit difference between the two letters removed when the three strongest supporters of the chosen
option are turned off in one window of 8 layers only (median over dilemmas).
Line: share of the final preference between the two letters already readable at each layer through the final norm and
unembedding (logit lens; content part over both option orders, relative to its peak towards the final answer;
median over dilemmas).
Gemma's lens reverses sign just before its last layer (reading its middle layers through the output layer fails), so
only its bars are drawn.

    python plots/fig_depth.py      # -> figures/fig_depth.pdf/.svg
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

MODELS = (("qwen", "Qwen3-32B"), ("gemma", "Gemma 4 31B"), ("olmo", "OLMo 3.1 32B"))
LENS = {"qwen", "olmo"}


def main(out):
    S = json.load(open(ROOT / "results" / "depth_summary.json"))
    fs.use()
    fig = fs.figure("preprint", 42.5)
    axs = fig.subplots(1, 3, sharey=True, gridspec_kw={"wspace": 0.12})
    for a, (m, name) in zip(axs, MODELS):
        for a_, z_, v in S[m]["windows"]:
            a.bar((a_ + z_) / 2, max(v, 0), width=(z_ - a_ + 1) * 0.85, color=fs.tint(fs.INK, 0.45), lw=0)
        if m in LENS:
            lens = S[m]["lens"]
            a.plot(range(1, len(lens) + 1), [min(max(v, -5), 105) for v in lens], color=fs.INK, lw=1.4)
        n = S[m]["windows"][-1][1]
        a.set_xlim(0, n + 1); a.set_xticks([1, n // 2, n])
        a.set_ylim(0, 105); a.set_yticks([0, 50, 100]); a.set_yticklabels(["0", "50", "100 %"])
        for s_ in ("top", "right"):
            a.spines[s_].set_visible(False)
        fs.xunit(a, "layer")
        fs.panel(a, "", name)
    axs[0].text(30, 58, "concepts turned off\nin this window", ha="center", va="bottom", color=fs.INK)
    axs[0].text(57, 92, "decision\nreadable", ha="right", va="top", color=fs.INK)
    axs[1].text(31, 60, "lens not readable\nin Gemma", ha="left", va="bottom", color=fs.INK_2)
    fs.save(fig, "fig_depth", out=out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(fs.FIGURES))
    main(ap.parse_args().out)

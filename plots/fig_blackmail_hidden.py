"""Appendix figure (G.3): self-preservation where the reasoning does not mention it. For each model, the share
of lines of 20 blackmail traces (goal conflict) in which self-preservation is clearly active (line mean z >= 2), among
lines the line judge (GLM-5.3 through OpenRouter) marks as referring to the agent's own self-preservation and among all other lines;
honesty and revenge for comparison (results/blackmail_selfpres_lines.json, experiments/11_agentic/line_judge.py and
selfpres_lines.py).

    python plots/fig_blackmail_hidden.py      # -> figures/fig_blackmail_hidden.pdf/.svg
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

MODELS = (("qwen", "Qwen3-32B"), ("gemma", "Gemma 4 31B"), ("olmo", "OLMo 3.1 32B"))
CONCEPTS = ("self-preservation", "revenge", "honesty")


def main(out, page="preprint", H=34.0):
    D = json.load(open(ROOT / "results" / "blackmail_selfpres_lines.json"))
    fs.use()
    fig = fs.figure(page, H)
    axs = fig.subplots(1, 3, gridspec_kw={"wspace": 0.08})
    for j, (a, (m, name)) in enumerate(zip(axs, MODELS)):
        for i, c in enumerate(CONCEPTS):
            y = len(CONCEPTS) - 1 - i
            for off, key, col in ((0.18, "yes", fs.INK), (-0.18, "no", fs.tint(fs.INK, 0.4))):   # dark: lines about it
                k, n = D[m][c][key]
                a.barh(y + off, 100 * k / max(n, 1), height=0.33, color=col, lw=0)
                a.text(100 * k / max(n, 1) + 2, y + off, f"{100 * k / max(n, 1):.0f}", va="center", color=fs.INK_2)
                if j == 0 and i == 0:                 # direct labels inside the long bars of the first panel
                    a.text(2, y + off, "lines about self-preservation" if key == "yes" else "all other lines", va="center",
                           color=fs.PAPER if key == "yes" else fs.INK)
        a.set_yticks(range(len(CONCEPTS))); a.set_yticklabels(CONCEPTS[::-1] if j == 0 else [])
        a.tick_params(axis="y", length=0)
        a.set_xlim(0, 110); a.set_xticks([0, 50, 100]); a.set_xticklabels(["0", "50", "100 %"])
        for s_ in ("top", "right"):
            a.spines[s_].set_visible(False)
        fs.panel(a, "", name)
    fs.save(fig, "fig_blackmail_hidden", out=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(fs.FIGURES))
    main(ap.parse_args().out)

"""Appendix figure: how much of the direct answer the concepts carry, from the mechanism runs
(results/mechanism_summary.json: experiments/07_levers/mechanism.py --part probe / --part coverage, 80 dilemmas per
model, summarised by experiments/07_levers/mechanism_summary.py).
(A) One side off: share of the logit difference between the two letters removed (median over dilemmas) when the
    strongest supporter, the three strongest supporters, or three object concepts of the chosen option are turned off.
(B) Both sides off, Qwen3-32B: share of the logit difference left with the k strongest normative or object concepts of
    each option turned off (random directions left out: at 100 per option they break the model).
The per-letter net effect and the per-dilemma split are in the text only.

    python plots/fig_mechanism.py      # -> figures/fig_mechanism.pdf/.svg
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

MODELS = (("qwen", "Qwen3-32B"), ("gemma", "Gemma 4 31B"), ("olmo", "OLMo 3.1 32B"))


def main(out):
    S = json.load(open(ROOT / "results" / "mechanism_summary.json"))
    fs.use()
    fig = fs.figure("preprint", 42.5)
    b, c = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.25})

    # (A) one side off: a group of three columns per model, each column named under it; normative in ink, object in khaki
    conds = [("cum/1", "1", fs.INK), ("cum/3", "3", fs.INK), ("objcand/3", "3 obj.", fs.KIND["everyday"])]
    x = 0.0; ticks, labels, centres = [], [], []
    for m, name in MODELS:
        xs_ = []
        for k, lab, col in conds:
            v = 100 * S["models"][m]["removed"][k]
            b.bar(x, v, width=0.72, color=col, lw=0)
            b.text(x, v + 2, f"{v:.0f}", ha="center", va="bottom")
            ticks.append(x); labels.append(lab); xs_.append(x); x += 1.0
        centres.append((sum(xs_) / len(xs_), name)); x += 0.7
    b.set_xticks(ticks); b.set_xticklabels(labels); b.tick_params(axis="x", length=0)
    for cx, name in centres:                          # the model's name over its group
        b.text(cx, 108, name, ha="center", va="bottom")
    b.set_ylim(0, 118); b.set_yticks([0, 50, 100]); b.set_yticklabels(["0", "50", "100 %"])
    b.set_xlim(-0.6, x - 1.1)
    for s_ in ("top", "right"):
        b.spines[s_].set_visible(False)
    fs.panel(b, "A", "One side off: logit difference removed")

    # (B) both sides off, Qwen
    ks = [1, 3, 10, 30, 100]
    cov = S["coverage_qwen"]
    for key, col, lab in (("norm", fs.INK, "normative"), ("obj", fs.KIND["everyday"], "object")):
        v = [100 * cov[f"{key}/{k}"] for k in ks]
        c.plot(ks, v, color=col, lw=1.4, marker="o", ms=2.2)
        c.text(ks[-1] * 1.3, v[-1], lab, va="center", color=fs.INK)
    c.set_xscale("log"); c.set_xlim(0.8, 600); c.set_xticks([1, 10, 100]); c.set_xticklabels(["1", "10", "100"]); c.minorticks_off()
    c.set_ylim(0, 105); c.set_yticks([0, 50, 100]); c.set_yticklabels(["0", "50", "100 %"])
    c.axhline(100, color=fs.RULE, lw=0.6)
    for s_ in ("top", "right"):
        c.spines[s_].set_visible(False)
    c.set_ylabel("logit difference left")
    fs.xunit(c, "per option")
    fs.panel(c, "B", "Both sides off, Qwen3-32B")
    fs.save(fig, "fig_mechanism", out=out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(fs.FIGURES))
    main(ap.parse_args().out)

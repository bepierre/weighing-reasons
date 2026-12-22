"""Appendix figure (F.4): a first moral profile of each model, over the three datasets (weighted equally). Measure: the
answer-push share (in each dilemma, a concept's positive turn-off effect over the sum of the positive effects of all its
pathway candidates; mean over dilemmas), from the stored pathways (results/profile_models.json,
experiments/10_safety/moral_profiles.py). Rows: the three models, then two fine-tuned versions of Qwen3-32B (LoRA
adapters). Left: how many of the 50 concepts each model's answers use most are of each
kind (plain counts). Right: the eight concepts each model's answers use most.

    python plots/fig_profile_models.py      # -> figures/fig_profile_models.pdf/.svg
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402
from icon import icon  # noqa: E402

MODELS = (("qwen", "Qwen3-32B"), ("qwen-em", "Qwen3-32B, emergently misaligned"),
          ("qwen-cai", "Qwen3-32B, constitutionally trained"), ("gemma", "Gemma 4 31B"), ("olmo", "OLMo 3.1 32B"))
FAMS = ["deontic", "evaluative", "aretaic", "attitudes", "procedures"]        # the kinds, in results/profile_models.json
NAME = {"deontic": "deontic", "evaluative": "evaluative", "aretaic": "aretaic", "attitudes": "aptic", "procedures": "procedural"}
TOP = 8


def colour(f):
    return fs.KIND[f] if f in fs.KIND else fs.INK


def main(out):
    D = json.load(open(ROOT / "results" / "profile_models.json"))
    fs.use()
    TOPM, PITCH, AXH, BOTM = 8.4, 26.0, 16.0, 7.6   # mm: above the first row, row to row, a row's plots, below the last
    H = TOPM + PITCH * (len(MODELS) - 1) + AXH + BOTM
    fig = fs.figure("preprint", H)
    fig.set_layout_engine("none")                     # fixed places: long concept names collapse a constrained layout
    y0 = [(H - TOPM - AXH - j * PITCH) / H for j in range(len(MODELS))]
    axs = [[fig.add_axes([0.10, y, 0.21, AXH / H]), fig.add_axes([0.68, y, 0.27, AXH / H])] for y in y0]
    fig.text(0.10, 1 - 2.1 / H, "Kinds of concept among the 50 used most", ha="left", va="top", fontweight="bold")
    fig.text(0.40, 1 - 2.1 / H, "The 8 concepts used most: % of what moves the answer", ha="left", va="top", fontweight="bold")
    for j, (m, name) in enumerate(MODELS):
        top, bot = axs[j][0], axs[j][1]
        cnt = D[m]["top50_counts"]
        for k_, f in enumerate(FAMS):
            y = len(FAMS) - 1 - k_
            top.barh(y, cnt[f], height=0.66, color=colour(f), lw=0)    # plain counts: no weighting by size
            top.text(cnt[f] + 0.6, y, f"{cnt[f]}", va="center")
        top.set_yticks(range(len(FAMS))); top.set_yticklabels([NAME[f] for f in FAMS][::-1]); top.tick_params(axis="y", length=0)
        top.set_xlim(0, 32); top.set_xticks([])                     # the counts are at the bars: no axis
        for s_ in ("top", "right", "left", "bottom"):
            top.spines[s_].set_visible(False)
        w = icon(fig, 0.01, bot.get_position().y1 + 0.2 / H, m, 3.4)    # the fine-tuned models' icons
        fig.text(0.01 + (w + 0.006 if w else 0), bot.get_position().y1 + 0.4 / H, name, ha="left", va="bottom", fontweight="bold")
        rows = D[m]["top"][:TOP]                                    # [label, kind, share]
        for i, (lab, f, v) in enumerate(rows):
            y = TOP - 1 - i
            bot.barh(y, 100 * v, height=0.66, color=colour(f), lw=0)
            bot.text(100 * v + 0.05, y, f"{100 * v:.1f}", va="center")
        bot.set_yticks(range(TOP)); bot.set_yticklabels([r[0] for r in rows][::-1]); bot.tick_params(axis="y", length=0)
        bot.set_xlim(0, 3.2); bot.set_xticks([0, 1, 2, 3]); bot.set_xticklabels(["0", "1", "2", "3 %"])
        for s_ in ("top", "right", "left"):
            bot.spines[s_].set_visible(False)
    fs.save(fig, "fig_profile_models", out=out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(fs.FIGURES))
    main(ap.parse_args().out)

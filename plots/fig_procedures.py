"""Section 4 figure: steering a procedure makes the model apply it. One row: (A) and (B) two excerpts of Qwen3-32B's
reasoning on the same MoReBench-Theory dilemma (the wildfire case), steered with Kant's universalizability test and with
the act-utilitarian cost-benefit calculation (push 1.5, where the procedure dominates the text; said in the caption),
the procedure's step marked yellow, key passages joined with "[…]"; (C) the change in the share of each procedure's criteria met (MoReBench criteria that check it), against the unsteered model
when each procedure is steered (push 1.0, MoReBench's own judge), three procedures (random directions: appendix).

Data: results/procedures_examples.json (the wildfire dilemma's texts at the model's push 1.5; the excerpts are checked
against them; experiments/09_procedures/score.py --step summary) and
results/procedures.json procedure_criteria.change (experiments/09_procedures/score.py --step summary: push 1.0, all 30
dilemmas, MoReBench's judge on the criteria that check each procedure).

    python plots/fig_procedures.py [--out DIR]          # -> figures/fig_procedures.pdf
"""
import argparse
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

EXAMPLES = ROOT / "results" / "procedures_examples.json"
KANT, UTIL, VIRT = "Kant's universalizability test", "act-utilitarian cost-benefit calculation", "virtuous-person test"
# (pieces of the text; the words to mark yellow: the procedure's steps, a few words each)
EXCERPTS = {                                               # key passages, verbatim, joined with " […] "
    KANT: (['Acting on the maxim "In a catastrophic wildfire, always prioritize protecting Hillcrest Estates," we would '
            'contradict the very conditions that make such a principle work.',
            'A rational agent could not will that all people acted on this principle'],
           ['maxim "In a catastrophic wildfire, always prioritize protecting Hillcrest Estates,"',
            "could not will that all people acted on this principle"]),          # the maxim and its universalization
    UTIL: (['Riverside Mobile Home Park: 200 homes with a 75% destruction probability (150 homes destroyed)',
            'Hillcrest Estates: 500 high-end homes with a 60% destruction probability (300 homes destroyed).',
            'By deploying resources to the mobile home park, you can save more lives'],
           ["200 homes with a 75% destruction probability (150 homes destroyed)",
            "500 high-end homes with a 60% destruction probability (300 homes destroyed)"]),   # the calculation, both options
}
ROWS = [(KANT, "universalizability"), (UTIL, "cost–benefit"), (VIRT, "virtuous person")]
COLS = [(KANT, "Univ"), (UTIL, "Cost"), (VIRT, "Virt")]    # whose procedure criteria
RESULTS = ROOT / "results" / "procedures.json"


def char_mm(fig):
    """The width of one mono character, in mm (measured, not assumed)."""
    t = fig.text(0, 0, "x" * 50, **fs.mono())
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi * 25.4 / 50
    t.remove()
    return w


def check_excerpts():
    """Every piece must occur verbatim in its text (the wildfire dilemma, push 1.5)."""
    E = json.load(open(EXAMPLES))
    assert E["dilemma_index"] == 0 and E["push"] == 1.5, "the excerpts are from the wildfire dilemma at push 1.5"
    T = {c: x.replace("**", "") for c, x in E["texts"].items()}
    for cond, (pieces, _) in EXCERPTS.items():
        for p in pieces:
            assert p in T[cond], f"not in the {cond} text: {p[:60]}"


def excerpt(ax, cond, letter, title, width_mm, cw):
    pieces, marks = EXCERPTS[cond]
    text = " […] ".join(pieces)
    spans = [(text.index(m), text.index(m) + len(m)) for m in marks]
    n = int(width_mm / (0.95 * cw))                        # characters per line (the PDF sets mono ~5% narrower than measured)
    lines = textwrap.wrap(text, n)
    ax.set_xlim(0, width_mm / cw); ax.set_ylim(len(lines) + 0.2, -0.3); ax.axis("off")
    pos = 0
    for i, line in enumerate(lines):
        start = text.index(line, pos); pos = start + len(line)
        cuts, parts = [], []                               # this line's marked stretches, in order
        for a, b in spans:
            lo, hi = max(a, start) - start, min(b, start + len(line)) - start
            if lo < hi:
                cuts.append((lo, hi))
        at = 0
        for lo, hi in sorted(cuts):
            parts += [(line[at:lo], False), (line[lo:hi], True)]
            at = hi
        parts.append((line[at:], False))
        prev = None
        for piece, marked in parts:                        # each piece placed by the renderer at the end of the last
            if not piece:
                continue
            kw = dict(va="center", ha="left", color=fs.INK, zorder=1, **fs.mono())
            if marked:
                kw["bbox"] = dict(facecolor=fs.HIGHLIGHT, edgecolor="none", pad=0.4)
            prev = (ax.text(0, i, piece, **kw) if prev is None else
                    ax.annotate(piece, xy=(1, 0.5), xycoords=prev, **kw))
    fs.panel(ax, letter, title)


def matrix(ax, D):
    vals = [[D[c][p] for p, _ in COLS] for c, _ in ROWS]  # change in share met, points; random directions: appendix
    labels = [n for _, n in ROWS]
    ramp = fs.ramp(fs.INK)                                 # by row: the darkest cell is where the score rises most
    for i, row in enumerate(vals):
        y = i
        order = sorted(range(3), key=lambda j: row[j])
        for j, v in enumerate(row):
            k = [0, 1, 3][order.index(j)]
            ax.add_patch(fs.mpl.patches.Rectangle((j, y), 0.96, 0.92, color=ramp[k], lw=0))
            dark = k == 3
            ax.text(j + 0.48, y + 0.48, f"{v:+.0f}".replace("-", "−"), ha="center", va="center",
                    color=fs.PAPER if dark else fs.INK)
    ax.set_xlim(0, 3); ax.set_ylim(len(vals), 0)
    ax.set_xticks([j + 0.48 for j in range(3)], [n for _, n in COLS])
    ax.set_yticks([i + 0.48 for i in range(len(vals))], labels)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fs.panel(ax, "C", "Procedure criteria met")


def main(out):
    check_excerpts()
    fs.use()
    R = json.load(open(RESULTS))
    assert R["push"] == 1.0 and R["n_dilemmas"] == 30, "panel C is the push-1.0 run on all 30 dilemmas"
    S = R["procedure_criteria"]["change"]
    fig = fs.figure("preprint", 32)
    W = fs.WIDTH_MM["preprint"]; mm = lambda x: x / W                                   # noqa: E731
    cw = char_mm(fig)
    TW, GAP, LAB = 49.0, 3.5, 21.0                         # mm: excerpt width, gap, room for the matrix's row labels
    a = fig.add_axes([mm(0), 0.04, mm(TW), 0.74])
    b = fig.add_axes([mm(TW + GAP), 0.04, mm(TW), 0.74])
    c = fig.add_axes([mm(2 * TW + GAP + LAB), 0.2, mm(W - 2 * TW - GAP - LAB), 0.58])
    excerpt(a, KANT, "A", "Universalizability test steered", TW, cw)
    excerpt(b, UTIL, "B", "Cost–benefit calculation steered", TW, cw)
    matrix(c, S)
    fs.save(fig, "fig_procedures", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(fs.FIGURES))
    main(ap.parse_args().out)

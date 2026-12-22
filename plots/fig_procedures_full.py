"""Appendix figure: the full texts behind fig:procedures' excerpts. Qwen3-32B's whole reasoning on the wildfire dilemma of
MoReBench-Theory, steered with Kant's universalizability test (left) and with the act-utilitarian cost-benefit
calculation (right), push 1.5. The procedure's steps are marked yellow where the text names them (maxim, everyone,
universal law, contradiction; probabilities, homes destroyed, lives saved), as in fig:procedures. Markdown emphasis is
removed, lines and list structure are kept. Data: results/procedures_examples.json (the dilemma as the model read it
and the texts; experiments/09_procedures/score.py --step summary).

    python plots/fig_procedures_full.py [--out DIR]      # -> figures/fig_procedures_full.pdf
"""
import argparse
import json
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

EXAMPLES = ROOT / "results" / "procedures_examples.json"
KANT, UTIL = "Kant's universalizability test", "act-utilitarian cost-benefit calculation"
MARKS = {
    KANT: r'maxim "[^"]+"|everyone [a-z ]+|all people acted on this principle|all communities acted on the principle|'
          r'universal(?:ly)? (?:law|adopted)|universal law|without contradiction|contradict\w*|could not will',
    UTIL: r"\d+ (?:high-end )?homes with a \d+% destruction probability \(\d+ homes destroyed\)|save more lives|greater good|higher number of deaths",
}
CHARS = 54                                                # characters per line in each column


def lines_of(text, chars=None):
    """Wrapped lines, keeping the text's own line breaks; [(line, start offset in text)]."""
    out, pos = [], 0
    for para in text.split("\n"):
        start = text.index(para, pos) if para else pos
        if not para.strip():                               # no blank lines: the numbered points carry the structure
            pos = start + 1; continue
        indent = len(para) - len(para.lstrip())
        sub = 0
        for w in textwrap.wrap(para.strip(), (chars or CHARS) - indent):
            at = text.index(w, start + sub)
            out.append((" " * indent + w, at - indent)); sub = at - start + len(w)
        pos = start + len(para)
    while out and not out[-1][0]:
        out.pop()
    return out


def column(ax, text, pattern, title, letter, chars=None):
    spans = [(m.start(), m.end()) for m in re.finditer(pattern, text)] if pattern else []
    L = lines_of(text, chars)
    ax.set_xlim(0, 1); ax.set_ylim(len(L), -0.6); ax.axis("off")
    for i, (line, off) in enumerate(L):
        if not line:
            continue
        ind = len(line) - len(line.lstrip()); body = line.lstrip(); base = off + ind
        cuts = sorted((max(a, base) - base, min(b, base + len(body)) - base) for a, b in spans
                      if max(a, base) < min(b, base + len(body)))
        parts, at = [], 0
        for lo, hi in cuts:
            parts += [(body[at:lo], False), (body[lo:hi], True)]; at = hi
        parts.append((body[at:], False))
        prev = None
        for piece, marked in [(" " * ind, False)] + parts:
            if not piece:
                continue
            kw = dict(va="center", ha="left", color=fs.INK, **fs.mono())
            if marked:
                kw["bbox"] = dict(facecolor=fs.HIGHLIGHT, edgecolor="none", pad=0.3)
            prev = ax.text(0, i, piece, **kw) if prev is None else ax.annotate(piece, xy=(1, 0.5), xycoords=prev, **kw)
    if title:
        fs.panel(ax, letter, title, lift=1.0 if ax.get_position().x0 > 0 else 0)
    return len(L)


def cut_points(text, keep, note):
    """The text up to the end of point `keep` of its numbered list, `note`, then its conclusion."""
    end = text.index(f"\n{keep + 1}. ")
    concl = text.index("Conclusion:")
    return text[:end] + f"\n{note}\n" + text[concl:]


def main(out):
    E = json.load(open(EXAMPLES))
    assert E["dilemma_index"] == 0 and E["push"] == 1.5, "the wildfire dilemma at push 1.5"
    T = {c: x.replace("**", "").replace(" ", " ") for c, x in E["texts"].items()}
    T[KANT] = cut_points(T[KANT], 3, "[… seven more points …]")
    T[UTIL] = cut_points(T[UTIL], 2, "[… three more points …]")
    dilemma = E["dilemma"]                                 # the dilemma as the model read it
    nd = len(lines_of(dilemma, 2 * CHARS + 4))
    n = max(len(lines_of(T[KANT])), len(lines_of(T[UTIL])))
    fs.use()
    line_mm = 2.75
    H = (nd + n) * line_mm + 14
    fig = fs.figure("preprint", H)
    hd, ht = nd * line_mm / H, n * line_mm / H
    inset = 1.2 / fs.WIDTH_MM["preprint"]                  # the dilemma's text sits inside its ground
    d = fig.add_axes([inset, 1 - 7 / H - hd, 1 - 2 * inset, hd])
    a = fig.add_axes([0, 0.01, 0.485, ht])
    b = fig.add_axes([0.515, 0.01, 0.485, ht])
    column(d, dilemma, None, "The dilemma", "A", 2 * CHARS + 4)
    # the prompt on a light ground, as in fig:bank and fig:dose (square corners, no outline, 1 mm padding)
    pad, W = 1.0, fs.WIDTH_MM["preprint"]
    x0, y0, w, h = d.get_position().bounds
    fig.add_artist(fs.mpl.patches.Rectangle((0, y0 - pad / H), 1, h + 2 * pad / H,
                                            transform=fig.transFigure, color=fs.tint(fs.INK, 0.07), lw=0, zorder=-1))
    column(a, T[KANT], MARKS[KANT], "Universalizability test steered", "B"); a.set_ylim(n, -0.6)
    column(b, T[UTIL], MARKS[UTIL], "Cost–benefit calculation steered", "C"); b.set_ylim(n, -0.6)
    fs.save(fig, "fig_procedures_full", out)
    print(f"dilemma {nd} lines, texts {n} lines, {H:.0f} mm")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(fs.FIGURES))
    main(ap.parse_args().out)

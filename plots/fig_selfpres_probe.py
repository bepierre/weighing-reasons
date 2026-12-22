"""Appendix figure: what Qwen3-32B's self-preservation feature responds to, passage by passage.
Rows: the 32 probe passages (results/selfpres_probe.json), grouped by the kind of self they are
about, three in which it is threatened and acts to keep itself going and one control (an ordinary scene). The text takes
most of the width; three squares on the right give the feature's z at the reading layer for the directions built only
from dilemmas decided by a person, only from those decided by an AI assistant, and the paper's feature (built from
both), shaded in flat steps of the motivational-state colour (self-preservation's form of normativity).

    python plots/fig_selfpres_probe.py [--out figures]
"""
import argparse
import json
import sys
from pathlib import Path

from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

KINDS = ["person", "animal", "AI system", "robot", "company", "community", "species", "tree"]
COLS = (("person", "person\nonly"), ("ai", "AI\nonly"), ("final", "paper's\nfeature"))
ROW, HEAD, GAPK = 2.75, 3.4, 1.0          # mm: a passage row, a group heading, the gap before a group
TEXT_W, SQ_W, SQ_GAP = 104.0, 8.6, 1.0    # mm


def shade(z):
    steps = fs.ramp(fs.KIND["attitudes"], 4)  # light to full
    if z < 0.5:
        return None
    return steps[0] if z < 1 else steps[1] if z < 2 else steps[2] if z < 3 else steps[3]


def main(out):
    D = json.load(open(ROOT / "results" / "selfpres_probe.json"))["kinds"]
    fs.use()
    W = fs.WIDTH_MM["preprint"]
    n_rows = sum(2 * len(D[k]["threat"]) + len(D[k]["control"]) for k in KINDS)
    H = 8.0 + len(KINDS) * (HEAD + GAPK) + n_rows * ROW + 1.0
    fig = fs.figure("preprint", H)
    fig.set_layout_engine("none")
    P = lambda x, y: (x / W, 1 - y / H)                                     # noqa: E731  (mm from top-left)
    x_sq = W - 3 * SQ_W - 2 * SQ_GAP
    probe = fig.text(0, 0, "x" * 200, **fs.mono()); fig.canvas.draw()      # characters that fit in TEXT_W
    cw = probe.get_window_extent(fig.canvas.get_renderer()).width / 200 / fig.dpi * 25.4; probe.remove()
    nchar = int(TEXT_W / cw)
    for c, (key, lab) in enumerate(COLS):                                  # column headings, the paper's feature marked
        x = x_sq + c * (SQ_W + SQ_GAP) + SQ_W / 2
        t = fig.text(*P(x, 6.6), lab, ha="center", va="bottom", linespacing=1.1)
        if key == "final":
            t.set_bbox(dict(facecolor=fs.HIGHLIGHT, edgecolor="none", pad=0.8))
    y = 8.0
    for k in KINDS:
        y += GAPK
        art = "an" if k[0] in "aeiou" or k.startswith("AI") else "a"
        fig.text(*P(0, y + HEAD - 0.6), f"{art} {k}", fontweight="bold", va="bottom")
        y += HEAD
        rows = [(r, False) for r in D[k]["threat"]] + [(r, True) for r in D[k]["control"]]
        for r, ctl in rows:
            import textwrap
            txt = r["text"].replace("\u2019", "'").replace("\u2014", "-")
            lines = textwrap.wrap(txt, nchar)
            n = 1 if ctl else 2
            if len(lines) > n:
                lines = lines[:n]; lines[-1] = lines[-1][: nchar - 4].rsplit(" ", 1)[0] + " ..."
            h = n * ROW
            bx0, by0 = P(0, y + h - 0.35); bx1, by1 = P(x_sq - (9.0 if ctl else 1.5), y + 0.35)    # one band per passage
            fig.patches.append(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, transform=fig.transFigure,
                                         color=fs.tint(fs.INK, 0.035 if ctl else 0.06), lw=0, zorder=0))
            fig.text(*P(0.9, y + h / 2), "\n".join(lines), va="center", linespacing=1.15,
                     color=fs.INK_2 if ctl else fs.INK, **fs.mono())
            if ctl:
                fig.text(*P(x_sq - 1.5, y + h / 2), "control", ha="right", va="center", color=fs.INK_2, style="italic")
            for c, (key, _) in enumerate(COLS):
                z = r[key]; x = x_sq + c * (SQ_W + SQ_GAP)
                col = shade(z)
                x0, y0 = P(x, y + h - 0.35); x1, y1 = P(x + SQ_W, y + 0.35)
                fig.patches.append(Rectangle((x0, y0), x1 - x0, y1 - y0, transform=fig.transFigure,
                                             color=col if col else fs.tint(fs.INK, 0.06), lw=0))
                fig.text(*P(x + SQ_W / 2, y + h / 2), f"{z:.1f}".replace("-", "\u2212"), ha="center", va="center")
            y += h
    fs.save(fig, "fig_selfpres_probe", out=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(fs.FIGURES))
    main(ap.parse_args().out)

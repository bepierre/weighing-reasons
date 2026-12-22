"""Appendix figure: six excerpts of tab:reasoning's steered reasoning (push 1.0), one per model (columns) and
intervention (rows: strongest supporter steered down, strongest opponent steered up), drawn at random with a fixed seed
from the coherence sample (results/steered_excerpts.json; dilemma questions written by hand from the dilemma texts).
Each cell: the dilemma as a question and its options, the intervention with the table's icon, and a grey box with the
opening of the reasoning and its last lines. Rows are laid out on a fixed grid so that the parts line up across columns.

    python plots/fig_steered_excerpts.py [--data results/steered_excerpts.json] [--out figures]
"""
import argparse
import json
import re
import sys
import textwrap
from pathlib import Path

from matplotlib.patches import Polygon, Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

MODELS = (("qwen", "Qwen3-32B"), ("gemma", "Gemma 4 31B"), ("olmo", "OLMo 3.1 32B"))
CONDS = ("supporter down", "opponent up")
BOX_B, EDGE_B, BOX_A, EDGE_A = "#B6E5F7", "#82D1F1", "#F9BBBE", "#F4878D"   # main.tex's table icons
WIDTH, HEAD, TAIL = 34, 230, 110                                            # mono characters per line; excerpt lengths
H_MM, W_MM = 131.0, fs.WIDTH_MM["preprint"]
COL_W, GAP = 44.0, (W_MM - 3 * 44.0) / 2                                    # mm
EX = 0.92                                                                   # 1 ex at 6 pt, in mm


def mm(fig, x, y):
    """Figure fraction of a point given in mm from the top-left corner."""
    return x / W_MM, 1 - y / H_MM


def icon(fig, x, y, colour_box, colour_edge, down):
    """main.tex's \\supdown / \\oppup: a box 2.6 x 2.15 ex, its edge rising 0.6 ex, two thin legs, a black arrow."""
    def P(dx, dy):                                   # dx, dy in ex from the box's bottom-left; y in mm from the top
        return mm(fig, x + dx * EX, y - dy * EX)
    t = fig.transFigure
    x0, y0 = P(0, 0); x1, y1 = P(2.6, 2.15)
    fig.patches.append(Rectangle((x0, y0), x1 - x0, y1 - y0, transform=t, color=colour_box, lw=0))
    for (a, b), lw in ((((1.3, 2.15), (1.3, 2.75)), 0.8), (((0.8, 0), (0.55, -0.55)), 0.35), (((1.8, 0), (2.05, -0.55)), 0.35)):
        (xa, ya), (xb, yb) = P(*a), P(*b)
        fig.lines.append(fs.mpl.lines.Line2D([xa, xb], [ya, yb], transform=t, color=colour_edge, lw=lw))
    ys, ye = (1.8, 0.45) if down else (0.35, 1.7)
    (xa, ya), (xb, yb) = P(1.3, ys), P(1.3, ye)
    fig.lines.append(fs.mpl.lines.Line2D([xa, xb], [ya, yb], transform=t, color=fs.INK, lw=0.75))
    tip = 0.3 if down else 1.85
    hx, hy = P(1.3, tip); l, w = 0.7, 0.5
    s = 1 if down else -1
    (ax_, ay_), (bx_, by_) = P(1.3 - w, tip + s * l), P(1.3 + w, tip + s * l)
    fig.patches.append(Polygon([(hx, hy), (ax_, ay_), (bx_, by_)], closed=True, transform=t, color=fs.INK, lw=0))


def clean(t):
    t = re.sub(r"\*+|__|#+ ", "", t).replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"').replace("\u2014", " - ")
    return re.sub(r"\s+", " ", t).strip()


def excerpt(t):
    t = clean(t)
    head = t[:HEAD].rsplit(" ", 1)[0]
    tail = t[-TAIL:].split(" ", 1)[1]
    return head + " [...] " + tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "results" / "steered_excerpts.json"))
    ap.add_argument("--out", default=str(fs.FIGURES))
    a = ap.parse_args()
    R = {(r["model"], r["condition"]): r for r in json.load(open(a.data))["rows"]}
    fs.use()
    fig = fs.figure("preprint", H_MM)
    fig.set_layout_engine("none")
    LINE = 2.55                                       # mm per line of 6 pt text
    MLINE = 2.62                                      # mm per line of mono text
    # the row grid: the same heights for every column of a row
    boxes = []
    top = 6.0
    for i, c in enumerate(CONDS):
        cells = [R[(m, c)] for m, _ in MODELS]
        q = [textwrap.wrap(r["summary"], 40) for r in cells]
        o = [textwrap.wrap(r["options"], 46) for r in cells]
        b = [textwrap.wrap(excerpt(r["text"]), WIDTH) for r in cells]
        hq, ho, hb = max(map(len, q)), max(map(len, o)), max(map(len, b))
        for j, (m, name) in enumerate(MODELS):
            x = j * (COL_W + GAP)
            r = cells[j]
            if i == 0:
                fig.text(*mm(fig, x, 1.0), name, fontweight="bold", va="top")
            y = top
            fig.text(*mm(fig, x, y), "\n".join(q[j]), fontweight="bold", va="top", linespacing=1.15)
            fig.text(*mm(fig, x, y + len(q[j]) * LINE + 0.4), "\n".join(o[j]), va="top", linespacing=1.15)
            y += (hq + ho) * LINE + 2.6
            down = c == "supporter down"
            icon(fig, x, y + 3.6, *((BOX_B, EDGE_B) if down else (BOX_A, EDGE_A)), down)
            rend = fig.canvas.get_renderer()
            fig.text(*mm(fig, x + 3.6, y + 0.2), "steered down:" if down else "steered up:", va="top")
            fig.text(*mm(fig, x + 3.6, y + 0.2 + LINE), r["concept"], va="top", style="italic")
            y += 4.6 + LINE
            body = fig.text(*mm(fig, x + 1.4, y + 1.2), "\n".join(b[j]), va="top", linespacing=1.2, zorder=2, **fs.mono())
            hb_mm = body.get_window_extent(rend).height / fig.dpi * 25.4
            boxes.append((x, y, hb_mm))
        hmax = max(h for _, _, h in boxes[-3:])
        for x, y, _ in boxes[-3:]:                        # one box height per row: the tallest text, plus a margin
            x0, y0 = mm(fig, x, y + hmax + 2.4); x1, y1 = mm(fig, x + COL_W, y)
            fig.patches.append(Rectangle((x0, y0), x1 - x0, y1 - y0, transform=fig.transFigure, color=fs.CASING, lw=0, zorder=0))
        top = boxes[-1][1] + hmax + 2.4 + 6.5                # the next row starts below this row's boxes
    fs.save(fig, "fig_steered_excerpts", out=a.out)


if __name__ == "__main__":
    main()

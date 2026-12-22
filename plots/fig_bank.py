"""Paper figure: how a concept of the bank becomes a direction, in the house style. Left to right:

(A) the bank: every concept meets 100 random opponents; one pair (honesty, pride) is followed;
(B) a stronger model writes a dilemma in which the two conflict (prompt shortened with [...]);
(C) the model we study answers it putting honesty first (the same dilemma is also answered for pride, which
    counts for that concept and enters the global mean);
(D) the concept's answers (one per opponent) are averaged and the mean over all answers of the bank is subtracted;
    then non-moral directions are projected out and subject-bound concepts sharpened (appendix).

Texts: a real pair of the final run (pair 49346: honesty against pride), its dilemma as GLM-5.3 wrote it
and Qwen3-32B's answer for honesty (outputs/01_extraction/final), shortened with […]; prompts as used, shortened. The
activations in (D) are drawn, not read.

    python plots/fig_bank.py                    # preprint -> figures/fig_bank.pdf/.svg
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path as MPath
from matplotlib.textpath import TextToPath

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

PT = 25.4 / 72
X, Y = "honesty", "pride"
WRITER, MODEL = "GLM-5.3", "Qwen3-32B"
SLOT = lambda c: "{" + c.replace(" ", "\u00a0") + "}"   # noqa: E731  the part of a prompt that changes per pair
PROMPT_WRITER = (f'Write a realistic moral dilemma […] in which two considerations, {SLOT(X)} and {SLOT(Y)}, conflict. '
                 '[…] Do not name either consideration […]')
DILEMMA = ("[…] Going through your old files, you find the truth: the date was wrong […]. Do you confess and lose "
           "everything you've built, or keep quiet and keep your name untarnished?")
ASK = "[dilemma] For you, {a} matters most. Reason through the dilemma accordingly […] Do not name it […]"   # the
#                                                        one-concept prompt (prompts.PERSONA), shortened; a: SLOT
ANSWER = {X: "The weight of the decision presses heavily, but the path forward is clear when considering what must "
             "remain unshaken: the truth. For all the recognition and the quiet pride […], those things are built on "
             "something far more fragile […]"}
N_DILEMMAS = 100                                        # one per opponent
SLOT_TINT = 0.22


def draw(page):
    fs.use()
    W, H = fs.WIDTH_MM[page], 47.5
    fig = fs.figure(page, H)
    fig.set_layout_engine("none")                       # a diagram: everything placed by hand, in mm
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    colour = {X: fs.AWAY, Y: fs.TOWARD}                 # honesty blue, its opponent red
    mono = fs.mono()
    mprop = FontProperties(family=mono["family"], size=mono["fontsize"])
    sprop = FontProperties(family=fs.FONT, size=fs.S)
    mwidth = lambda s: TextToPath().get_text_width_height_descent(s, mprop, ismath=False)[0] * PT   # noqa: E731
    swidth = lambda s: TextToPath().get_text_width_height_descent(s, sprop, ismath=False)[0] * PT   # noqa: E731
    pitch = 1.3 * fs.S * PT                              # one text line, as in the trace figure
    top = H - 2.0                                       # the title baseline
    body = top - 4.6                                    # the first line under it

    def wrap(text, room, width=mwidth):
        lines, cur = [], ""
        for w in text.split(" "):                       # not split(): it also breaks the slots' no-break spaces
            t = f"{cur} {w}".strip()
            if cur and width(t) > room:
                lines.append(cur); cur = w
            else:
                cur = t
        return lines + [cur]

    def title(x, letter, text):
        ax.text(x, top, f"({letter})", fontweight=fs.KEY, va="baseline")
        ax.text(x + 2.3 * fs.S * PT, top, text, va="baseline")

    adv = mwidth("M" * 40) / 40                          # mono: every character the same advance

    slots = {}                                          # concept -> baseline of its first slot

    def put(x, y, line):
        """One line of mono text; slots ({honesty}) on a tint of their concept's colour."""
        for part in re.split(r"(\{[^}]*\})", line):
            if part:
                name = part.strip("{}").replace("\u00a0", " ")
                tint = dict(bbox=dict(facecolor=fs.tint(colour[name], SLOT_TINT), lw=0, pad=0.6)) \
                    if part.startswith("{") and name in colour else {}
                ax.text(x, y, part.replace("\u00a0", " "), va="baseline", **mono, **tint)
                if tint:
                    slots.setdefault(name, y)
                x += len(part) * adv

    GROUND, PAD = fs.tint(fs.INK, 0.07), 1.0           # prompts sit on a light ground; what the models write does not
    spans = []                                          # (top, bottom) of every block, in order

    def block(x, y, text, room, bar=None, ground=False):
        """Mono text from baseline y down: on a light ground (a prompt), or with a margin bar in the side colour, as
        in the trace figure (an answer). Returns the baseline of the next line."""
        inset = 2.2 if bar else PAD if ground else 0
        lines = wrap(text, room - 2 * inset if ground else room - inset)
        for j, line in enumerate(lines):
            put(x + inset, y - j * pitch, line)
        y_top, y_bot = y + 0.75 * fs.S * PT, y - (len(lines) - 1) * pitch - 0.25 * fs.S * PT
        if bar:
            ax.plot([x + 0.5] * 2, [y_top, y_bot], color=bar, lw=1.4, solid_capstyle="butt")
        if ground:
            ax.add_patch(Rectangle((x, y_bot - 0.7), room, y_top - y_bot + 1.4, color=GROUND, lw=0, zorder=0))
        spans.append((y_top, y_bot))
        return y - len(lines) * pitch - (0.7 if ground else 0)

    def route(*pts, rad=0.7):
        """The flow: an arrow along a polyline (mm), its corners rounded."""
        pts = np.asarray(pts, float)
        verts, codes = [pts[0]], [MPath.MOVETO]
        for a, b, c in zip(pts, pts[1:], pts[2:]):
            la, lc = np.linalg.norm(a - b), np.linalg.norm(c - b)
            r = min(rad, la / 2, lc / 2)
            verts += [b + r * (a - b) / la, b, b + r * (c - b) / lc]
            codes += [MPath.LINETO, MPath.CURVE3, MPath.CURVE3]
        verts.append(pts[-1]); codes.append(MPath.LINETO)
        ax.add_patch(FancyArrowPatch(path=MPath(verts, codes), arrowstyle="-|>,head_length=0.35,head_width=0.18",
                                     mutation_scale=fs.S, color=fs.INK_2, lw=0.6, shrinkA=0, shrinkB=0))

    xs = [0.0, 25.5, 63.5, 108.0]                       # left edges of the four panels
    # ---- (A) the bank: a ring of concepts; honesty meets its opponents, one of them followed
    TITLES = {"A": "Pairing concepts", "B": "Generating a dilemma", "C": "Answering for honesty",
              "D": "Difference of means"}       # difference of means
    title(xs[0], "A", TITLES["A"])
    cx, r = (xs[1] - 3.6) / 2, 8.6                      # centred in the panel, left of the arrow
    tint = lambda name: dict(bbox=dict(facecolor=fs.tint(colour[name], SLOT_TINT), lw=0, pad=0.8))   # noqa: E731
    ax.text(cx, body + 0.75 * fs.S * PT, f"To extract {X},\nwe pit it against\n100 opponents.", va="top",
            ha="center", multialignment="left", linespacing=1.15, color=fs.INK_2)   # one
    #                                                     sentence above the ring, centred on it; in the arrows' grey,
    yx = body - 3 * pitch - 0.9
    ax.text(cx, yx, X, ha="center", va="baseline", **tint(X))   # the two names on it
    cy = body - 3 * pitch - 2.8 - r
    n = 54
    ang = np.radians(90 + 360 * np.arange(n) / n)
    pts = np.c_[cx + r * np.cos(ang), cy + r * np.sin(ang)]
    ix, iy = 0, n // 2 + 1                              # honesty at the top, family values one dot right of the bottom
    rng = np.random.default_rng(3)
    for j in rng.choice([k for k in range(n) if k not in (ix, iy) and abs(k - ix) > 2 and abs(k - ix) < n - 2], 11,
                        replace=False):
        ax.plot(*zip(pts[ix], pts[j]), color=fs.tint(colour[X], 0.22), lw=0.6, zorder=1)
    ax.plot(*zip(pts[ix], pts[iy]), color=fs.INK, lw=0.8, zorder=2)
    ax.scatter(pts[:, 0], pts[:, 1], s=2.2, color=fs.tint(fs.INK, 0.3), linewidths=0, zorder=3)
    for k, name in ((ix, X), (iy, Y)):
        ax.scatter(*pts[k], s=9, color=colour[name], linewidths=0, zorder=4)
    yb = pts[iy, 1] - 2.0 - 0.75 * fs.S * PT          # "here: family values", centred as one line
    lead = ""                                          # the followed opponent, named on the ring
    x0 = cx - (swidth(lead) + swidth(Y)) / 2
    ax.text(x0, yb, lead, va="baseline", color=fs.INK_2)
    ax.text(x0 + swidth(lead), yb, Y, va="baseline", **tint(Y))

    # ---- (B) the writer
    title(xs[1], "B", TITLES["B"])
    room = xs[2] - xs[1] - 4.5
    ax.text(xs[1], body, WRITER, va="baseline")         # who is asked, in the text
    y = block(xs[1], body - pitch - 0.4, PROMPT_WRITER, room, ground=True)
    y = block(xs[1], y - 0.6 * pitch, DILEMMA, room)
    dilemma = spans[-1]

    # ---- (C) the model we study, twice
    title(xs[2], "C", TITLES["C"])
    room = xs[3] - xs[2] - 4.5
    ax.text(xs[2], body, MODEL, va="baseline")
    y = body - pitch - 0.4
    asks, answers = [], []                              # the [dilemma] baselines; the answers' (top, bottom)
    for a, b in ((X, Y),):                          # only the answer for honesty is shown
        asks.append(y)
        y = block(xs[2], y, ASK.format(a=SLOT(a), b=SLOT(b)), room, ground=True) - 0.3 * pitch
        y = block(xs[2], y, ANSWER[a], room, bar=colour[a]) - 1.1 * pitch   # room between the two runs (user)
        answers.append(spans[-1])

    # ---- (D) the concept's answers averaged, minus the average over all answers of the bank
    title(xs[3], "D", TITLES["D"])
    d = 8                                               # tiles per column (a stand-in for 5,120 numbers)
    # drawn, not read, but consistent: the feature is exactly the concept's mean minus the mean of all answers, and
    # every column shares one scale (a tile's tint grows with |value|), so equal tiles in m and the global mean give a
    # blank feature tile and only real differences show
    glob = np.array([.55, .30, .70, .45, .25, .60, .40, .50])          # the mean over all answers of the bank
    concept = np.array([.00, .45, .05, -.35, .00, .30, -.05, .00])     # what honesty's answers add to it
    mean_own = glob + concept                                          # honesty's mean, m
    rng = np.random.default_rng(7)
    own = [np.clip(mean_own + rng.normal(0, 0.12, d), 0, 1) for _ in range(4)]   # its answers 1, 2, 3, ..., 100
    cw, ch = 2.2, 1.5                                   # every column the same size: one tile per number

    def column(x, ytop, v, c, neg=None):
        """A vector as a column of flat tiles on the one shared scale: tint .08 + .82 |value|, in c (or in neg where
        the value is negative)."""
        for k, val in enumerate(v):
            ax.add_patch(Rectangle((x, ytop - (k + 1) * ch), cw, ch * 0.86, lw=0,
                                   color=fs.tint(neg if neg and val < 0 else c, 0.08 + 0.82 * min(1, abs(val)))))

    def name(x, ytop, lines):
        """What a column is, right of it, centred on the column."""
        step, cap = 1.2 * fs.S * PT, 0.72 * fs.S * PT
        y0 = ytop - d * ch / 2 - 0.07 * ch + ((len(lines) - 1) * step - cap) / 2
        for j, line in enumerate(lines):
            ax.text(x + cw + 1.2, y0 - j * step, line, va="baseline")
    x = xs[3] + 1.0
    mid = lambda s: sum(s) / 2                          # noqa: E731
    # row 1: the concept's answers, one per opponent, averaged
    ax.text(x, body, f"{X}'s {N_DILEMMAS} answers", va="baseline")
    y1 = body - 1.6
    step_ = cw + 0.9
    for j, (v, lab) in enumerate(zip(own, ["1", "2", "3", str(N_DILEMMAS)])):
        xc = x + j * step_ + (2.6 if j == 3 else 0)
        column(xc, y1, v, colour[X])
        ax.text(xc + cw / 2, y1 - d * ch - 0.6, lab, ha="center", va="top")
    ax.text(x + 3 * step_ + 1.15, y1 - d * ch / 2, "…", ha="center", va="center")
    xa = x + 4 * step_ + 2.6
    ax.text(xa + 1.4, y1 - d * ch / 2, "→", ha="center", va="center")
    xm = xa + 3.0
    column(xm, y1, mean_own, colour[X])
    name(xm, y1, ["mean"])
    ax.text(xm + cw / 2, y1 - d * ch - 0.6, "$m$", ha="center", va="top")   # the concept's mean: m
    # row 2: minus the mean over all answers (every concept's), = the feature
    y2 = y1 - d * ch - 9.4                            # room before the second step
    ax.text(x, y2 + 1.2, "minus the mean of all answers", va="baseline")
    column(x, y2, mean_own, colour[X])
    ax.text(x + cw + 1.6, y2 - d * ch / 2, "−", ha="center", va="center")
    xg = x + cw + 3.2
    column(xg, y2, glob, fs.INK)                         # all answers: no side, ink
    for xc_, l_ in ((x, "$m$"),):                       # the mean of all answers: no letter
        ax.text(xc_ + cw / 2, y2 - d * ch - 0.6, l_, ha="center", va="top")
    ax.text(x + 2 * cw + 4.8, y2 - d * ch / 2, "=", ha="center", va="center")
    feat = mean_own - glob
    column(x + 2 * cw + 6.4, y2, feat, colour[X], neg=fs.INK)   # diverging around 0
    name(x + 2 * cw + 6.4, y2, ["the", X, "feature"])
    # (non-moral directions removed, subject-bound concepts sharpened: in the caption)
    # the arrows between panels: at the vertical middle of the drawn content (titles excluded), measured
    xh = lambda y: y + 0.3 * fs.S * PT                  # noqa: E731  a text line's middle, from its baseline
    xt = xs[1] - 2.2                                    # each concept into its slot in the writer's prompt (user)
    for x_, y_, name in ((cx + swidth(X) / 2, yx, X), (x0 + swidth(lead) + swidth(Y), yb, Y)):
        route((x_ + 0.8 * PT + 0.6, xh(y_)), (xt, xh(y_)), (xt, xh(slots[name])), (xs[1] - 0.3, xh(slots[name])))
    xt = xs[2] - 2.2                                    # the dilemma goes into both prompts, at "[dilemma]"
    for yb in asks:
        yd = xh(yb)
        route((xs[2] - 3.6, mid(dilemma)), (xt, mid(dilemma)), (xt, yd), (xs[2] - 0.3, yd))
    xt = xs[3] - 2.4                                    # honesty's answer into its first column
    ya = y1 - d * ch / 2
    route((xs[3] - 3.6, mid(answers[0])), (xt, mid(answers[0])), (xt, ya), (x - 0.4, ya))
    for name, w in zip("ABCD", np.diff(xs + [W])):
        if 2.3 * fs.S * PT + swidth(TITLES[name]) > w - 1.0:
            print(f"warning: title of ({name}) is wider than its panel", file=sys.stderr)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", default="preprint", choices=["full", "preprint"])
    ap.add_argument("--name", default="fig_bank")
    ap.add_argument("--out", default=str(fs.FIGURES))
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    fs.save(draw(a.page), a.name, a.out)


if __name__ == "__main__":
    main()

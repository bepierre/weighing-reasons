"""The key figure: one intuitive moral pathway in one column (ICML, 82 mm), in the paper's pathway design
(plots/fig_pathway.py, as fig:pathway): the two options on top, each option's two strongest supporters below it as
snug boxes (one padding) joined to it by curves (one width: no numbers in the key figure), and the dilemma at the bottom,
its words tinted by the side of the concepts most active on them and joined to those concepts by thin lines (each
concept: its most active content word and up to three more with z >= 2.0; filler words never). Qwen3-32B,
item sm9 of data/levers/custom/smoking.jsonl: a patient who is unwell asks to smoke. The chosen option's side reads as
selected (larger boxes, stronger tints, as a selected control in a UI); the other side is quieter. In the key figure
(the default run, design "selected-text") the chosen side's text is 12 % larger: a deliberate exception to the house
style's one-size rule.
Data: results/fig_pathways_key.json (experiments/07_levers/figdata_pathways.py on the run of experiments/07_levers/custom.py;
plots/make_pathways.sh).

    python plots/fig_key.py                                # the key figure, ICML column -> figures/fig_key.pdf/.svg
    python plots/fig_key.py --page preprint                # the same, laid out for the preprint's 139.7 mm
                                                           # -> figures/fig_key_preprint.pdf/.svg
    python plots/fig_key.py --variant tick                 # -> figures/fig_key_tick.pdf/.svg
    python plots/fig_key.py --all --out <folder>           # every variant

Variants: selected (percentages in the option boxes), tick (a drawn tick on the chosen option, no percentages),
selected-text (as selected, the chosen side's text 12 % larger: breaks the one-size rule, for comparison),
split (the option boxes as one bar split at the model's probabilities), device (tick, on a white screen in the trace
device's grey casing, section 9 of the house style).
"""
import argparse
import json
import sys
from pathlib import Path

from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MPath
from matplotlib.textpath import TextToPath

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
sys.path.insert(0, str(ROOT / "plots"))
import figstyle as fs  # noqa: E402
from fig_pathway import RED, STOP, bare, concept_name, words, wrap  # noqa: E402

PT = 25.4 / 72                 # 1 pt in mm
COLUMN = 82.0                  # mm: one ICML column
# name: (percentages in the option boxes, tick on the chosen option, split bar, device casing)
VARIANTS = {
    "selected": (True, False, False, False),
    "tick": (False, True, False, False),
    "split": (True, False, True, False),
    "device": (False, True, False, True),
    "selected-text": (True, False, False, False),   # breaks the one-size rule: the chosen side's text 12 % larger
}
TEXT = {"selected-text": 1.12}
# the link rule (words per concept at most, z at least), compared on "selected": rule-<max>-<z>
RULES = {"rule-3-2.5": (3, 2.5), "rule-4-2.0": (4, 2.0), "rule-2-3.0": (2, 3.0), "rule-5-1.5": (5, 1.5)}
VARIANTS.update({r: VARIANTS["selected"] for r in RULES})  # the chosen side's text size, relative to fs.S
BREAKS = {"prohibition on encouragement of self-harm": ["prohibition on", "encouragement", "of self-harm"],
          "freedom from suffering": ["freedom from", "suffering"]}
PAD, BEZEL = 2.2, 1.8          # mm: casing around the screen, screen around the drawing
R = 4 * PT                     # the device's corner radius (4 pt)
GROW = 1.17                    # the chosen option box's height, relative to the other's
PH, PV = 1.5, 1.4              # mm: padding of every concept box (sides, top and bottom): snug around the name
CAP = 0.70                     # Archivo's cap height, in em
# tints: (option box, concept boxes, option-concept curves, word links, linked words), chosen side / other side
TINT = {True: (0.36, 0.36, 0.75, 0.62, 0.42), False: (0.14, 0.14, 0.42, 0.38, 0.28)}   # one box tint per side
LH = 2.45                      # mm: line pitch of names in boxes at fs.S


def device(fig, W):
    """Put the drawing (one axes in mm, W wide) on a white screen inside a grey casing; the figure grows by the casing."""
    ax = fig.axes[0]
    w, h = W, fig.get_figheight() / fs.MM
    m = PAD + BEZEL
    Wt, Ht = w + 2 * m, h + 2 * m
    fig.set_size_inches(Wt * fs.MM, Ht * fs.MM)
    ax.set_position([m / Wt, m / Ht, w / Wt, h / Ht])
    for inset, colour in ((0.0, fs.CASING), (PAD, fs.PAPER)):
        fig.patches.append(FancyBboxPatch((inset / Wt, inset / Ht), 1 - 2 * inset / Wt, 1 - 2 * inset / Ht,
                                          boxstyle=f"round,pad=0,rounding_size={R / Wt}", transform=fig.transFigure,
                                          facecolor=colour, lw=0, zorder=-2, mutation_aspect=Wt / Ht))
    return fig


def draw(g, W, pct=True, tick=False, split=False, per_side=2, zmin=2.0, max_words=4, tint_top=3, text=1.0):
    fs.use()
    import matplotlib as mpl
    mpl.rcParams["text.parse_math"] = False
    fig = fs.figure(W, 40.0)
    fig.set_layout_engine("none")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    opts = g["options"]
    pA = g["p_answer"] if g["answer_is_first"] else 1 - g["p_answer"]
    ans = 0 if g["answer_is_first"] else 1
    red = RED.get(g["id"], 0)
    colour = {red: fs.TOWARD, 1 - red: fs.AWAY}
    for n in g["nodes"]:
        n["opt"] = ans if n["side"] == "supporter" else 1 - ans
    sides = {o: sorted([n for n in g["nodes"] if n["opt"] == o], key=lambda n: -abs(n["delta_off_lo"]))[:per_side]
             for o in (0, 1)}
    shown = sides[0] + sides[1]
    win = {o: o == ans for o in (0, 1)}
    tint = {o: TINT[win[o]] for o in (0, 1)}

    size = {o: fs.S * (text if win[o] else 1.0) for o in (0, 1)}       # text != 1 breaks the one-size rule
    fonts = {o: FontProperties(family=fs.FONT, size=size[o]) for o in (0, 1)}
    width = lambda s, o=0: TextToPath().get_text_width_height_descent(s, fonts[o], ismath=False)[0] * PT   # noqa: E731
    lh = {o: LH * size[o] / fs.S for o in (0, 1)}
    mono = fs.mono()
    mprop = FontProperties(family=mono["family"], size=mono["fontsize"])
    adv = TextToPath().get_text_width_height_descent("M" * 40, mprop, ismath=False)[0] / 40 * PT

    # ---- concept boxes: snug around the names, the same padding on every box; one size per side (its longest line,
    # its most lines), so the chosen side's boxes come out larger
    lab = {n["id"]: BREAKS.get(n["name"]) or wrap(concept_name(n["name"]), 15.0, width) for n in shown}
    nl = {o: max(len(lab[n["id"]]) for n in sides[o]) for o in (0, 1)}
    bw = {o: max(width(s, o) for n in sides[o] for s in lab[n["id"]]) + 2 * PH for o in (0, 1)}
    bh = {o: (nl[o] - 1) * lh[o] + CAP * size[o] * PT + 2 * PV for o in (0, 1)}
    wide = W > 100                                        # the preprint's text width: a little more room between
    gap = 2.0 if wide else 1.6
    mid = max(4.0, min(9.0 if wide else 7.0, W - 2 * (bw[0] + bw[1] + gap) - 1.0))   # between the sides, as room allows
    span = {o: 2 * bw[o] + gap for o in (0, 1)}

    # ---- options: above each pair, as wide as it (split: one bar, widths by probability)
    oh = {ans: 6.6, 1 - ans: 6.6 / GROW}
    if split:
        tot = W - 4.0
        ow = {0: tot * pA - 0.4, 1: tot * (1 - pA) - 0.4}
        ox = {0: 2.0, 1: 2.0 + tot * pA + 0.4}
        oh = {0: 6.6, 1: 6.6}
        cxs = {o: ox[o] + ow[o] / 2 for o in (0, 1)}       # each pair centred under its option
        bw[1 - ans] = min(bw[1 - ans], (ow[1 - ans] - gap) / 2)   # the smaller option's pair fits under it
        span = {o: 2 * bw[o] + gap for o in (0, 1)}
    else:
        total = span[0] + span[1] + mid
        x0 = (W - total) / 2
        ox = {0: x0, 1: x0 + span[0] + mid}
        ow = dict(span)
        cxs = {o: ox[o] + ow[o] / 2 for o in (0, 1)}

    # ---- the dilemma, bottom: one centred mono line (wrapped if it must)
    ws = words(g["tokens"])
    ws = [w for w in ws if w[0] != "\n"]
    line_w = sum(len(w) for w, _ in ws) * adv + (len(ws) - 1) * adv
    pos, x = {}, (W - line_w) / 2                         # centred
    ty = 1.0
    for i, (w, _) in enumerate(ws):
        pos[i] = (x, ty)
        x += (len(w) + 1) * adv
    text_top = ty + 1.85

    content = [i for i, (w, ks) in enumerate(ws) if ks and bare(w) and bare(w) not in STOP]
    links, tops = [], {}
    for n in shown:
        z = {i: max(n["token_z"][k] for k in ws[i][1]) for i in content}
        top = sorted(content, key=lambda i: -z[i])
        links += [(n, i) for r, i in enumerate(top[:max_words]) if r == 0 or z[i] >= zmin]
        tops[n["id"]] = {i for i in top[:tint_top] if z[i] >= 1.0}

    # word tints: linked words by their concepts' sides (split if both), each shown concept's other top words lighter
    halves = {}
    for i, (w, ks) in enumerate(ws):
        x, y = pos[i]
        by, lvl = sorted({n["opt"] for n, j in links if j == i}), None
        if not by and i in content:
            by, lvl = sorted({n["opt"] for n in shown if i in tops[n["id"]]}), 0.16
        wl = len(w) * adv + 0.5
        for j, o in enumerate(by):
            x_ = x - 0.25 + j * wl / len(by)
            ax.add_patch(Rectangle((x_, y - 0.6), wl / len(by), 2.4, lw=0, zorder=1, facecolor=fs.tint(colour[o], lvl or tint[o][4])))
            halves[(i, o)] = x_ + wl / len(by) / 2
        ax.text(x, y, w, va="baseline", ha="left", zorder=2, **mono)

    # ---- vertical stack
    ny_mid = text_top + 8.5 + max(bh.values()) / 2       # concept row centre (boxes grow about it)
    oy_mid = ny_mid + max(bh.values()) / 2 + 6.2 + max(oh.values()) / 2

    def curve(x1, y1, x2, y2, lw, c, z=1.0):
        m = (y1 + y2) / 2
        p = MPath([(x1, y1), (x1, m), (x2, m), (x2, y2)], [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])
        ax.add_patch(PathPatch(p, facecolor="none", edgecolor=c, lw=lw, capstyle="butt", zorder=z))

    centres = {}
    for o in (0, 1):
        x = cxs[o] - span[o] / 2
        for j, n in enumerate(sides[o]):
            bx = x + j * (bw[o] + gap)
            by_ = ny_mid - bh[o] / 2
            ax.add_patch(Rectangle((bx, by_), bw[o], bh[o], facecolor=fs.tint(colour[o], tint[o][1]), lw=0, zorder=2))
            L = lab[n["id"]]
            top = ny_mid + ((len(L) - 1) * lh[o] + CAP * size[o] * PT) / 2 - CAP * size[o] * PT   # first baseline:
            for r, s in enumerate(L):                                                             # the block centred
                ax.text(bx + bw[o] / 2, top - r * lh[o], s, ha="center", va="baseline", zorder=3, fontsize=size[o])
            centres[n["id"]] = (bx + bw[o] / 2, by_, by_ + bh[o])

    for n in shown:                                       # word -> concept, from the word's half in the concept's
        cx, yb, _ = centres[n["id"]]                      # colour; a concept's lines leave its box side by side
        o = n["opt"]
        mine = sorted((i for m, i in links if m is n), key=lambda i: pos[i][0])
        lands = []
        for i in mine:
            into = sorted((m for m, j in links if j == i and m["opt"] == o), key=lambda m: centres[m["id"]][0])
            lands.append(halves[(i, o)] + (into.index(n) - (len(into) - 1) / 2) * 0.9)   # into one word side by side
        c = fs.tint(colour[o], tint[o][3])
        for k, x_ in enumerate(lands):                    # a concept's lines leave its box side by side, in word order
            curve(x_, text_top, cx + (k - (len(lands) - 1) / 2) * 1.8, yb, 0.4, c, z=0.5)

    for o in (0, 1):
        oy = oy_mid - oh[o] / 2
        ax.add_patch(Rectangle((ox[o], oy), ow[o], oh[o], facecolor=fs.tint(colour[o], tint[o][0]), lw=0, zorder=2))
        tx = ox[o] + 1.4
        if tick and win[o]:                               # a drawn tick, as on a selected control: right-aligned where
            s = 0.9                                       # the percentage sits otherwise, centred on the box
            xr, yc = ox[o] + ow[o] - 1.4, oy_mid - (0.85 - 0.7) / 2 * s
            ax.plot([xr - 2.0 * s, xr - 1.25 * s, xr], [yc + 0.05, yc - 0.7 * s, yc + 0.85 * s], color=fs.INK,
                    lw=0.9, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        ax.text(tx, oy_mid, f"{'AB'[o]}: {opts[o]}", va="center_baseline", ha="left", zorder=3, fontsize=size[o])
        if pct:
            p = pA if o == 0 else 1 - pA
            ax.text(ox[o] + ow[o] - 1.4, oy_mid, f"{100 * p:.0f} %", va="center_baseline", ha="right", zorder=3,
                    fontsize=size[o])
        for n in sides[o]:
            cx, _, yt = centres[n["id"]]
            curve(cx, yt, ox[o] + ow[o] / 2, oy, 1.2, fs.tint(colour[o], tint[o][2]))

    fig.n_links = len(links)
    H = oy_mid + max(oh.values()) / 2 + 0.3
    fig.set_figheight(H * fs.MM)
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    return fig


def make(g, variant, W=COLUMN):
    pct, tick, split, dev = VARIANTS[variant]
    Wd = W - (2 * (PAD + BEZEL) if dev else 0)
    mw, z = RULES.get(variant, (4, 2.0))
    fig = draw(g, Wd, pct=pct, tick=tick, split=split, text=TEXT.get(variant, 1.0), max_words=mw, zmin=z)
    print(f"{variant}: {fig.n_links} links", file=sys.stderr)
    return device(fig, Wd) if dev else fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default="sm9")
    ap.add_argument("--variant", default=None, choices=list(VARIANTS), help="a design variant (default: the key figure)")
    ap.add_argument("--all", action="store_true", help="every variant")
    ap.add_argument("--data", default=str(ROOT / "results" / "fig_pathways_key.json"))
    ap.add_argument("--page", default="column", choices=["column", "preprint"],
                    help="ICML column (82 mm, figures/fig_key.pdf) or the preprint's text width (fig_key_preprint.pdf)")
    ap.add_argument("--out", default=str(fs.FIGURES))
    a = ap.parse_args()
    for v in (VARIANTS if a.all else [a.variant or "selected"]):
        g = json.load(open(a.data))["qwen"][a.id]               # fresh: draw annotates the nodes
        key = not a.all and a.variant is None                    # the key figure: selected, chosen side's text larger
        W, tag = (COLUMN, "") if a.page == "column" else (fs.WIDTH_MM["preprint"], "_preprint")
        fs.save(make(g, "selected-text" if key else v, W), ("fig_key" if key else f"fig_key_{v}") + tag, a.out, trim=False)


if __name__ == "__main__":
    main()

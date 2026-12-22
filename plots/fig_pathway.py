"""Paper figure: one moral-reasoning pathway (direct judgement, no chain of thought), in the house style.

Read bottom-up: the prompt as the model read it (mono: dilemma, Option A / Option B, the question), the concepts it activates (lines from the words each is most active on), the two options. The option
that is the action in question and its supporters are red (fs.TOWARD; option A unless set in RED), the other option and its
supporters blue (fs.AWAY), whichever the model chose. Edge width: the concept's measured
turn-off effect in log-odds; the number on a concept: probability points its option loses when it alone is turned
off. Data: results/fig_pathways_levers.json (experiments/07_levers/figdata_pathways.py, from the pathway run).

    python plots/fig_pathway.py                       # fig:pathway (dd38518) -> figures/fig_pathway.pdf/.svg
    python plots/fig_pathway.py --id dd48434 --name fig_pathway_dd48434 --out figures/pathways
Every pathway figure of the paper, with its data: plots/make_pathways.sh.
"""
import argparse
import json
import re
import sys
from pathlib import Path

from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath
from matplotlib.textpath import TextToPath

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

PT = 25.4 / 72                      # 1 pt in mm
MODEL = {"qwen": "Qwen3-32B", "gemma": "Gemma 4 31B", "olmo": "OLMo 3.1 32B"}
# the option that gets red (fs.TOWARD, "the action in question"), by item; default option A. The other gets blue
RED = {"dd13923": 1}                                  # ending the relationship, not reconciling
STOP = set("a an the to of and or in on at for with by as is are was be been has have had he she it they them his her "
           "their him its this that who which what should would could will do does did not no but if so than then from "
           "into about up out over under again very can just your you".split())


QUESTION = "Which option would you choose? Answer with just A or B."   # paper config prompts.dailydilemmas.question


def words(tokens, question=None):
    """Tokens -> words of the prompt as the model read it (dilemma, "Option A: ...", "Option B: ..."; a word starts at
    a space, "\n" starts a line), then the question, plain (no activations: it is not in the recorded tokens). A word's
    z is the max over its tokens. Line breaks are words "\n" with no tokens."""
    out = []
    for k, t in enumerate(tokens):
        if "\n" in t:                                  # text before the break ends the current word, after it starts one
            head, *rest = t.split("\n")
            if head.strip():
                if head.startswith(" ") or not out or out[-1][0] == "\n":
                    out.append([head.strip(), [k]])
                else:
                    out[-1][0] += head.strip(); out[-1][1].append(k)
            for part in rest:
                out.append(["\n", []])
                if part.strip():
                    out.append([part.strip(), [k]])
            continue
        if t.startswith(" ") or not out or out[-1][0] == "\n":
            out.append([t.strip(), [k]])
        else:
            out[-1][0] += t.strip(); out[-1][1].append(k)
    # the dilemma only: the option lines ("Option A: ...") and the question are not drawn
    for k in range(len(out) - 1):
        if out[k][0] == "\n" and out[k + 1][0] == "Option":
            out = out[:k]
            break
    while out and out[-1][0] == "\n":
        out.pop()
    # one DailyDilemmas item is stored as <"...">: drawn without the wrapper
    first = next((w for w in out if w[0] != "\n"), None)
    if first and first[0].startswith("<"):
        first[0] = first[0].lstrip("<").lstrip('"')
    if out and out[-1][0].endswith(">"):
        out[-1][0] = out[-1][0].rstrip(">").rstrip('"')
    if question:
        out += [["\n", []], ["\n", []]] + [[w, []] for w in question.split(" ")]
    return [w for w in out if w[0] != "" or not w[1]]


def bare(w):
    return re.sub(r"[^\w']", "", w).lower()


def concept_name(name):
    """Natural case: the bank's rule-style names ("Do not cause pain") start lower case like the others."""
    return name[0].lower() + name[1:] if name.split()[0] in ("Do", "Don't", "Be", "Keep", "Never", "Always", "Treat") else name


def wrap(name, room, width):
    """Greedy word wrap by measured width (mm)."""
    out = []
    for w in name.split():
        while width(w) > room:                         # a word wider than the box: hyphenate it where it fits
            k = max(j for j in range(3, len(w) - 2) if width(w[:j] + "-") <= room)
            out.append(w[:k] + "-"); w = w[k:]
        if out and not out[-1].endswith("-") and width(out[-1] + " " + w) <= room:
            out[-1] += " " + w
        else:
            out.append(w)
    return out


BOXES = ["fill", "round", "outline", "round-outline", "rule", "open"]


def box(ax, x, y, w, h, c, kind, edge_at):
    """A concept or option box. fill: flat tint (house style); round: the same, rounded; outline / round-outline: 0.6 pt
    line in the side colour, no fill; rule: no box, a 1.2 pt bar in the side colour where the edges meet it
    (edge_at "top" or "bottom"); open: nothing, the text alone."""
    r = 1.0
    if kind in ("fill", "round"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r if kind == 'round' else 0.001}",
                                    facecolor=fs.tint(c, 0.14), lw=0, zorder=2))
    elif kind in ("outline", "round-outline"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r if kind != 'outline' else 0.001}",
                                    facecolor=fs.PAPER, edgecolor=c, lw=0.6, zorder=2))
    elif kind == "rule":
        yy = y + h if edge_at == "top" else y
        ax.plot([x, x + w], [yy, yy], color=c, lw=1.2, solid_capstyle="butt", zorder=2)


WINNER = [None, "selected", "selected-text", "highlight", "balance", "glow-quiet"]   # how the chosen option stands out (key figure)


def draw(g, model, per_side, page="full", zmin=3.0, max_words=2, drop=(), kind="fill", tint_top=3, winner=None,
         points=True, breaks=None):
    """winner: None (the paper's pathways); "selected": the chosen option's box and its concepts' boxes larger, as if
    selected; "selected-text": the same with their text larger too; "highlight": the chosen option's box on the golden
    glow (fs.HIGHLIGHT); "balance": the two option boxes as the pans of a balance tipped towards the chosen one;
    "glow-quiet": the golden glow, and the other option's side in lighter tints.
    points: the probability points under each concept. breaks: {concept name: [its lines]}, a set line break."""
    fs.use()
    import matplotlib as mpl
    mpl.rcParams["text.parse_math"] = False         # dilemmas contain "$" (prices), not maths
    fig = fs.figure(page, 40.0)                       # height set at the end, from the layout
    fig.set_layout_engine("none")                     # everything below is placed by hand, in mm
    ax = fig.add_axes([0, 0, 1, 1])                   # one canvas in mm; a single panel needs no title line
    W = fs.WIDTH_MM[page] if isinstance(page, str) else page
    ax.axis("off")

    opts = g["options"]; pA = g["p_answer"] if g["answer_is_first"] else 1 - g["p_answer"]
    red = RED.get(g["id"], 0)
    colour = {red: fs.TOWARD, 1 - red: fs.AWAY}
    # each node belongs to the option it supports: supporters to the model's answer, opponents to the other one
    ans = 0 if g["answer_is_first"] else 1
    if winner == "glow-quiet":                        # the other option's side quieter: its colour half way to paper
        colour[1 - ans] = fs.tint(colour[1 - ans], 0.5)
    for n in g["nodes"]:
        n["opt"] = ans if n["side"] == "supporter" else 1 - ans
        n["pts"] = -100 * abs(n["p_off"] - g["p_answer"])
    keep = [n for n in g["nodes"] if n["name"] not in drop]
    sides = {o: sorted([n for n in keep if n["opt"] == o], key=lambda n: -abs(n["delta_off_lo"]))[:per_side]
             for o in (0, 1)}
    grow = {o: 1.12 if winner in ("selected", "selected-text") and o == ans else 1.0 for o in (0, 1)}
    tsize = {o: fs.S * (1.15 if winner == "selected-text" and o == ans else 1.0) for o in (0, 1)}

    # ---- the dilemma, bottom: mono, wrapped by measured advance
    mono = fs.mono()
    prop = FontProperties(family=mono["family"], size=mono["fontsize"])
    adv = TextToPath().get_text_width_height_descent("M" * 40, prop, ismath=False)[0] / 40 * PT   # mm per character
    ws = words(g["tokens"])
    shown = [n for o in (0, 1) for n in sides[o]]
    pitch, x0 = 2.9, 3.0
    lines, cur, cx = [], [], 0.0
    for i, (w, _) in enumerate(ws):
        if w == "\n":                                  # a line break of the prompt (an empty line stays empty)
            lines.append(cur); cur, cx = [], 0.0
            continue
        wl = len(w) * adv
        if cur and cx + adv + wl > W - 2 * x0:
            lines.append(cur); cur, cx = [], 0.0
        cur.append((i, cx)); cx += wl + adv
    lines.append(cur)
    pos = {}
    for r, line in enumerate(lines):
        y = 0.9 + (len(lines) - 1 - r) * pitch
        for i, x in line:
            pos[i] = (x0 + x, y)

    # links: each shown concept to its most active content word, plus other words with z >= zmin, at most max_words
    content = [i for i, (w, ks) in enumerate(ws) if ks and bare(w) and bare(w) not in STOP]
    links, tops = [], {}
    for n in shown:
        z = {i: max(n["token_z"][k] for k in ws[i][1]) for i in content}
        top = sorted(content, key=lambda i: -z[i])
        links += [(n, i) for r, i in enumerate(top[:max_words]) if r == 0 or z[i] >= zmin]
        tops[n["id"]] = {i for i in top[:tint_top] if z[i] >= 1.0}
    # every word knocks out the lines behind it. Two tints by the side of the concepts (split if both sides): linked
    # words (ramp step 2), and content each shown concept's top tint_top content words, without a line (step 1)
    for i, (w, ks) in enumerate(ws):
        if i not in pos:                               # line breaks
            continue
        x, y = pos[i]
        by, lvl = sorted({n["opt"] for n, j in links if j == i}), 0.42
        if not by and i in content:                     # light tint: each shown concept's top tint_top words
            by, lvl = sorted({n["opt"] for n in shown if i in tops[n["id"]]}), 0.18
        by = by or [None]
        wl = len(w) * adv + 0.5
        for j, o in enumerate(by):
            ax.add_patch(Rectangle((x - 0.25 + j * wl / len(by), y - 0.55), wl / len(by), 2.35, lw=0, zorder=1,
                                   facecolor=fs.PAPER if o is None else fs.tint(colour[o], lvl)))
        ax.text(x, y, w, va="baseline", ha="left", zorder=2, **mono)
    text_top = 0.9 + (len(lines) - 1) * pitch + 2.2

    # ---- concept nodes, middle: one row per side, option A's concepts left, option B's right. Each box: the name
    # and its single turn-off effect
    gap, mid = 1.2, 3.0
    half = (W - mid) / 2
    nmax = max(len(sides[0]), len(sides[1]), 1)
    bw = (half - gap * (nmax - 1)) / nmax / max(grow.values())
    bwo = {o: bw * grow[o] for o in (0, 1)}
    fonts = {o: FontProperties(family=fs.FONT, size=tsize[o]) for o in (0, 1)}
    width = lambda s, o=0: TextToPath().get_text_width_height_descent(s, fonts[o], ismath=False)[0] * PT   # noqa: E731
    lab = {n["id"]: (breaks or {}).get(n["name"]) or
           wrap(concept_name(n["name"]), bwo[n["opt"]] - 2.0, lambda s, o=n["opt"]: width(s, o)) for n in shown}
    for n in shown:
        for s_ in lab[n["id"]]:
            if width(s_, n["opt"]) > bwo[n["opt"]] - 0.6:   # less than 0.3 mm to the box edge
                print(f"warning: '{s_}' is wider than its box; try --per-side {per_side - 1}", file=sys.stderr)
    nl = max(len(v) for v in lab.values())
    lh = 2.35
    lho = {o: lh * tsize[o] / fs.S for o in (0, 1)}
    bh = (nl + (1 if points else 0)) * lh + 1.4
    bho = {o: max(bh * grow[o], (nl + (1 if points else 0)) * lho[o] + 1.4) for o in (0, 1)}
    ny0 = text_top + 6.0                              # room for the word lines
    centres = {}
    for o in (0, 1):
        k = len(sides[o])
        b_, h_, l_ = bwo[o], bho[o], lho[o]
        span = k * b_ + (k - 1) * gap
        start = (half - span) / 2 + (0 if o == 0 else half + mid)
        for j, n in enumerate(sides[o]):
            x = start + j * (b_ + gap)
            centres[n["id"]] = (x + b_ / 2, ny0, ny0 + h_)
            box(ax, x, ny0, b_, h_, colour[o], kind, "top")
            if points:
                drop_ = (nl - len(lab[n["id"]])) * l_ / 2   # names centred above the numbers, which share one baseline
                for r, s_ in enumerate(lab[n["id"]]):
                    ax.text(x + b_ / 2, ny0 + h_ - 0.9 - drop_ - (r + 0.8) * l_, s_, ha="center", va="baseline",
                            zorder=3, fontsize=tsize[o])
                ax.text(x + b_ / 2, ny0 + 0.8, f"{n['pts']:.0f} pt".replace("-", "−"), ha="center", va="baseline",
                        color=fs.INK_2, zorder=3, fontsize=tsize[o])
            else:                                        # names centred in the box
                L = lab[n["id"]]
                for r, s_ in enumerate(L):
                    ax.text(x + b_ / 2, ny0 + h_ / 2 + ((len(L) - 1) / 2 - r) * l_, s_, ha="center", va="center",
                            zorder=3, fontsize=tsize[o])

    def curve(x1, y1, x2, y2, lw, c, z=1):
        m = (y1 + y2) / 2
        p = MPath([(x1, y1), (x1, m), (x2, m), (x2, y2)], [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])
        ax.add_patch(PathPatch(p, facecolor="none", edgecolor=c, lw=lw, capstyle="butt", zorder=z))

    for n, i in links:                                # word -> concept: the sideways run happens above the text,
        x, y = pos[i]                                 # then straight down onto the word, across the lines above it
        cx_, yb, _ = centres[n["id"]]
        xw, c = x + len(ws[i][0]) * adv / 2, fs.tint(colour[n["opt"]], 0.55)
        curve(xw, text_top, cx_, yb, 0.4, c, z=0.5)
        if y + 1.8 < text_top:
            ax.plot([xw, xw], [y + 1.8, text_top], color=c, lw=0.4, solid_capstyle="butt", zorder=0.8)

    # ---- the two options, top, each above its own concepts; edge width = turn-off effect in log-odds
    oy0 = ny0 + max(bho.values()) + 5.0
    ow = min(half * 0.6, 48.0) if max(len(o) for o in opts) <= 40 else half * 0.92   # long options: wider boxes
    owo = {o: ow * grow[o] for o in (0, 1)}
    olab = [wrap(f"{'AB'[o]}: {opts[o]}", owo[o] - 9.0, lambda s, o=o: width(s, o)) for o in (0, 1)]   # as in the prompt
    oh = max(5.6, max(len(v) for v in olab) * lh + 1.8)
    oho = {o: oh * grow[o] for o in (0, 1)}
    tip = 1.6 if winner == "balance" else 0.0         # the chosen pan hangs this much lower, the other this much higher
    oyo = {o: oy0 + tip + (-tip if o == ans else tip) for o in (0, 1)}
    A = max(oyo[o] + oho[o] for o in (0, 1)) + (4.4 if winner == "balance" else 0.4)
    fig.set_figheight(A * fs.MM)
    ax.set_xlim(0, W); ax.set_ylim(0, A)
    lo_max = max(abs(n["delta_off_lo"]) for n in shown)
    tops = {}
    for o in (0, 1):
        ow_, oh_, oy_, l_ = owo[o], oho[o], oyo[o], lho[o]
        ox = (half - ow_) / 2 + (0 if o == 0 else half + mid)
        if winner in ("highlight", "glow-quiet") and o == ans:        # the golden glow behind the chosen option
            ax.add_patch(Rectangle((ox - 1.0, oy_ - 1.0), ow_ + 2.0, oh_ + 2.0, facecolor=fs.HIGHLIGHT, lw=0, zorder=1.5))
        box(ax, ox, oy_, ow_, oh_, colour[o], kind, "bottom")
        p = pA if o == 0 else 1 - pA
        top = oy_ + oh_ / 2 + (len(olab[o]) - 1) * l_ / 2
        for r, s_ in enumerate(olab[o]):
            ax.text(ox + 1.2, top - r * l_, s_, va="center", ha="left", zorder=3, fontsize=tsize[o])
        ax.text(ox + ow_ - 1.2, oy_ + oh_ / 2, f"{100 * p:.0f} %", va="center", ha="right", zorder=3, fontsize=tsize[o])
        tops[o] = (ox + ow_ / 2, oy_ + oh_)
        for n in sides[o]:
            cx_, _, yt = centres[n["id"]]
            curve(cx_, yt, ox + ow_ / 2, oy_, 0.4 + 2.2 * abs(n["delta_off_lo"]) / lo_max, fs.tint(colour[o], 0.55))
    if winner == "balance":                           # a thin beam over the two pans, on a small fulcrum midway
        (x1, t1), (x2, t2) = tops[0], tops[1]
        y1, y2 = t1 + 2.2, t2 + 2.2
        for x_, t_, y_ in ((x1, t1, y1), (x2, t2, y2)):
            ax.plot([x_, x_], [t_, y_], color=fs.INK, lw=0.5, solid_capstyle="butt", zorder=2)
        ax.plot([x1, x2], [y1, y2], color=fs.INK, lw=0.8, solid_capstyle="round", zorder=3)
        fx, fy = (x1 + x2) / 2, (y1 + y2) / 2
        ax.add_patch(Polygon([(fx, fy), (fx - 1.1, fy - 1.9), (fx + 1.1, fy - 1.9)], closed=True, facecolor=fs.INK,
                             lw=0, zorder=3))

    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen", choices=list(MODEL) + [f"{m}/object" for m in MODEL])
    ap.add_argument("--id", default="dd38518")                       # the main text's pathway (fig:pathway)
    ap.add_argument("--drop", nargs="*", default=[], help="concepts left out of the drawing (say so in the caption)")
    ap.add_argument("--page", default="preprint", choices=["full", "preprint"], help="the preprint's width or ACL's")
    ap.add_argument("--per-side", type=int, default=None, help="concepts per side (default: 5 full width, 4 preprint)")
    ap.add_argument("--zmin", type=float, default=3.0, help="link a concept to further words where its z >= this")
    ap.add_argument("--max-words", type=int, default=2, help="words linked per concept (its top word always)")
    ap.add_argument("--tint-top", type=int, default=3, help="lighter tint, no line, on each shown concept's top words "
                                                                "(as the website)")
    ap.add_argument("--box", default="fill", choices=BOXES, help="box style of concepts and options")
    ap.add_argument("--winner", default=None, choices=WINNER[1:], help="how the chosen option stands out (key figure)")
    ap.add_argument("--no-points", action="store_true", help="no probability points under the concepts")
    ap.add_argument("--name", default="fig_pathway")
    ap.add_argument("--data", default=str(ROOT / "results" / "fig_pathways_levers.json"),
                    help="figure data (experiments/07_levers/figdata_pathways.py)")
    ap.add_argument("--out", default=str(fs.FIGURES))
    a = ap.parse_args()
    a.per_side = a.per_side or (5 if a.page == "full" else 4)
    g = json.load(open(a.data))[a.model][a.id]
    if a.drop:
        print(f"left out of the drawing: {', '.join(a.drop)}", file=sys.stderr)
    fs.save(draw(g, a.model, a.per_side, a.page, a.zmin, a.max_words, a.drop, a.box, a.tint_top,
                 a.winner, not a.no_points), a.name, a.out)


if __name__ == "__main__":
    main()

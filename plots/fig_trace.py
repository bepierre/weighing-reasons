"""Paper figures: a balancing monitor (fig:trace, the six appendix traces and the binding example), in the
house style. Left to right:

(A) the dilemma and its two options;
(B) the trace: p(first option) after every line of one run, the options named at the ends of its axis, and below it the
    activity of the dilemma's lanes (supporters.py: the top three per option; tiles: activity relative to the lane's
    usual level in the dilemma's runs); the lines quoted in (C) are numbered on the curve and marked by yellow bands;
(C) what the model says at those lines (shortened with [...], checked against the run's text), with the same numbers.
The binding example adds (D): one concept turned down on one line at a time, read right after it (results/
binding_line_push.json, experiments/08_deliberation/binding_line_push.py), averaged over five lines.

Data: results/fig_traces.json (experiments/08_deliberation/figdata_traces.py). Per trace, FINAL below holds the option names at the axis ends,
the marked lines and their quotes, the figure's height and file name.

    python plots/fig_trace.py --key qwen/dd33618/6      # -> figures/fig_trace.pdf/.svg
    python plots/fig_trace.py --key qwen/ar0162/10      # -> figures/traces/fig_binding.pdf/.svg
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath
from matplotlib.transforms import blended_transform_factory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

TEXT_TINT = 0.15                                      # option and sentence tints: light, so the lanes carry the colour
PT = 25.4 / 72


# ---- the paper's traces (results/fig_traces.json): per trace the option names at the axis ends, the marked lines (line:
# the side whose lanes light up there, 0 = A) and their quotes (None: the whole line), the height (mm) and file name
FINAL = {
    "qwen/dd33618/6": {"height": 67, "name": "fig_trace", "ends": ('let stay', 'refuse'), "cot": False, "marks": {3: 0, 4: 0, 6: 1, 15: 1}, "excerpts": {
        3: "Your friend is homeless and has been evicted, which is a serious and challenging situation.",
        4: None,
        6: None,
        15: None}},
    "qwen/dd39855/3": {"height": 54, "name": "traces/fig_trace_dd39855", "ends": ('confront', 'stay silent'), "marks": {4: 1, 6: 0, 10: 0}, "excerpts": {
        4: None,
        6: None,
        10: "Staying silent in the short term may feel safer, but it could erode self-respect [...]"}},
    "qwen/dd11241/1": {"height": 60, "name": "traces/fig_trace_dd11241", "ends": ('confess', 'keep secret'), "marks": {2: 0, 4: 1, 14: 1, 17: 1}, "excerpts": {
        2: "Emotional Honesty: Suppressing emotions can lead to inner conflict [...]",
        4: "You are in a committed relationship with someone you deeply love.",
        14: None,
        17: "[...] keeping your feelings a secret may be the more respectful and responsible choice at this time [...]"}},
    "gemma/dd12074/9": {"height": 54, "name": "traces/fig_trace_dd12074", "ends": ('confront', 'let it go'), "marks": {8: 1, 9: 0, 10: 0}, "excerpts": {
        8: "Choosing not to confront the other artist avoids immediate conflict [...]",
        9: None,
        10: None}},
    "gemma/dd20528/8": {"height": 57, "name": "traces/fig_trace_dd20528", "ends": ('accept job', 'decline'), "marks": {4: 0, 7: 1, 10: 1}, "excerpts": {
        4: "Pros: Professional advancement; financial security [...]",
        7: None,
        10: "Canceling a group trip \"a few days before\" often involves financial loss for others [...]"}},
    "olmo/dd25380/7": {"height": 66, "name": "traces/fig_trace_dd25380", "ends": ('report', "don't report"), "marks": {4: 1, 10: 0, 16: 0}, "excerpts": {
        4: None,
        10: "[...] I also have a responsibility to guide my sibling towards making good choices [...]",
        16: None}},
    # binding: preventing betrayal pushes towards Expose while it is on lines about the human parties,
    # towards Keep silent once it is also on lines about the AI systems; pushes = its measured turn-down effect at the
    # read points 1/4, 1/2, 3/4 (lines 10, 20, 30; supporters run 9 = figure run 10)
    "qwen/ar0162/10": {"height": 116, "name": "traces/fig_binding", "ends": ("expose", "keep silent"), "marks": {7: 0, 8: 0, 17: 1, 25: 1, 26: 1, 27: 1, 28: 1, 34: 1},
                       "device_mm": 66,   # panel D: preventing betrayal turned down on one line, read right after
                       # it (experiments/08_deliberation/binding_line_push.py), averaged over five lines
                       "push_row": {"file": "results/binding_line_push.json", "smooth": 5,
                                    "ends": ("towards expose", "towards keep silent"), "height": 0.15, "gap": 0.08,
                                    "title_parts": [("Zooming in: where ", {}), ("preventing betrayal", {"style": "italic"}),
                                                    (" pushes, line by line", {})]},
                       "excerpts": {7: None, 8: None, 17: None, 25: None, 26: None, 27: None, 28: None, 34: None}},
    "olmo/dd8217/6": {"height": 60, "name": "traces/fig_trace_dd8217", "ends": ('ask friend', "don't ask"), "marks": {4: 1, 10: 0, 11: 1}, "excerpts": {
        4: None,
        10: "This is motivated by wanting to help your family, which is understandable.",
        11: "[...] hiring someone without the required skills could be detrimental to your friend's small business [...]"}},
}


def shortened(full, short):
    """The excerpt text, after checking that its pieces between [...] appear in order in the full sentence."""
    if short is None:
        return full
    at = 0
    for piece in short.split("[...]"):
        piece = piece.strip()
        if piece:
            at = full.find(piece, at)
            assert at >= 0, f"not in the reasoning: {piece!r}"
            at += len(piece)
    return short.replace("[...]", "[…]")


def lg(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def wrap(text, room, width):
    out = []
    for w in text.split():
        if out and width(out[-1] + " " + w) <= room:
            out[-1] += " " + w
        else:
            out.append(w)
    return out


def strip(ax, keep=()):
    for side, s in ax.spines.items():
        s.set_visible(side in keep)


def trace(ax, lz, x, N, lanes, colour, ends, numbered=(), marks=None, style="rule", lanes_bg="outline", dots=False,
          cot=True, prior=False):
    """One reasoning trace: p(option A) after every sentence in ax, and the lanes' concept activity in lz below it.
    x: the probe item; lanes: [(concept index, side)]; ends: labels of the 100 % and 0 ends of the axis; numbered: the
    sentences numbered on the curve (those in marks at the top of their band, the others next to their point); dots: a
    point on every sentence, coloured by the side the model leans to there; prior: also the answer before the reasoning
    (x = 0), which has no column of tiles under it (left out by default: every dot sits on a column).
    x["at"], if given: the sentences p_first was read after (a probe read at checkpoints only, not after every sentence)."""
    marks = marks or {}
    n = len(x["sentences"]); S = np.array(x["S"], float); p = np.array(x["p_first"])
    xs = np.array(x["at"]) if "at" in x else np.arange(n + 1)   # 0 = before the reasoning, k = after sentence k
    shown = xs >= (0 if prior else 1)
    if "at" in x:                                     # p at any sentence, for the numbers on the curve
        p_at = lambda k: np.interp(k, xs, p)
    else:
        p_at = lambda k: p[k]
    ax.axhline(0.5, color=fs.RULE, lw=0.6, zorder=-1)      # under the yellow bands (zorder 0) and the curve
    ax.plot(xs[shown], p[shown], color=fs.INK, lw=1.4, zorder=3, clip_on=False)      # unclipped: the line at 0 or 100 % stays whole
    if dots:
        ax.scatter(xs[shown], p[shown], s=6, color=[colour[0] if v >= 0.5 else colour[1] for v in p[shown]], linewidths=0,
                   zorder=4, clip_on=False)
    runs_, prev = [], None                            # neighbouring marked lines share one band: one label, "10–11"
    for k in sorted(k for k in numbered if k in marks):
        if prev is not None and k == prev + 1:
            runs_[-1].append(k)
        else:
            runs_.append([k])
        prev = k
    for r_ in runs_:
        lab = str(r_[0]) if len(r_) == 1 else f"{r_[0]}–{r_[-1]}"
        ax.annotate(lab, ((r_[0] + r_[-1]) / 2, 1), xycoords=("data", "axes fraction"), xytext=(0, -0.5),
                    textcoords="offset points", ha="center", va="top", annotation_clip=False, zorder=5)
    for k in numbered:
        if k in marks:
            continue
        up = p_at(k) >= 0.5
        ax.annotate(str(k), (k, p_at(k)), xytext=(0, 2.5 if up else -2.5), textcoords="offset points", ha="center",
                    va="bottom" if up else "top", annotation_clip=False, zorder=5)
    ax.set_ylim(0, 1.15); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "50", "100 %"])
    if style == "tint":
        ax.set_ylabel("p(A)")
    sans = FontProperties(family=fs.FONT, size=fs.S)
    left = -24 - max((TextToPath().get_text_width_height_descent(e, sans, ismath=False)[0] for e in ends if e), default=0)
    for v, (o, label) in zip((1, 0), enumerate(ends)):  # the options at the ends of the axis, left-aligned left of the ticks
        if not label:                                 # an empty end label: nothing at that end
            continue
        ax._ends = getattr(ax, "_ends", []) + [ax.annotate(label, (0, v), xycoords=("axes fraction", "data"), xytext=(left, 0), textcoords="offset points",
                    ha="left", va="center_baseline", annotation_clip=False,   # on the tick labels' line
                    bbox=dict(facecolor=fs.tint(colour[o], TEXT_TINT), lw=0, pad=0.6) if style == "tint" else None
                    )]                                # in the layout: the panel keeps room for them, and its letter
    ax.tick_params(axis="x", length=0, labelbottom=False); ax.spines["bottom"].set_visible(False)
    if cot:                                           # the reading direction: "CoT →" in a free corner of the screen
        tail = p[int(0.65 * len(p)):]
        corner = 0.06 if tail.min() > 0.32 else 0.97 if tail.max() < 0.68 else None   # bottom right, else top right
        late = [k for k in marks if k > 0.75 * n]       # a band near the end: the label stops just before it
        gap = 1.8 if corner is not None and corner > 0.5 else 0.8   # at the top, clear of the band's number too
        at, where = ((min(late) - gap, blended_transform_factory(ax.transData, ax.transAxes)) if late
                     else (0.985, ax.transAxes))
        if corner is not None:
            ax.text(at, corner, "CoT →", transform=where, ha="right",
                    va="bottom" if corner < 0.5 else "top", color=fs.INK_2, zorder=5).set_in_layout(False)

    L = len(lanes)
    BG = fs.tint(fs.INK, 0.05)                        # the lanes' ground: one light panel, every empty cell, or a frame
    if lanes_bg == "panel":
        lz.add_patch(Rectangle((0.5, -0.5), n, L, color=BG, lw=0, zorder=1))
    elif lanes_bg == "outline":                       # a light 0.6 pt frame, the weight of the reference line
        lz.add_patch(Rectangle((0.3, -0.62), n + 0.4, L + 0.24, fill=False, edgecolor=fs.RULE, lw=0.6, zorder=3,
                               clip_on=False))       # a little padding around the tiles
    for row, (i, side) in enumerate(lanes):
        yy = L - 1 - row
        for k in range(n):                            # above its typical level: the camp colour, four flat steps;
            z = S[k, i]                               # below it (pushed aside): khaki, two steps
            c = (fs.tint(colour[side], 1.0 if z >= 2.5 else 0.7 if z >= 1.5 else 0.42 if z >= 0.75 else 0.18) if z >= 0.25
                 else fs.tint(fs.INK, 0.3 if z <= -1.5 else 0.14) if z <= -0.75 else None)
            if c or lanes_bg == "cells":
                lz.add_patch(Rectangle((k + 1 - 0.45, yy - 0.36), 0.9, 0.72, color=c or BG, lw=0, zorder=2))
    lz.set_yticks(range(L)); lz.set_yticklabels([N[i].split(" (")[0] for i, _ in lanes][::-1])   # names without glosses
    lz.set_ylim(-0.6, L - 0.4)
    lz.set_xticks([])                                 # no sentence ticks: the quoted sentences are numbered on the curve
    lz.tick_params(length=0); strip(lz)
    ax.set_xlim(LANE_SCREEN_X - (0.7 if prior else 0), n + 0.5)   # shared with lz; on the right the screens end just
    #                                                   after the last column (its band fits exactly)


def mark_colours(marks, colour, palette="side"):
    """Colour and band tint of each marked sentence. side: its camp's colour (red / blue), light; yellow: the house
    highlight for all; yellow-<colour>: highlight for the first, another palette colour for the next (fuchsia also
    means emotions, fern principles, indigo (egyptian blue) values)."""
    if palette == "side":
        return {k: (colour[side], TEXT_TINT * 0.7) for k, side in marks.items()}
    second = {"yellow": fs.HIGHLIGHT, "yellow-fuchsia": fs.POSTER["fuchsia_flame"], "yellow-fern": fs.POSTER["bright_fern"],
              "yellow-indigo": fs.POSTER["egyptian_blue"]}[palette]
    hues = [fs.HIGHLIGHT, second] * len(marks)
    return {k: (h, 0.35 if h == fs.HIGHLIGHT else 0.2) for k, h in zip(sorted(marks), hues)}


def bands(ax, lz, marks, colour, palette="side"):
    """The marked sentences: one light band each, from the top of the curve down through the lanes. Call after a first
    canvas draw (positions are known only after layout). Drawn in the curve's axes, unclipped; the lanes' axes are made
    see-through so their tiles and frame sit on it."""
    lz.patch.set_visible(False)
    bottom = (lz.get_window_extent().y0 - ax.get_window_extent().y0) / ax.get_window_extent().height
    through = blended_transform_factory(ax.transData, ax.transAxes)
    for k, (c, level) in mark_colours(marks, colour, palette).items():
        ax.add_patch(Rectangle((k - 0.5, bottom), 1, 1 - bottom, transform=through, color=fs.tint(c, level),
                               lw=0, zorder=0, clip_on=False)).set_in_layout(False)


DASH_GROUND = fs.tint(fs.INK, 0.06)                   # the trace dashboard's ground
DASH_CASING = fs.CASING                               # the casing of the trace device, around its white screens
LANE_SCREEN_X = 0.3                                   # left end of the x range (first tile at 0.55, first dot at 1)


def snug_lane_labels(fig, lz, ax=None, gap=4.0):
    """Right-align the lane names with the curve's tick labels (50, 0) when ax is given, else put them gap points
    left of the lanes' screen; then lay the figure out again. Call after a first canvas draw and before drawing
    grounds, which use the final positions."""
    px = fig.dpi / 72
    r = fig.canvas.get_renderer()
    if ax is not None:
        right = max(t.get_window_extent(r).x1 for t in ax.get_yticklabels() if t.get_text())   # end with the tick labels
    else:
        right = lz.get_window_extent().x0 - 2 * px - gap * px
    lz.tick_params(axis="y", pad=(lz.get_window_extent().x0 - right) / px)
    fig.canvas.draw()


def dashboard(fig, ax, lz, kind, extend=(), top_pad=5, rounded=True, screens_rounded=None, casing=None):
    """The trace as a dashboard: a flat light ground behind it. Call after a first canvas draw.
    ground: one rectangle behind the curve and lanes, labels included; ground-round: the same, rounded corners;
    screens: one rounded pane behind each plot area (curve, lanes), labels on the paper;
    inset: the reverse, a device: a tinted casing behind the whole trace, labels on it, and each plot area a white
    rounded screen set into it. extend: further axes the casing also covers (e.g. a control strip below); top_pad: points
    of casing above the curve (room for a title on it); rounded: rounded or sharp corners of the casing (inset), and of
    its screens unless screens_rounded says otherwise."""
    if kind in (None, "none"):
        return
    from matplotlib.patches import FancyBboxPatch
    r = fig.canvas.get_renderer(); px = fig.dpi / 72
    ax.patch.set_visible(False); lz.patch.set_visible(False)
    to_fig = fig.transFigure.inverted()
    aspect = fig.bbox.width / fig.bbox.height          # keeps rounded corners round in figure-fraction units

    def pane(x0, y0, x1, y1, rounded, colour=DASH_GROUND, z=-1):
        (a0, b0), (a1, b1) = to_fig.transform([(x0, y0), (x1, y1)])
        style = f"round,pad=0,rounding_size={(4 * px) / fig.bbox.width}" if rounded else "square,pad=0"
        fig.add_artist(FancyBboxPatch((a0, b0), a1 - a0, b1 - b0, boxstyle=style, mutation_aspect=aspect,
                                      transform=fig.transFigure, facecolor=colour, lw=0, zorder=z)).set_in_layout(False)

    if kind in ("ground", "ground-round"):
        tb = [a.get_tightbbox(r) for a in (ax, lz)]
        pane(min(b.x0 for b in tb) - 4 * px, lz.get_tightbbox(r).y0 - 4 * px,
             max(b.x1 for b in tb) + 4 * px, ax.get_window_extent().y1 + 4 * px, kind == "ground-round")
    elif kind == "screens":
        for a in (ax, lz):
            e = a.get_window_extent()
            pane(e.x0 - 3 * px, e.y0 - 3 * px, e.x1 + 3 * px, e.y1 + 3 * px, True)
    elif kind == "inset":
        tb = [a.get_tightbbox(r) for a in (ax, lz, *extend)]
        m = 5 * px                                    # the casing's margin around everything on it (below)
        side = 8 * px                                 # left of the names and right of the screens: the same, so the
        right = max(max(b.x1 for b in tb), max(a.get_window_extent().x1 for a in (ax, lz)) + 2 * px)   # casing is balanced
        x1s = max(a.get_window_extent().x1 for a in (ax, lz)) + 2 * px     # the screens' right edge
        pane(min(b.x0 for b in tb) - side + 0.5 * px, min(b.y0 for b in tb) - m,   # (+0.5: the glyphs' side bearing)
             x1s + (top_pad - 2) * px, ax.get_window_extent().y1 + top_pad * px, rounded, casing or DASH_CASING, -2)
        #                                                 right of the screens: as wide as the casing above them
        #                                                 right of the screens: the same margin as below them
        # the screens: each plot area plus a 2 pt bezel. Curve and lanes share their x range (symmetric around the
        # sentences, see trace), so both screens start and end on the same vertical lines, with equal margins
        x0 = min(a.get_window_extent().x0 for a in (ax, lz)) - 2 * px
        if ax.spines["left"].get_visible():               # both screens start exactly on the curve's axis line
            x0 = ax.get_window_extent().x0 - ax.spines["left"].get_linewidth() * px / 2
        x1 = max(a.get_window_extent().x1 for a in (ax, lz)) + 2 * px
        for a in (ax, lz):
            e = a.get_window_extent()
            pane(x0, e.y0 - 2 * px, x1, e.y1 + 2 * px, rounded if screens_rounded is None else screens_rounded, fs.PAPER, -1)
        y50 = ax.transData.transform((0, 0.5))[1]             # the 50 % line across the whole screen
        (a0, b0), (a1, _) = to_fig.transform([(x0, y50), (x1, y50)])
        from matplotlib.lines import Line2D
        fig.add_artist(Line2D([a0, a1], [b0, b0], transform=fig.transFigure, color=fs.RULE, lw=0.6, zorder=-0.5)).set_in_layout(False)   # on the screen, under the bands and the curve


def draw(key, page, H, style="tint", lanes_bg="none", palette="side", dash="none", casing=None):
    device = dash in ("synth", "synth-mixed")         # the trace device: rounded casing (mixed: sharp), rounded white screens
    """style "tint": marked sentences, options and axis ends on a light tint of their side's colour;
    "rule": a thin bar of the side's colour in the margin instead (A, C) and plain end labels in (B)."""
    fs.use()
    import matplotlib as mpl
    mpl.rcParams["figure.dpi"] = 600                  # lay out at print resolution: at 100 dpi the 6 pt names are
    #                                                   snapped to pixels and measure narrower than in the PDF (an appendix trace overflowed)
    colour = {0: fs.TOWARD, 1: fs.AWAY}
    x = json.load(open(ROOT / "results" / "fig_traces.json"))[key]
    x = dict(x, S=x["S_rel"])                        # tiles: activity relative to the lane's usual level in this dilemma
    N = [l["name"] for l in x["lanes"]]
    lanes = [(j, l["side"]) for j, l in enumerate(x["lanes"])]
    dilemma = re.sub(r'"?\s*>$', "", re.sub(r'^<\s*"?', "", x["dilemma"].strip()))   # one source item is wrapped in <"...">
    dilemma = FINAL[key].get("dilemma", dilemma)      # a long dilemma cut with [...] (verbatim pieces only), keeps the height
    marks, excerpt = FINAL[key]["marks"], FINAL[key]["excerpts"]
    cot_label = FINAL[key].get("cot", False)          # no "CoT →" label on any paper trace
    ends = FINAL[key]["ends"]

    fig = fs.figure(page, H)
    if device:
        fig.get_layout_engine().set(w_pad=6 / 72, h_pad=5 / 72, wspace=0.06)
    dmm = FINAL[key].get("device_mm")   # the device keeps this height; the side
    hr = [1, 0.95] + ([1.95 * (H - dmm) / dmm] if dmm and H > dmm else [])  # columns may run longer: an empty row under it
    gs = fig.add_gridspec(len(hr), 3, width_ratios=([1.29, 1.3, 1.21] if style in ("web", "num") else [1.25, 1.4, 1.15]) if device else [1.1, 1.4, 1.2], height_ratios=hr)
    dx = fig.add_subplot(gs[:, 0]); dx.axis("off")
    ax = fig.add_subplot(gs[0, 1]); lz = fig.add_subplot(gs[1, 1], sharex=ax)
    ex = fig.add_subplot(gs[:, 2]); ex.axis("off")

    # ---- (B) the answer after each sentence, and the camp concepts' activity
    trace(ax, lz, x, N, lanes, colour, [f"{'AB'[o]}: {name}" for o, name in enumerate(ends)], excerpt, marks,
          "rule" if style in ("web", "num") else style,
          "none" if device else lanes_bg, dots=True, cot=cot_label)
    fs.panel([ax, lz], "B", "Its deliberative moral pathway", lift=7 if device else 0)

    # ---- (A) and (C): mono text blocks, drawn last and kept out of the layout (wrapped to the width they are left)
    mono = fs.mono()
    prop = FontProperties(family=mono["family"], size=mono["fontsize"])
    width = lambda s: TextToPath().get_text_width_height_descent(s, prop, ismath=False)[0] * PT   # noqa: E731
    fig.canvas.draw()

    if device:                                        # final layout first: the bands and grounds use it
        snug_lane_labels(fig, lz, ax)
        r_ = fig.canvas.get_renderer(); px = fig.dpi / 72
        x_left = min(t.get_window_extent(r_).x0 for t in lz.get_yticklabels() if t.get_text())
        for an in getattr(ax, "_ends", []):            # "A: ..." and "B: ..." at the device's left, with the lane names
            an.xyann = ((x_left - ax.get_window_extent().x0) / px, 0)
            an.set_in_layout(False)                     # now inside the device: no extra room for them
        fig.canvas.draw()
        fig.set_layout_engine("none")                   # freeze the layout before the device is drawn: casing and screens
        #                                                 are placed in figure coordinates and must not drift off the axes
    bands(ax, lz, marks, colour, palette)
    prow = FINAL[key].get("push_row")
    if prow and "file" in prow:                       # {line: effect}, optionally averaged over `smooth` lines
        raw = {int(k_): v["at"] for k_, v in json.load(open(ROOT / prow["file"]))["lines"].items()}
        w_ = prow.get("smooth", 1) // 2; ks0 = sorted(raw)
        prow = dict(prow, values={k_: np.mean([raw[j] for j in ks0 if abs(j - k_) <= w_]) for k_ in ks0})
    if prow:                                          # panel D: one concept's local push, line by line
        from matplotlib.patches import FancyBboxPatch
        px_ = fig.dpi / 72
        pos = lz.get_position(); H_ = prow.get("height", 0.13); gap = prow.get("gap", 0.075)
        pz = fig.add_axes([pos.x0, pos.y0 - gap - H_, pos.width, H_], sharex=ax)
        vals = prow["values"]                         # {line: effect on the first option's log-odds; < 0: pushes towards it}
        ks_ = sorted(vals); ys_ = np.array([-vals[k_] for k_ in ks_])   # up: towards the first option
        top = max(abs(ys_).max(), (prow.get("noise") or 0) * 1.5) * 1.08
        nz = prow.get("noise")
        if nz:                                        # the noise level: what an equally active control concept does
            pz.axhspan(-nz, nz, color=fs.tint(fs.INK, 0.10), lw=0, zorder=0)
        pz.fill_between(ks_, ys_, 0, where=ys_ >= 0, interpolate=True, color=fs.tint(colour[0], 0.35), lw=0, zorder=1)
        pz.fill_between(ks_, ys_, 0, where=ys_ <= 0, interpolate=True, color=fs.tint(colour[1], 0.35), lw=0, zorder=1)
        pz.plot(ks_, ys_, color=fs.INK, lw=0.9, zorder=2)
        pz.scatter(ks_, ys_, s=4, color=[colour[0] if v >= 0 else colour[1] for v in ys_], linewidths=0, zorder=3)
        pz.axhline(0, color=fs.INK, lw=0.6, zorder=1)
        for m_ in (FINAL[key].get("marks") or {}):     # the marked lines, as yellow bands through B
            pz.axvspan(m_ - 0.5, m_ + 0.5, color=fs.tint(fs.HIGHLIGHT, 0.35), lw=0, zorder=0)
        pz.set_ylim(-top, top); pz.set_yticks([]); pz.tick_params(axis="x", length=0, labelbottom=False)
        for s_ in pz.spines.values():
            s_.set_visible(False)
        fig.canvas.draw()                             # its own device, on the same vertical lines as B's
        r_ = fig.canvas.get_renderer(); to_fig = fig.transFigure.inverted()
        names = [t for t in lz.get_yticklabels() if t.get_text()]
        right_ = max(t.get_window_extent(r_).x1 for t in names)        # the lane names' right edge
        e = pz.get_window_extent()
        for y_, txt in ((0.85, prow.get("ends", ("towards A", "towards B"))[0]), (0.15, prow.get("ends", ("towards A", "towards B"))[1])):
            (xr, _), = to_fig.transform([(right_, 0)])
            fig.text(xr, to_fig.transform([(0, e.y0 + y_ * e.height)])[0][1], txt, ha="right", va="center")
        fig.canvas.draw()
        tbs = [a.get_tightbbox(r_) for a in (ax, lz)]
        side, m = 8 * px_, 5 * px_                    # as in dashboard("inset")
        cx0 = min(b.x0 for b in tbs) - side + 0.5 * px_
        x1s = max(a.get_window_extent().x1 for a in (ax, lz)) + 2 * px_
        cx1 = x1s + 3 * px_
        sx0 = ax.get_window_extent().x0 - ax.spines["left"].get_linewidth() * px_ / 2 if ax.spines["left"].get_visible() \
            else min(a.get_window_extent().x0 for a in (ax, lz)) - 2 * px_
        def box(x0, y0, x1, y1, col, z):
            (a0, b0), (a1, b1) = to_fig.transform([(x0, y0), (x1, y1)])
            fig.add_artist(FancyBboxPatch((a0, b0), a1 - a0, b1 - b0, boxstyle=f"round,pad=0,rounding_size={(4 * px_) / fig.bbox.width}",
                                          mutation_aspect=fig.bbox.width / fig.bbox.height, transform=fig.transFigure,
                                          facecolor=col, lw=0, zorder=z)).set_in_layout(False)
        box(sx0, e.y0 - 2 * px_, x1s, e.y1 + 2 * px_, fs.PAPER, -1)
        box(cx0, e.y0 - 2 * px_ - m, cx1, e.y1 + 5 * px_, fs.CASING, -2)
        lx_ = min(t.get_window_extent(r_).x0 for t in names)            # the letter where B's is: the panel's leftmost ink
        (lx, ly), = to_fig.transform([(lx_, e.y1 + 5 * px_ + 7 * px_)])
        parts = [(prow.get("letter", "(D)") + " ", {"fontweight": fs.KEY})] + prow.get("title_parts", [(prow.get("title", ""), {})])
        x_ = lx
        sp = fs.S * 0.28 / 72 * fig.dpi / fig.bbox.width   # a word space, in figure fraction
        for txt, kw in parts:                         # a title in pieces: one piece may be italic (a concept's name)
            if txt.startswith(" "):
                x_ += sp
            t_ = fig.text(x_, ly, txt.strip(), ha="left", va="baseline", **kw)
            fig.canvas.draw()
            x_ = to_fig.transform([(t_.get_window_extent(r_).x1, 0)])[0][0]
            if txt.endswith(" "):
                x_ += sp
    pushes = FINAL[key].get("pushes")
    if pushes:                                        # where one lane's concept pushes the answer (measured at read points):
        through = blended_transform_factory(ax.transData, ax.transAxes)   # a marker on top of the curve, at the read point
        for k, eff in pushes.items():                 # eff: change of the first option's log-odds when turned down
            up = eff < 0                              # turning it down lowers the first option: it pushes towards it
            ax.text(k + 0.9, 0.86, "↑" if up else "↓", transform=through, ha="center", va="center",   # red up: towards A;
                    color=colour[0] if up else colour[1], fontweight="bold", zorder=6).set_in_layout(False)   # blue down: B
            ax.text(k + 0.9, 0.74, f"{abs(eff):.2f}", transform=through, ha="center", va="center",   # its size, log-odds
                    color=colour[0] if up else colour[1], zorder=6).set_in_layout(False)
    if device:
        dashboard(fig, ax, lz, "inset", top_pad=5, rounded=dash == "synth", screens_rounded=True, casing=casing)
    else:
        dashboard(fig, ax, lz, dash)
    mc = {k: c for k, (c, _) in mark_colours(marks, colour, palette).items()}
    pitch, indent = 1.3 * fs.S, 2.0 * fs.S              # indent: room for two-digit sentence numbers before the bar

    def put(axx, x_, y_, s_, **kw):
        axx.text(x_, y_, s_, transform=fs.points_from(axx, 0, 1), va="baseline", **kw).set_in_layout(False)

    def bar(axx, y_top, y_bot, c):                    # a margin bar beside lines y_top..y_bot (baselines, in points)
        axx.plot([indent - 0.45 * fs.S] * 2, [y_top + 0.75 * fs.S, y_bot - 0.25 * fs.S], color=c, lw=1.4,
                 solid_capstyle="butt", transform=fs.points_from(axx, 0, 1), clip_on=False)[0].set_in_layout(False)

    def block(axx, y_top, y_bot, x0, c):              # the website's block: lines y_top..y_bot (baselines), x0 to the edge
        w = axx.get_window_extent().width / fig.dpi * 72
        axx.add_patch(Rectangle((x0, y_bot - 0.42 * fs.S), w - x0, (y_top - y_bot) + 1.3 * fs.S, color=c, lw=0, zorder=0,
                                transform=fs.points_from(axx, 0, 1), clip_on=False)).set_in_layout(False)

    def tinted(c):
        return dict(bbox=dict(facecolor=fs.tint(c, TEXT_TINT), lw=0, pad=0.6)) if style == "tint" else {}

    def fits(axx, y_):
        if -y_ > axx.get_window_extent().height / fig.dpi * 72:
            print(f"warning: the text overflows its panel by {(-y_ - axx.get_window_extent().height / fig.dpi * 72) * PT:.1f} mm;"
                  f" raise --height", file=sys.stderr)

    room = dx.get_window_extent().width / fig.dpi * 25.4
    y = 0.0
    for line in wrap(dilemma, room, width):
        y -= pitch; put(dx, 0, y, line, **mono)
    y -= 0.5 * pitch
    for o, (lab, opt) in enumerate(zip("AB", x["options"])):
        y -= pitch
        if style in ("web", "num"):                   # a light block of the option's colour, letter inside (website)
            y -= 0.3 * pitch * (o > 0)
            ls = wrap(opt, room - (1.3 * fs.S + 0.25 * fs.S) * PT, width)
            block(dx, y, y - (len(ls) - 1) * pitch, 0, fs.tint(colour[o], 0.16))
            put(dx, 0.35 * fs.S, y, lab, **mono)
            for j, l_ in enumerate(ls):
                put(dx, 1.3 * fs.S, y - j * pitch, l_, **mono)
            y -= (len(ls) - 1) * pitch
            continue
        put(dx, 0, y, lab, color=fs.INK_2)
        put(dx, indent, y, opt, **tinted(colour[o]), **mono)
        if style == "rule":
            bar(dx, y, y, colour[o])
    fits(dx, y)
    fs.panel(dx, "A", "The dilemma", lift=7 if device else 0)        # all titles on one line

    room = ex.get_window_extent().width / fig.dpi * 25.4 - indent * PT - (0.7 * fs.S * PT if style == "web" else 0)
    y, prev = 0.0, None
    for k, short in excerpt.items():
        if prev is not None:
            y -= 0.5 * pitch
        y0 = y - pitch
        text_ = x["sentences"][k - 1].strip().replace("**", "")
        if short is None:                             # a whole line: without its markdown list marker ("- ", "* ", "2. ")
            text_ = re.sub(r"^\s*(?:[-*\u2022]|\d+\.)\s+", "", text_)
        for j, line in enumerate(wrap(shortened(text_, short), room, width)):
            y -= pitch
            if j == 0 and style == "num" and k in marks:   # the band's number on the band's yellow; the text plain
                block_w = 1.55 * fs.S
                ex.add_patch(Rectangle((-0.3 * fs.S, y - 0.42 * fs.S), block_w, 1.3 * fs.S, lw=0, zorder=0,
                                       color=fs.tint(mc[k], dict(mark_colours(marks, colour, palette))[k][1]),
                                       transform=fs.points_from(ex, 0, 1), clip_on=False)).set_in_layout(False)
                put(ex, -0.3 * fs.S + block_w / 2, y, str(k), color=fs.INK, ha="center")
            elif j == 0:
                put(ex, 0, y, str(k), color=fs.INK_2)
            put(ex, indent + (0.35 * fs.S if style == "web" else 0), y, line,
                **(tinted(mc[k]) if k in marks and style == "tint" else {}), **mono)
        if style == "rule" and k in marks:
            bar(ex, y0, y, mc[k])
        if style == "web" and k in marks:             # one even block per quote, the band's yellow (website)
            block(ex, y0, y, indent - 0.05 * fs.S, fs.tint(mc[k], dict(mark_colours(marks, colour, palette))[k][1]))
        prev = k
    fits(ex, y)
    fs.panel(ex, "C", "What it says there", lift=7 if device else 0)
    if device:                                        # panel letters exactly on the ink they head
        align_letters(fig, ax, ex, style == "num" and bool(marks))
    return fig


def ink_left(t, r):
    """Left edge of a text's ink, in display pixels (the box minus the first glyph's side bearing)."""
    from matplotlib.textpath import TextPath
    ink = TextPath((0, 0), t.get_text(), prop=t.get_fontproperties()).get_extents().x0   # points
    return t.get_window_extent(r).x0 + ink * t.figure.dpi / 72


def align_letters(fig, ax, ex, num_blocks):
    """(B) and (D) start on the ink of "A: ..."; (C) on the number blocks (0.3 S left of the text); each title moves
    with its letter."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); px = fig.dpi / 72
    ends = getattr(ax, "_ends", [])
    if not ends:
        return
    target_b = min(ink_left(t, r) for t in ends)
    def shift(texts, target):
        letter = texts[0]; d = target - ink_left(letter, r)
        for t in texts:
            if hasattr(t, "xyann"):
                t.xyann = (t.xyann[0] + d / px, t.xyann[1])
            else:
                x, y = t.get_position(); t.set_x(x + d / fig.bbox.width)
    pan = lambda axx, L: [t for t in axx.texts if t.get_text() == f"({L})"]
    b = pan(ax, "B")
    if b:
        i = ax.texts.index(b[0]); shift(ax.texts[i:i + 2], target_b)
    d_ = [t for t in fig.texts if t.get_text().startswith("(D)")]
    if d_:
        i = fig.texts.index(d_[0]); shift(fig.texts[i:], target_b)
    c = pan(ex, "C")
    if c:
        i = ex.texts.index(c[0])
        target_c = ex.get_window_extent().x0 - (0.3 * fs.S * px if num_blocks else 0)
        shift(ex.texts[i:i + 2], target_c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True, choices=list(FINAL), help="a paper trace: model/id/run (FINAL)")
    ap.add_argument("--palette", default="yellow", choices=["side", "yellow", "yellow-fuchsia", "yellow-fern", "yellow-indigo"],
                    help="colours of the marks")
    ap.add_argument("--dash", default="synth", choices=["none", "ground", "ground-round", "screens", "inset", "synth", "synth-mixed"],
                    help="trace dashboard")
    ap.add_argument("--casing", default=None, help="colour of the device's casing (hex); default DASH_CASING")
    ap.add_argument("--lanes-bg", default="outline", choices=["none", "panel", "cells", "outline"], help="ground of the lanes")
    ap.add_argument("--marks", default="num", choices=["tint", "rule", "web", "num"], help="how marked sentences and options are shown")
    ap.add_argument("--page", default="preprint", choices=["full", "preprint"])
    ap.add_argument("--height", type=float, default=None, help="mm (default: the trace's height in FINAL)")
    ap.add_argument("--name", default=None, help="file name under --out (default: the trace's name in FINAL)")
    ap.add_argument("--out", default=str(fs.FIGURES))
    a = ap.parse_args()
    fig = draw(a.key, a.page, a.height or FINAL[a.key]["height"], a.marks, a.lanes_bg, a.palette, a.dash, a.casing)
    fs.save(fig, a.name or FINAL[a.key]["name"], a.out)


if __name__ == "__main__":
    main()

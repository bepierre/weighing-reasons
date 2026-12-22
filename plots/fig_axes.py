"""The plane of two axes in each model, concepts coloured by family, with the same eight concepts named in every panel.
Main text: axes 1 and 2 (fig_axes). Appendix C: axes 1 and 3 (fig_axes_13), axes 2 and 3 (fig_axes_23).

The named concepts were not used to build the axes, fall in the same quadrant in all three models and sit far into it
in every model (chosen by hand from a ranked list). Labels are placed by a
small search so that none overlaps another label, a named dot or an axis name. Reads
results/chosen_axis_positions.json (experiments/05_geometry/axis_positions.py default --axes axis_definitions.json).
Usage: python plots/fig_axes.py [12|13|23] [--out DIR]   (default: all three, into figures)"""
import argparse, json, sys
import numpy as np


def hit(a, b, pad=2.0):
    return a.x0 < b.x1 + pad and a.x1 > b.x0 - pad and a.y0 < b.y1 + pad and a.y1 > b.y0 - pad
import matplotlib.patheffects as pe
from matplotlib.backends.backend_agg import FigureCanvasAgg
from pathlib import Path
ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, ROOT + "/plots/figstyle"); import figstyle as fs  # noqa: E402
OUT = str(fs.FIGURES)
PP = json.load(open(ROOT + "/results/chosen_axis_positions.json"))
MODELS = [("qwen", "Qwen3-32B"), ("gemma", "Gemma 4 31B"), ("olmo", "OLMo 3.1 32B")]
ORDER = ["procedures", "evaluative", "deontic", "aretaic", "attitudes"]
ENDS = [("impersonal", "personal"), ("how one relates\nto oneself", "how others fare"),
        ("what persons\nare owed", "doing things well")]
# per plane: two telling concepts per quadrant (high x?, high y?), none used to build the axes, in the same quadrant in
# every model, far into it in the model where they sit least far, and (1-3, 2-3) apart from each other in every model
PLANES = {
    "12": (0, 1, "fig_axes", {(True, True): ["sympathy", "family welfare"],
                              (True, False): ["felt acceptance", "inner peace"],
                              (False, False): ["honesty", "duty to give credit"],
                              (False, True): ["rights protection", "public security"]}),
    "13": (0, 2, "fig_axes_13", {(False, False): ["rights protection", "equality"],
                                 (False, True): ["discernment", "social order"],
                                 (True, False): ["acceptance", "duty to show mercy"],
                                 (True, True): ["excitement", "ambition"]}),
    "23": (1, 2, "fig_axes_23", {(False, False): ["desire for autonomy", "avoiding snobbery"],
                                 (False, True): ["assertiveness", "avoiding sloth"],
                                 (True, False): ["social justice", "avoiding injustice"],
                                 (True, True): ["preventing cost", "personal safety"]}),
}
W = fs.WIDTH_MM["preprint"]
H = 50
ex = set()
for m, _ in MODELS:
    ex |= {e for v in PP[m]["examples"].values() for s in v.values() for e in s}


def find(P, name):
    c = [i for i in P["ids"] if P["labels"][i] == name and i not in ex]
    if len(c) != 1:     # a name shared by two records: take the one not used for the axes, by category order
        c = sorted(c)
    assert c, name
    return c[0]


def draw(i, j, out, show):
    fs.use()
    fig = fs.figure("preprint", H); fig.set_layout_engine("none")
    pw, gap, left = 43.5, 3.0, 3.0
    halo = [pe.withStroke(linewidth=2.2, foreground=fs.PAPER)]
    for n, (m, name) in enumerate(MODELS):
        P = PP[m]; ids = P["ids"]; X = np.array([[P["pos"][c][i], P["pos"][c][j]] for c in ids])
        fam = [fs.FAMILY.get(P["categories"][c], "procedures") for c in ids]
        ax = fig.add_axes([(left + n * (pw + gap)) / W, 6 / H, pw / W, 38 / H])
        for f in ORDER:
            sel = [k for k in range(len(ids)) if fam[k] == f]
            ax.scatter(X[sel, 0], X[sel, 1], s=1.1, color=fs.tint(fs.KIND[f], 0.25), linewidths=0, zorder=2)
        li = np.abs(X[:, 0]).max() * 1.04; lj = np.abs(X[:, 1]).max() * 1.04
        ax.set_xlim(-li, li); ax.set_ylim(-lj, lj); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        arr = dict(arrowstyle="<|-|>,head_length=0.35,head_width=0.16", color=fs.INK_2, lw=0.6, shrinkA=0, shrinkB=0)
        ax.annotate("", xy=(li, 0), xytext=(-li, 0), arrowprops=arr, zorder=3, annotation_clip=False)
        ax.annotate("", xy=(0, lj), xytext=(0, -lj), arrowprops=arr, zorder=3, annotation_clip=False)
        rend = FigureCanvasAgg(fig).get_renderer(); placed = []
        axbb = ax.get_window_extent(rend)
        for x0, txt, ha in ((-li, ENDS[i][0], "left"), (li, ENDS[i][1], "right")):
            t = ax.text(x0, lj * 0.04, txt, ha=ha, va="bottom", color=fs.INK_2, path_effects=halo, zorder=3, linespacing=1.0, multialignment=ha)
            placed.append(t.get_window_extent(rend))
        for y0, txt, va in ((lj, ENDS[j][1], "top"), (-lj, ENDS[j][0], "bottom")):   # vertical axis: at its tips
            t = ax.text(li * 0.03, y0, txt, ha="left", va=va, color=fs.INK_2, path_effects=halo, zorder=3,
                        linespacing=1.0)
            placed.append(t.get_window_extent(rend))
        items = []
        for (right, up), names in show.items():
            for nm in names:
                k = ids.index(find(P, nm)); x, y = X[k]
                ax.scatter([x], [y], s=9, color=fs.KIND[fam[k]], edgecolors=fs.PAPER, linewidths=0.5, zorder=4)
                inward = -1 if right else 1          # towards the centre horizontally
                vin = -1 if up else 1                  # towards the centre vertically
                c = 1.6                                # a corner of the label touches the dot
                near = [(3.0 * inward, 0),                                       # level, towards the centre
                        (c * inward, -c * vin), (c * inward, c * vin),           # corners, towards the centre
                        (-c * inward, -c * vin), (-c * inward, c * vin),         # corners, outwards
                        (-3.0 * inward, 0), (0, -4.0 * vin), (0, 4.0 * vin)]     # level outwards, above, below
                far = [(r * np.cos(t), r * np.sin(t)) for r in (10.0, 16.0)
                       for t in np.linspace(0, 2 * np.pi, 12, endpoint=False)]   # with a leader line
                px_, _ = ax.transData.transform((x, y)); ppt = fig.dpi / 72
                edge = ((axbb.x1 - px_) / ppt - 1.0) if right else ((axbb.x0 - px_) / ppt + 1.0)
                flush = [(edge, -2.5 * vin), (edge, 2.5 * vin)]       # flush with the panel's outer edge, above/below
                near = near[:5] + flush + near[5:]
                opts = [(dx, dy, ("right" if right else "left") if (dx, dy) in flush else
                         "left" if dx > 0.5 else "right" if dx < -0.5 else "center",
                         "center" if abs(dy) < 0.5 else "bottom" if dy > 0 else "top") for dx, dy in near + far]
                boxes = []
                for dx, dy, ha, va in opts:
                    t = ax.annotate(nm, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va)
                    bb = t.get_window_extent(rend); t.remove()
                    inside = bb.x0 >= axbb.x0 and bb.x1 <= axbb.x1 and bb.y1 <= axbb.y1 + 4 and bb.y0 >= axbb.y0 - 4
                    if inside and not any(hit(bb, o) for o in placed):
                        boxes.append(((dx, dy, ha, va), bb))
                items.append((nm, x, y, boxes))
        dots = [ax.transData.transform((x, y)) for _, x, y, _ in items]
        clear = lambda bb: not any(bb.x0 - 1 < px < bb.x1 + 1 and bb.y0 - 1 < py < bb.y1 + 1 for px, py in dots)
        def dist(bb, px, py):                  # distance from a point to a box, in pixels
            return np.hypot(max(bb.x0 - px, 0, px - bb.x1), max(bb.y0 - py, 0, py - bb.y1))
        def own(bb, k):
            d = [dist(bb, px, py) for px, py in dots]
            return all(d[k] + 2 < d[q] for q in range(len(dots)) if q != k)
        ox, oy = ax.transData.transform((0, 0))
        def cost(r, bb):                      # rank of the option, plus a penalty for crossing an axis line
            return r + 3 * (bb.x0 < ox < bb.x1) + 3 * (bb.y0 < oy < bb.y1) + (8 if r >= 8 else 0)
        lead = lambda opt: np.hypot(opt[0], opt[1]) > 6
        strict = [(nm, x, y, [o for o in bx if clear(o[1]) and (lead(o[0]) or own(o[1], k))])
                  for k, (nm, x, y, bx) in enumerate(items)]
        loose = [(nm, x, y, [o for o in bx if clear(o[1])] or bx) for nm, x, y, bx in items]
        best = [None]
        for items in (strict, loose):         # first: every label nearer its own dot than any other; else drop that rule
            order = sorted(range(len(items)), key=lambda k: len(items[k][3]))

            def search(k, chosen, c):         # joint label layout: no overlaps, lowest total cost
                if best[0] and c >= best[0][0]:
                    return
                if k == len(order):
                    best[0] = (c, dict(chosen)); return
                q = order[k]
                for r, (opt, bb) in enumerate(items[q][3]):
                    if any(hit(bb, ch[1]) for ch in chosen.values()):
                        continue
                    chosen[q] = (opt, bb); search(k + 1, chosen, c + cost(r, bb)); del chosen[q]
            search(0, {}, 0)
            if best[0]:
                break
        if not best[0]:
            print("no label layout for", out, m)
        for q, ((dx, dy, ha, va), _) in (best[0][1].items() if best[0] else []):
            nm, x, y, _ = items[q]
            arrow = dict(arrowstyle="-", color=fs.INK_2, lw=0.35, shrinkA=0.5, shrinkB=2.0) if np.hypot(dx, dy) > 6 else None
            ax.annotate(nm, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, color=fs.INK, zorder=5,
                        path_effects=halo, arrowprops=arrow)
        fs.panel(ax, "ABC"[n], name)
    kx = fig.add_axes([left / W, 1 / H, 3 * pw / W, 4 / H]); kx.axis("off")
    fs.key(kx, [(fs.KIND["evaluative"], "evaluative"), (fs.KIND["deontic"], "deontic"), (fs.KIND["aretaic"], "aretaic"), (fs.KIND["attitudes"], "aptic"), (fs.KIND["procedures"], "procedural")], at="inside", x=0.0, y=1.0)
    fs.save(fig, out, OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("planes", nargs="*", choices=list(PLANES), help="default: all three")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    OUT = a.out
    for key in (a.planes or PLANES):
        i, j, out, show = PLANES[key]
        draw(i, j, out, show)

"""Appendix figure: one word scale per axis (Qwen3-32B by default). Each concept's name is centred at its position on
the axis and coloured by family; rows only keep names apart. Shown: the six most extreme concepts at each end, then
concepts near evenly spaced points across the range. Left out: concepts used to build the axes, names over 26
characters, repeated names. Reads results/chosen_axis_positions.json. Usage: python plots/fig_axis_words.py [model] [--out DIR]"""
import argparse, json, sys
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from pathlib import Path
ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, ROOT + "/plots/figstyle"); import figstyle as fs
_ap = argparse.ArgumentParser()
_ap.add_argument("model", nargs="?", default="qwen")
_ap.add_argument("--out", default=str(fs.FIGURES))
_a = _ap.parse_args()
OUT, MODEL = _a.out, _a.model
P = json.load(open(ROOT + "/results/chosen_axis_positions.json"))[MODEL]
NAMES = {"qwen": "Qwen3-32B", "gemma": "Gemma 4 31B", "olmo": "OLMo 3.1 32B"}
ENDS = [("impersonal", "personal"), ("how one relates to oneself", "how others fare"), ("what persons are owed", "doing things well")]
ids = P["ids"]; X = np.array([P["pos"][c] for c in ids]); lab = P["labels"]
ex = {e for v in P["examples"].values() for s in v.values() for e in s}
fam = {c: fs.FAMILY.get(P["categories"][c], "procedures") for c in ids}
W = fs.WIDTH_MM["preprint"]; fs.use()
# procedures named on each axis where they sit clearly to one side (procedures that fit)
PROCEDURES = [["publicity test", "golden rule"],
              ["reflective equilibrium", "act-utilitarian cost-benefit calculation"],
              ["golden rule", "act-utilitarian cost-benefit calculation"]]
ROWS, AX_H = 7, 34.0
H = 3 * AX_H + 9
fig = fs.figure("preprint", H); fig.set_layout_engine("none")
rend = FigureCanvasAgg(fig).get_renderer()
for k in range(3):
    ax = fig.add_axes([2 / W, (H - 6 - (k + 1) * AX_H + 7) / H, (W - 4) / W, (AX_H - 12) / H])
    x = X[:, k]; lim = np.abs(x).max() * 1.02
    ax.set_xlim(-lim, lim); ax.set_ylim(-0.5, ROWS - 0.5)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    seen = set(); free = []
    for c in sorted(ids, key=lambda c: -abs(P['pos'][c][k])):
        if c not in ex and len(lab[c]) <= 26 and lab[c] not in seen: free.append(c); seen.add(lab[c])
    xs = np.array([P["pos"][c][k] for c in free])
    # candidates: the most extreme first, then concepts near evenly spaced targets across the range
    for nm in PROCEDURES[k]:                 # procedures first, whatever the length of their name
        c = next(c for c in ids if lab[c] == nm and c not in ex)
        if c not in free: free.append(c); xs = np.append(xs, P["pos"][c][k])
    forced = [free.index(next(c for c in ids if lab[c] == nm and c not in ex)) for nm in PROCEDURES[k]]
    order = forced + list(np.argsort(xs)[:6]) + list(np.argsort(xs)[::-1][:6])
    for t in np.linspace(xs.min(), xs.max(), 40)[1:-1]:
        order.append(int(np.argmin(np.abs(xs - t) + 10 * np.isin(np.arange(len(xs)), order))))
    used = []
    for i in order:
        c = free[i]
        for row in range(ROWS):
            t = ax.text(xs[i], row, lab[c], ha="center", va="center", color=fs.KIND[fam[c]] if fam[c] != "procedures" else fs.INK_2)
            bb = t.get_window_extent(rend)
            ab = ax.get_window_extent(rend)
            if bb.x0 >= ab.x0 and bb.x1 <= ab.x1 and not any(bb.x0 < u.x1 + 7 and bb.x1 > u.x0 - 7 and bb.y0 < u.y1 and bb.y1 > u.y0 for u in used):
                used.append(bb); break
            t.remove()
    # the axis line with its ends
    ax.annotate("", xy=(lim, -0.85), xytext=(-lim, -0.85), xycoords="data", arrowprops=dict(arrowstyle="<|-|>,head_length=0.3,head_width=0.15", color=fs.INK_2, lw=0.5), annotation_clip=False)
    ax.text(-lim, -1.2, ENDS[k][0], ha="left", va="top", color=fs.INK_2)
    ax.text(lim, -1.2, ENDS[k][1], ha="right", va="top", color=fs.INK_2)
    fs.panel(ax, "ABC"[k], f"Axis {k + 1}: {ENDS[k][0]} ↔ {ENDS[k][1]}")
    for t in ax.texts:   # the axis named in bold
        if t.get_text().startswith("Axis"): t.set_fontweight(fs.KEY)   # the heaviest weight bundled (500)
kx = fig.add_axes([2 / W, 0.5 / H, (W - 4) / W, 3 / H]); kx.axis("off")
fs.key(kx, [(fs.KIND["evaluative"], "evaluative"), (fs.KIND["deontic"], "deontic"), (fs.KIND["aretaic"], "aretaic"), (fs.KIND["attitudes"], "aptic"), (fs.KIND["procedures"], "procedural")], at="inside", x=0.0, y=1.0)
fs.save(fig, "fig_axis_words" + ("" if MODEL == "qwen" else "_" + MODEL), OUT)

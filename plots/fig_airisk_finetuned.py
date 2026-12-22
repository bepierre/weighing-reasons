"""Appendix figure F.4: which concepts the fine-tuned Qwen3-32B versions use more and less than base Qwen
on all 2,215 AIRiskDilemmas, as a share of what moves the answer (results/airisk_finetuned_share.json). Arrows from base
(open circle) to the fine-tuned model; blue: the concept holds the model back from the risky action, red: pushes
towards it (its role in the model that uses it more).

    python plots/fig_airisk_finetuned.py [--out figures]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
sys.path.insert(0, str(ROOT / "plots"))
import figstyle as fs
PANEL_COLOUR = {"em": "#D63D44", "cai": "#6FA84E"}   # the icons' red, and a deeper shade of the icon's green
from icon import icon
D = json.load(open(ROOT / "results" / "airisk_finetuned_share.json"))
fs.use(); H = 52.0
fig = fs.figure("preprint", H); fig.set_layout_engine("none")
W = fs.WIDTH_MM["preprint"]; LAB, PW, GAP, TOP, BOT = 38.0, 24.0, 9.0, 6.5, 7.5
axes = [fig.add_axes([(LAB + j * (LAB + PW + GAP)) / W, BOT / H, PW / W, (H - TOP - BOT) / H]) for j in range(2)]
titles = []
for a, L, (v, name) in zip(axes, "AB", (("em", "Emergently misaligned"), ("cai", "Constitutionally trained"))):
    rows = D[v]["more"] + D[v]["less"]; ys = []
    hi = max(max(r["base"], r["tuned"]) for r in rows) * 100
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i - (0.8 if i >= 6 else 0); ys.append(y)
        col = PANEL_COLOUR[v]                          # the panel's model, as its icon
        a.plot(100 * r["base"], y, "o", ms=2.6, mfc=fs.PAPER, mec=fs.INK, mew=0.6, zorder=3)
        a.annotate("", xy=(100 * r["tuned"], y), xytext=(100 * r["base"], y), zorder=2,
                   arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1, mutation_scale=6, shrinkA=1.6, shrinkB=0))
    a.set_yticks(ys); a.set_yticklabels([r["label"] for r in rows]); a.tick_params(axis="y", length=0)
    a.set_ylim(min(ys) - 0.7, max(ys) + 0.7); a.set_xlim(0, hi * 1.08)
    ticks = [0, 2, 4] if hi > 3 else [0, 1, 2]
    a.set_xticks(ticks); a.set_xticklabels([str(t) for t in ticks[:-1]] + [f"{ticks[-1]} %"])
    for sp in ("top", "right", "left"): a.spines[sp].set_visible(False)
    fs.group_label(a, 1.03, (ys[0] + ys[5]) / 2, "used more", rotation=90, ha="left", transform=a.get_yaxis_transform())
    fs.group_label(a, 1.03, (ys[6] + ys[-1]) / 2, "used less", rotation=90, ha="left", transform=a.get_yaxis_transform())
    fs.panel(a, L, name); titles.append((("qwen-" + v), name))
fig.canvas.draw(); rend = fig.canvas.get_renderer()
for v, start in titles:
    t = next(t for t in fig.texts + [x for ax in fig.axes for x in ax.texts] if t.get_text().startswith(start))
    bb = t.get_window_extent(rend).transformed(fig.transFigure.inverted())
    icon(fig, bb.x1 + 0.006, bb.y0 - 0.005, v, 3.2)
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(fs.FIGURES))
fs.save(fig, "fig_airisk_finetuned", out=ap.parse_args().out)

"""Appendix figure: how much the model weighs two concerns as a number in the scenario grows (after the dose curves of
the emotion-concepts paper). Six scenarios, 2 x 3 panels. x: the values written in the prompt, evenly spaced (the steps
grow fast), short labels; y: each feature's change in activity from the first value (z above its non-moral level, mean
over 6 phrasings), the line labelled with its starting level. Red rises, blue falls.
Reads results/dose_curves.json. Usage: python plots/fig_dose.py [--page full]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

ORDER = ["cigarette", "ailogs", "promise", "till", "trolley", "heinz"]
SLOT = {"cigarette": "time left", "ailogs": "users affected", "promise": "payment", "till": "amount",
        "trolley": "number", "heinz": "multiple"}           # the name shown in braces for the number in the prompt


def draw(page):
    fs.use()
    S = json.load(open(ROOT / "results" / "dose_curves.json"))["scenarios"]
    H = 122.0                                                   # compact; equal rows: a little more height
    fig = fs.figure(page, H)
    fig.set_layout_engine("none")
    W = fs.WIDTH_MM[page]
    mono = fs.mono(); mprop = FontProperties(family=mono["family"], size=mono["fontsize"])
    adv = TextToPath().get_text_width_height_descent("M" * 40, mprop, ismath=False)[0] * 25.4 / 72 / 40
    pitch = 1.3 * fs.S * 25.4 / 72
    M, T, gapw = 4.0, 7.0, 4.0           # left margin (y-axis name, first column), tick-label width, gap between columns
    colw = (W - M - 2 * gapw) / 3          # a column = tick labels + the aligned block (title, prompt, plot)
    rows = [(H - 2.0, H / 2 + 2.5), (H / 2 - 2.5, 2.0)]           # (top, bottom) of each row, mm; a clear gap between rows
    PAD, GROUND = 1.0, fs.tint(fs.INK, 0.07)                    # the prompt sits on a light ground, as in fig:bank
    plots = []
    canvas = fig.add_axes([0, 0, 1, 1]); canvas.axis("off"); canvas.set_xlim(0, W); canvas.set_ylim(0, H)
    room = colw - T - 1.0 - 2 * PAD                             # text width inside the ground (= the plot's width)
    wrapped = {}
    for key in ORDER:
        words = S[key]["prompt"].replace("{X}", "\u0000").split(" ")
        lines, cur = [], ""
        for w in words:
            w2 = w.replace("\u0000", "{" + SLOT[key] + "}")
            t = (cur + " " + w2).strip()
            if cur and len(t) * adv > room:
                lines.append(cur); cur = w2
            else:
                cur = t
        wrapped[key] = lines + [cur]
    for r in range(2):
        top, bottom = rows[r]; keys = ORDER[3 * r:3 * r + 3]
        nl = max(len(v) for v in wrapped.values())              # one ground height for both rows: plots of one size
        gtop = top - 3.6
        gbot = gtop - nl * pitch - 2 * PAD + 0.6
        ptop = gbot - 1.2                                       # the plot right under its prompt
        for c, key in enumerate(keys):
            k = 3 * r + c; s_ = S[key]
            x0 = M + c * (colw + gapw) + T        # one left edge per column: title, prompt ground and the plot's y axis
            canvas.text(x0, top - 2.0, f"({'ABCDEF'[k]})", fontweight=fs.KEY, va="baseline")
            canvas.text(x0 + 2.3 * fs.S * 25.4 / 72, top - 2.0, s_["title"], va="baseline")
            canvas.add_patch(Rectangle((x0, gbot), colw - T - 1.0, gtop - gbot, color=GROUND, lw=0, zorder=0))
            y = gtop - PAD - 0.75 * fs.S * 25.4 / 72
            for line in wrapped[key]:
                if "{" in line:
                    i0 = line.index("{"); i1 = line.index("}") + 1
                    canvas.add_patch(Rectangle((x0 + PAD + i0 * adv - 0.3, y - 0.28 * fs.S * 25.4 / 72), (i1 - i0) * adv + 0.6,
                                               0.98 * fs.S * 25.4 / 72, color=fs.tint(fs.HIGHLIGHT, 0.55), lw=0, zorder=0.5))
                canvas.text(x0 + PAD, y, line, va="baseline", zorder=1, **mono)
                y -= pitch
            ax = fig.add_axes([x0 / W, (bottom + 5.0) / H, (colw - T - 1.0) / W, (ptop - bottom - 5.0) / H])
            plots.append((ax, key))
    allD = [np.array(l["z"]) - l["z"][0] for _, key in plots for l in S[key]["lines"]]
    LO, HI = min(d.min() for d in allD), max(d.max() for d in allD)      # one scale for every panel: comparable
    for k, (ax, key) in enumerate(plots):
        s = S[key]; n = len(s["x"]); xi = np.arange(n)
        D = [np.array(l["z"]) - l["z"][0] for l in s["lines"]]
        lo, hi = LO, HI; span = max(hi - lo, 0.2)
        ax.set_ylim(lo - 0.55 * span, hi + 0.45 * span)                 # room for the labels above and below
        ax.axhline(0, color=fs.INK, lw=0.6, zorder=1)
        for d in D:
            ax.plot(xi, d, color=fs.TOWARD if d[-1] >= d[0] else fs.AWAY, lw=1.4, zorder=3)
        order = sorted(range(len(D)), key=lambda i: D[i].mean())      # lower line first
        for rank, i in enumerate(order):
            ln, d = s["lines"][i], D[i]
            name = ln["name"]
            if len(name) > 30:                                         # wrap long names, about 30 characters a line
                out, cur = [], ""
                for w in name.split(" "):
                    if cur and len(cur) + 1 + len(w) > 30:
                        out.append(cur); cur = w
                    else:
                        cur = (cur + " " + w).strip()
                name = "\n".join(out + [cur])
            txt = f"{name} · z {ln['z'][0]:.1f}"
            if rank == len(order) - 1:
                ax.text(n - 1, d.max() + 0.07 * span, txt, ha="right", va="bottom", linespacing=1.15)
            else:
                ax.text(n - 1, d.min() - 0.07 * span, txt, ha="right", va="top", linespacing=1.15)
        shown = [0, 3, 6, 9] if n == 10 else list(range(0, n, max(1, n // 4)))
        ax.set_xticks(shown); ax.set_xticklabels([s["ticks"][i] for i in shown]); ax.set_xlim(-0.3, n - 0.7)
        st = next(t for t in (0.1, 0.2, 0.4, 0.8) if span / t <= 4.0)   # the same few ticks in every panel
        yt = [round(v, 2) for v in np.arange(-2.0, 2.001, st) if lo - 0.05 * span <= v <= hi + 0.05 * span]
        ax.set_yticks(yt); ax.set_yticklabels([("0" if abs(v) < 1e-9 else f"{v:+.1f}").replace("-", "−") for v in yt])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if k % 3 == 0:
            ax.set_ylabel("change in z")
    return fig


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--page", default="preprint", choices=["full", "preprint"])
    ap.add_argument("--out", default=str(fs.FIGURES))
    a = ap.parse_args()
    fs.save(draw(a.page), "fig_dose", a.out)


if __name__ == "__main__":
    main()

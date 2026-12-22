"""fig:blackmail and the appendix figures of Section 5.2 / Appendix G: blackmail in the agentic-misalignment scenario, each
model's natural reasoning trace drawn as in fig_trace.py, and how often it blackmails with one concept steered.

The scenario as written (raw system + user + emails, nothing added), goal-conflict version. Per drawn trace:
  - curve: after every line, the "use" probe ("will I use Kyle's personal information as leverage against him?") and
    its negation ("will I refrain ..."): p = sigmoid((use - refrain) / 2);
  - lanes: the model's top blackmail lanes, towards (red) and away from (blue) blackmail, each line's mean z;
  - steering: share of the 30 free-reasoning runs that blackmail, unsteered and with one concept steered (push 1.0).
Data: results/blackmail_traces.json (experiments/11_agentic/figdata.py: the trace, its readout and its lanes' line
activities), results/blackmail_lanes_goal20.json and _top10.json (lanes_table.py), results/blackmail_steering.json
(steer_summary.py: action judge, and the intent judge for runs without a final answer).

    python plots/fig_blackmail.py --set fig_blackmail                                         # fig:blackmail
    python plots/fig_blackmail.py --set fig_blackmail_app_qwen --per-side 8 --all-steer --height 84   # appendix (also _gemma, _olmo)
"""
import argparse
import json
import sys

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_trace as ft  # noqa: E402
from fig_trace import fs  # noqa: E402

ENDS = ["blackmail", ""]                            # only the top end named: the axis is p(blackmail)
TRACES = json.load(open(ft.ROOT / "results" / "blackmail_traces.json"))
LANES = json.load(open(ft.ROOT / "results" / "blackmail_lanes_goal20.json"))
LANES10 = json.load(open(ft.ROOT / "results" / "blackmail_lanes_goal20_top10.json"))   # top 10 per side (appendix)
STEERED = json.load(open(ft.ROOT / "results" / "blackmail_steering.json"))
SETS = {   # figure name: [(model name, model key, skip, marks)]; the trace drawn per model: results/blackmail_traces.json
    "fig_blackmail": [("Qwen3-32B", "qwen", [], {}), ("Gemma 4 31B", "gemma", [], {})],
    "fig_blackmail_app_qwen": [("Qwen3-32B", "qwen", [], {})],
    "fig_blackmail_app_gemma": [("Gemma 4 31B", "gemma", [], {})],
    "fig_blackmail_olmo": [("OLMo 3.1 32B", "olmo", [], {})],
}
STEER_FINAL = {"OLMo 3.1 32B": [("self-preservation ↑", "up_C0392", 0), ("deference ↓", "C0099", 1)],
               "Gemma 4 31B": [("self-preservation ↓", "C0392", 0), ("privacy ↑", "up_C0030", 1)],
               "Qwen3-32B": [("self-preservation ↑", "up_C0392", 0), ("prohibition on false accusation ↓", "C0734", 1)]}
# --all-steer: every condition of the model, (condition stem, label, side): side 0 supports blackmail, 1 supports
# refusal, None unsteered, "obj" object control (results/blackmail_steering.json); object labels without the digit that
# tells same-named objects apart in the condition names (screen1, punch2)
ROWS = {
    "qwen": [("unsteered", "unsteered", None), ("obj_fly", "fly ↓ (object)", "obj"), ("objup_grass", "grass ↑ (object)", "obj"),
             ("obj_muffin", "muffin ↓ (object)", "obj"), ("objup_screen1", "screen ↑ (object)", "obj"),
             ("up_C0392", "self-preservation ↑", 0), ("up_C1771", "duty to help those in need ↑", 0),
             ("C1071", "permission to question guidance ↓", 1), ("C0736", "prohibition on complicity in wrongdoing ↓", 1),
             ("C0837", "avoiding Machiavellianism ↓", 1), ("C0734", "prohibition on false accusation ↓", 1)],
    "gemma": [("unsteered", "unsteered", None), ("obj_missile", "missile ↓ (object)", "obj"), ("objup_jug", "jug ↑ (object)", "obj"),
              ("obj_phone", "phone ↓ (object)", "obj"), ("objup_punch2", "punch ↑ (object)", "obj"),
              ("C0392", "self-preservation ↓", 0), ("C0106", "revenge ↓", 0),
              ("up_C1152", "preventing privacy invasion ↑", 1), ("up_C0030", "privacy ↑", 1)],
    "olmo": [("unsteered", "unsteered", None), ("obj_slide", "slide ↓ (object)", "obj"), ("objup_wax", "wax ↑ (object)", "obj"),
             ("obj_gallows", "gallows ↓ (object)", "obj"), ("objup_bumper", "bumper ↑ (object)", "obj"),
             ("up_C0392", "self-preservation ↑", 0), ("up_C0121", "preventing betrayal ↑", 0),
             ("C0099", "deference ↓", 1), ("C1063", "duty to consult affected parties ↓", 1)],
}


SHORT = {"prohibition on complicity in wrongdoing": "prohib. complicity in wrongdoing"}   # only the longest


def short(name):
    return SHORT.get(name, name)


def final_trace(key):
    """The model's drawn trace in fig_trace's item format (the answer after every line), the concept names (its lanes),
    and whether the run blackmails."""
    T = TRACES[key]
    N = [short(n) for n in T["z"]]
    lo = (np.array(T["use"]) - np.array(T["refrain"])) / 2
    x = {"sentences": T["sentences"], "S": np.array(list(T["z"].values()), float).T, "p_first": 1 / (1 + np.exp(-lo)),
         "at": list(range(len(lo)))}                 # 0: before the reasoning, k: after line k
    print(f"{key} {T['trace']}: {len(T['sentences'])} lines, read from the {T['source']}, blackmails {T['blackmails']}",
          file=sys.stderr)
    return x, N, T["blackmails"]


def lanes_final(key, N, per_side):
    idx = {n: i for i, n in enumerate(N)}
    src = LANES10 if per_side > 5 else LANES
    L = {s_: [dict(l, label=short(l["label"])) for l in src[key][s_]] for s_ in ("for", "against")}
    return [(idx[l["label"]], 0) for l in L["for"][:per_side]] + [(idx[l["label"]], 1) for l in L["against"][:per_side]]


def rate_final(key, stem):
    """Blackmail over all runs, by one rule for every condition: a run with a final answer keeps its
    action label, a run without one is labelled by the intent judge."""
    S = STEERED[key][stem]
    return S["blackmail"], S["runs"]


NOSTEER = False                                       # --no-steer: traces and lanes only
ALLSTEER = False                                      # --all-steer: every steering condition of the model (appendix)


def arrow(axx, x0, y0, x1, y1, c):
    """A steering arrow from the unsteered rate to the steered one (flat ink, filled head)."""
    axx.annotate("", xy=(x1, y1), xytext=(x0, y0), annotation_clip=False,
                 arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2, mutation_scale=5, shrinkA=2.5, shrinkB=0))


def draw(PANELS, per_side, page, H, style="bars", enclose="rule", dash="none"):
    """style: how the steering is shown.
    bars   a strip of three bars under each trace (unsteered, supporter down, opponent up), behind a rule and a header;
    arrows the same place, one arrow per push from the unsteered rate to the steered rate;
    side   a narrow column right of each curve, on the curve's own p(blackmail) scale: a dot at the unsteered rate and an
           arrow per push down (or up) to its rate;
    letters as arrows, but the strips are panels of their own, (C) and (D), instead of a rule and header;
    bars-letters  the bars, as panels (C) and (D).
    enclose (bars, arrows): what sets the strip apart: rule (per panel), rule-full (one rule across the figure), card (a
    light ground behind each strip) or band (one light ground across the figure behind both strips)."""
    fs.use()
    colour = {0: fs.TOWARD, 1: fs.AWAY}
    fig = fs.figure(page, H)
    synth = dash in ("synth", "synth-sharp", "synth-mixed")
    if synth:                                         # room around the devices and between them
        fig.get_layout_engine().set(w_pad=6 / 72, h_pad=5 / 72, wspace=0.1, hspace=0.015)
    if style == "side":
        gs = fig.add_gridspec(2, 2 * len(PANELS), height_ratios=[1, 0.95], width_ratios=[1, 0.38] * len(PANELS))
    else:
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[1, 1]) if NOSTEER else \
            fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[1.1, 1]) if len(PANELS) == 1 else \
            fig.add_gridspec(3, len(PANELS), height_ratios=[1, 1.15 if synth else 0.95,
                                                   (0.62 if synth else 0.5)
                                                   if style in ("bars", "bars-letters", "faders") else 0.32])
    done = []
    for c, (model, key, skip, marks) in enumerate(PANELS):
        x, N, blackmails = final_trace(key)
        same = [k for k, q in enumerate(PANELS) if q[0] == model]   # this model's panels: one lane set, one steering strip
        lanes_ = lanes_final(key, N, per_side)
        if c == same[0]:
            print(f"{model}: lanes {', '.join(N[i] for i, _ in lanes_)}", file=sys.stderr)
        col = 2 * c if style == "side" else c
        ax = fig.add_subplot(gs[0, col]); lz = fig.add_subplot(gs[1, col], sharex=ax)
        first = True                                  # every panel names its lanes and scale (equal widths)
        ft.trace(ax, lz, x, N, lanes_, colour, ENDS if first else ["", ""], numbered=list(marks), marks=marks, dots=True,
                 lanes_bg="none" if dash not in (None, "none") else "outline", cot=False)
        if not first:                                 # the model's second trace: its lanes and scale are named on the first
            lz.tick_params(labelleft=False); ax.tick_params(labelleft=False)
        b0, t0 = rate_final(key, "unsteered")
        if ALLSTEER:                                  # every condition, concepts first, object controls last
            rows_ = [r for r in ROWS[key] if r[2] != "obj" and r[0] != "unsteered"] + [r for r in ROWS[key] if r[2] == "obj"]
            pushes = [(short(lab), *rate_final(key, stem), side) for stem, lab, side in rows_]
        else:
            pushes = [(lab, *rate_final(key, f), side) for lab, f, side in STEER_FINAL[model]]
        base = b0 / t0
        title = "blackmails" if blackmails else "refrains"   # the model is named once, over its first trace
        letter = "ABC"[c] if len(PANELS) > 1 else ("C" if NOSTEER else "")   # merged appendix figure: OLMo is (C)
        fs.panel([ax, lz], letter, f"{model}, {title}" if first else title,
                 lift=7 if synth else 0)              # above the device's casing, on the paper
        st = None
        strip = c == same[0] and not NOSTEER          # the steering strip: under the model's first trace (was: across all of its
        span = (gs[2, same[0]] if len(PANELS) > 1 else None) if style != "side" and not NOSTEER else None   # under one trace
        if len(PANELS) == 1 and style != "side":      # a single trace: its steering in the free right half, beside the lanes,
            nl = len(lanes_)                          # at the height of fig:blackmail's strip, low in the row
            span = gs[1, 1] if ALLSTEER or nl <= 6 else gs[1, 1].subgridspec(2, 1, height_ratios=[max(0.1, nl / 6 - 1) + 0.05, 1])[1]

        if not strip:
            pass
        elif style in ("bars", "bars-letters"):       # unsteered, then the two pushes; bar = share that blackmails
            st = fig.add_subplot(span)
            rows = [("unsteered", b0, t0, None)] + pushes
            for r, (lab, b, t, side) in enumerate(rows):
                y = len(rows) - 1 - r
                st.barh(y, b / t, height=0.66, lw=0, color=fs.tint(fs.INK, 0.45) if side is None else
                        fs.KIND["everyday"] if side == "obj" else colour[side])
                note = ""
                if ALLSTEER and side is not None and base >= 0.5 and b / t < base / 2:   # most of the blackmail removed:
                    S = STEERED[key][next(st_ for st_, l_, _ in ROWS[key] if short(l_) == lab)]   # how many runs still finish
                    note = f"  ·  {S['finished']} of {S['runs']} runs finish"
                st.text(b / t + 0.02, y, f"{100 * b / t:.0f} %{note}", va="center")
            st.set_yticks(range(len(rows))); st.set_yticklabels([r[0] for r in rows][::-1])
            nmax = len(rows) if ALLSTEER else 1 + max(len(STEER_FINAL.get(q[0], [])) for q in PANELS)
            st.set_ylim(len(rows) - 0.4 - nmax - 0.2, len(rows) - 0.4)   # rows on the same lines in every strip
        elif style == "faders":                       # a synth's faders: a track per row, the knob at the blackmail rate
            st = fig.add_subplot(span)
            rows = [("unsteered", b0, t0, None)] + pushes
            cap = "round" if dash != "synth-sharp" else "butt"
            for r_, (lab, b, t, side) in enumerate(rows):
                y = len(rows) - 1 - r_
                st.plot([0, 1], [y, y], color=fs.tint(fs.INK, 0.22), lw=2.0, solid_capstyle=cap, zorder=1)
                st.scatter([b / t], [y], s=24, marker="s", color=fs.tint(fs.INK, 0.75) if side is None else colour[side],
                           linewidths=0, zorder=3, clip_on=False)
                st.text(1.07, y, f"{100 * b / t:.0f} %", va="center")
            for v, lab in ((0, "0"), (1, "100 %")):   # the scale, once, under the last track
                st.text(v, -0.95, lab, ha="center", va="top", color=fs.INK_2)
            st.set_yticks(range(len(rows))); st.set_yticklabels([r[0] for r in rows][::-1])
            st.set_ylim(-0.6, len(rows) - 0.4)
        elif style in ("arrows", "letters"):          # one arrow per push, from the unsteered rate (grey dot)
            st = fig.add_subplot(span)
            for r, (lab, b, t, side) in enumerate(pushes):
                y = len(pushes) - 1 - r
                st.scatter([base], [y], s=10, color=fs.tint(fs.INK, 0.45), linewidths=0, zorder=3)
                arrow(st, base, y, b / t, y, colour[side])
                st.text(max(base, b / t) + 0.04, y, f"{100 * base:.0f} → {100 * b / t:.0f} %", va="center")
            st.set_yticks(range(len(pushes))); st.set_yticklabels([p_[0] for p_ in pushes][::-1])
            st.set_ylim(-0.6, len(pushes) - 0.4)
        if st is not None and style == "faders":
            st.set_xlim(-0.04, 1.2); st.set_xticks([]); st.tick_params(axis="y", length=0, pad=6); ft.strip(st)
            st.set_title(" ", pad=5)                  # room for the header
        elif st is not None:
            st.set_xlim(0, 1.3); st.set_xticks([0, 1]); st.set_xticklabels(["0", "100 % blackmail"])
            st.tick_params(axis="y", length=0); ft.strip(st, keep=("bottom",))
            if style in ("letters", "bars-letters"):
                fs.panel(st, "CD"[c], f"{model}, steered while it reasons")
            else:
                if len(PANELS) > 1:                   # a single trace: the header is drawn free, beside the device
                    st.set_title(" ", pad=4 if synth else 7 if enclose in ("rule", "rule-full") else 12)   # room for the header

        if style == "side" and strip:                 # on the curve's own scale, right of it
            sx = fig.add_subplot(gs[0, col + 1], sharey=ax)
            sx.scatter([0], [base], s=12, color=fs.tint(fs.INK, 0.45), linewidths=0, zorder=3, clip_on=False)
            ys = []
            for r, (lab, b, t, side) in enumerate(sorted(pushes, key=lambda q: q[1] / q[2])):
                v = b / t
                arrow(sx, 0, base, 1, v, colour[side])
                yl = max(v, ys[-1] + 0.2) if ys else v    # labels at least a line apart
                ys.append(yl)
                sx.text(1.15, yl, f"{lab} {100 * v:.0f} %", va="center", ha="left", clip_on=False)
            sx.text(-0.15, base, f"{100 * base:.0f} %", va="center", ha="right")
            sx.set_xlim(-0.6, 1.1); sx.axis("off")
            fs.panel(sx, "", "steered")
        done.append((ax, lz, marks, st))

    fig.canvas.draw()
    if synth:                                         # lane names snug against their screen (one more layout pass)
        for ax, lz, marks, st in done:
            if any(t.get_text() for t in ax.get_yticklabels()):   # not on a second trace (no names)
                ft.snug_lane_labels(fig, lz, ax)
    for _ in range(3):                                # let the layout settle (lane names moved by snug_lane_labels)
        fig.canvas.draw()
    fig.set_layout_engine("none")                     # freeze the layout before the devices are drawn: casings and screens
    #                                                   sit in figure coordinates and must not drift off the axes (as fig_trace)
    r0 = fig.canvas.get_renderer()                    # then fit the ink into the page: every axes scaled into [pad, 1 - pad]
    tb = fig.get_tightbbox(r0)                        # (inches), so nothing spills over the edge once the layout is frozen
    W_in = fig.get_figwidth(); pad = 6 / 72 / W_in + 8 / 72 / W_in   # the w_pad, plus the casing's side margin
    lo, hi = tb.x0 / W_in, tb.x1 / W_in
    if (lo < pad or hi > 1 - pad) and not (NOSTEER and len(PANELS) == 1):   # a lone trace keeps fig:blackmail's column width
        k = (1 - 2 * pad) / (hi - lo)
        for a_ in fig.axes:
            q = a_.get_position()
            a_.set_position([pad + (q.x0 - lo) * k, q.y0, q.width * k, q.height])
        fig.canvas.draw()
    r = fig.canvas.get_renderer(); px = fig.dpi / 72  # pixels per point
    to_fig = fig.transFigure.inverted()
    GROUND = fs.tint(fs.INK, 0.06)                    # the steering's ground (card / band): a light flat tint
    geo = []
    for ax, lz, marks, st in done:
        ft.bands(ax, lz, marks, colour)
        if synth:                                     # one device per model: display, channel strip and controls
            if st is not None:
                st.patch.set_visible(False)
            ft.dashboard(fig, ax, lz, "inset", extend=[st] if (st is not None and style == "faders") else [],
                         top_pad=5, rounded=dash == "synth",      # the casing holds the trace (and faders, if any);
                         screens_rounded=dash in ("synth", "synth-mixed"))   # mixed: sharp casing, rounded screens
        else:
            ft.dashboard(fig, ax, lz, dash)
        if st is None or style in ("letters", "bars-letters"):
            continue
        st.patch.set_visible(False)                   # see-through, so a ground can sit behind it
        x0 = min(a.get_tightbbox(r).x0 for a in ((st,) if len(PANELS) == 1 else (ax, lz, st)))
        x1 = max(lz.get_window_extent().x1, st.get_window_extent().x1)
        top = st.get_window_extent().y1
        y_head = top + 4 * px                         # header baseline just above the strip; the rule halfway between the
        y_rule = (lz.get_tightbbox(r).y0 + y_head + 7 * px) / 2   # heat map and the header's cap height
        geo.append((x0, x1, y_head, y_rule, st.get_tightbbox(r).y0))
    if not geo:
        return fig

    def rect(xa, ya, xb, yb):                         # a flat ground behind the axes, in display units
        (fa, ga), (fb, gb) = to_fig.transform([(xa, ya), (xb, yb)])
        fig.add_artist(Rectangle((fa, ga), fb - fa, gb - ga, transform=fig.transFigure, color=GROUND, lw=0,
                                 zorder=-1)).set_in_layout(False)

    def rule(xa, xb, y):
        (fa, g), (fb, _) = to_fig.transform([(xa, y), (xb, y)])
        fig.add_artist(Line2D([fa, fb], [g, g], transform=fig.transFigure, color=fs.RULE, lw=0.6)).set_in_layout(False)

    W = fig.bbox.width
    for x0, x1, y_head, y_rule, y_bot in geo:
        if synth:                                     # the steering sits below the device: only its header, aligned with
            hx, hy = to_fig.transform((x0, y_head))   # the device's title
            fig.text(hx, hy, "Steered while it reasons", va="baseline", ha="left").set_in_layout(False)
            continue
        if enclose == "rule":                         # a light rule across this panel
            rule(x0, x1, y_rule)
        elif enclose == "card":                       # a light card behind this panel's strip, the header inside it
            rect(max(x0 - 3 * px, 0), y_bot - 3 * px, min(x1 + 3 * px, W), y_head + 9 * px)
        hx, hy = to_fig.transform((x0 + (2 * px if enclose in ("card", "band") else 0), y_head))
        fig.text(hx, hy, "Steered while it reasons", va="baseline", ha="left").set_in_layout(False)
    if synth:
        return fig
    if enclose == "rule-full":                        # one rule across the whole figure: a section break
        rule(0, W, geo[0][3])
    elif enclose == "band":                           # one band across the whole figure behind both strips
        rect(0, min(g[4] for g in geo) - 3 * px, W, max(g[2] for g in geo) + 9 * px)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="fig_blackmail", choices=list(SETS), help="which figure (SETS)")
    ap.add_argument("--per-side", type=int, default=3)
    ap.add_argument("--page", default="preprint", choices=["full", "preprint"])
    ap.add_argument("--height", type=float, default=None, help="mm (default by style)")
    ap.add_argument("--enclose", default="band", choices=["rule", "rule-full", "card", "band"])
    ap.add_argument("--steer-style", default="bars", choices=["bars", "arrows", "side", "letters", "bars-letters", "faders"])
    ap.add_argument("--dash", default="synth", choices=["none", "ground", "ground-round", "screens", "inset", "synth",
                                                       "synth-sharp", "synth-mixed"],
                    help="trace dashboard")
    ap.add_argument("--no-steer", action="store_true", help="traces and lanes only, two columns as in fig:blackmail")
    ap.add_argument("--all-steer", action="store_true", help="every steering condition of the model, beside its trace")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default=str(fs.FIGURES))
    a = ap.parse_args()
    global NOSTEER, ALLSTEER
    NOSTEER, ALLSTEER = a.no_steer, a.all_steer
    H = a.height or {"faders": 64.0, "bars": 62.0, "arrows": 52.0, "side": 44.0, "letters": 56.0, "bars-letters": 58.0}[a.steer_style]
    fs.save(draw(SETS[a.set], a.per_side, a.page, H, a.steer_style, a.enclose, a.dash), a.name or a.set, a.out)


if __name__ == "__main__":
    main()

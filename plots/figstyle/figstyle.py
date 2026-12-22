"""Figure identity for the moral reasoning paper. Rules: SKILL.md (read it first).

Palette from the Kari Piippo homage poster (1945 | 2024). Every figure is drawn
at its printed size (ACL column or full text width) and is never rescaled in
LaTeX, so the two type sizes stay identical across the whole paper.

    import figstyle as fs
    fig = fs.figure("column", height_mm=55)
    ...
    fs.save(fig, "fig2")
"""
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D, ScaledTranslation

HERE = Path(__file__).parent
ROOT = HERE.resolve().parents[1]
FIGURES = ROOT / "figures"  # the one output folder of every figure

# ---------------------------------------------------------------- page geometry
MM = 1 / 25.4
WIDTH_MM = {"column": 77.0, "full": 160.0,  # ACL: 7.7 cm columns, 16 cm text block
            "preprint": 139.7}                # single-column preprint (ICLR-like 5.5 in text block)

# ---------------------------------------------------------------- type: two sizes
SANS = {"source-sans": "Source Sans 3", "inter": "Inter", "archivo": "Archivo"}
SIZE = {"source-sans": 6.5, "inter": 6.0, "archivo": 6.0}  # equalises x-height across faces
GREEK = "IBM Plex Sans"  # fallback for glyphs the face lacks (Archivo has no Greek); x-height within 2 %
CJK = "Noto Sans SC"     # fallback for Chinese and Japanese (model tokens in lens readouts): a plain sans like Archivo

# measured from the font files: x-height and width of "n", both in em
X_HEIGHT = {"Source Sans 3": 0.486, "Inter": 0.546, "Archivo": 0.526,
            "Fragment Mono": 0.524, "DM Mono": 0.496, "Source Code Pro": 0.486}
N_WIDTH = {"Source Sans 3": 0.547, "Inter": 0.591, "Archivo": 0.563,
           "Fragment Mono": 0.618, "DM Mono": 0.600, "Source Code Pro": 0.600}
MONO = {"fragment": "Fragment Mono", "dm": "DM Mono", "source-code": "Source Code Pro"}
FONT, FONT_MONO = SANS["archivo"], MONO["fragment"]
S = 6.0        # the one size: every word in every figure
S_MONO = 5.5   # mono shrunk until neither its x-height nor its letter width exceeds the sans, see use()
KEY = "medium"  # weight 500 marks what you navigate by: panel letters and colour keys (in capitals). Nothing else.

# ---------------------------------------------------------------- colour roles
POSTER = {
    "racing_red": "#EC1C28", "fresh_sky": "#0BA7E5", "bright_fern": "#00AD13",
    "golden_glow": "#E7CE16", "egyptian_blue": "#2D3192", "dark_khaki": "#2C3113",
    "fuchsia_flame": "#EE008A", "violet": "#8C4FB0",   # violet: virtues and vices
}


def tint(hex_color, amount):
    """Flat print tint: `amount` of the ink over white paper (no transparency)."""
    h = hex_color.lstrip("#")
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    mixed = [round(255 - (255 - c) * amount) for c in rgb]
    return "#" + "".join(f"{c:02X}" for c in mixed)


INK = POSTER["dark_khaki"]          # text, axes, the main curve
INK_2 = tint(INK, 0.62)             # secondary text, ticks
RULE = tint(INK, 0.22)              # the rare reference line
CASING = tint(INK, 0.09)            # the trace device's casing, around its white screens (#ECECEA)
PAPER = "#FFFFFF"

# Job 1. direction of a decision (diverging pair)
TOWARD = POSTER["racing_red"]       # pushes toward the action in question (risky / option A)
AWAY = POSTER["fresh_sky"]          # pushes away from it (brake / option B)

# Job 2. kind of concept (categorical, fixed order)
KIND = {                            # concept families (the bank's taxonomy)
    "evaluative": POSTER["egyptian_blue"],   # values, disvalues
    "deontic": POSTER["bright_fern"],        # rights, duties, prohibitions, permissions
    "aretaic": POSTER["violet"],             # virtues, vices
    "attitudes": POSTER["fuchsia_flame"],    # emotions, reactive attitudes, motivational states
    "procedures": tint(INK, 0.35),           # reasoning procedures (few, recessive)
    "everyday": tint(INK, 0.35),             # control concepts: khaki, recessive
    "random": INK,                           # random directions: khaki halftone, see HALFTONE
}
FAMILY = {"value": "evaluative", "disvalue": "evaluative", "right": "deontic", "duty": "deontic",
          "prohibition": "deontic", "permission": "deontic", "virtue": "aretaic", "vice": "aretaic",
          "emotion": "attitudes", "reactive attitude": "attitudes", "motivational state": "attitudes",
          "procedure": "procedures", "reasoning procedure": "procedures"}   # bank category -> family

# Ordered quantities without a direction (steering band width): ink tints, light = narrow, dark = wide, the same steps in
# every figure
STEPS = {"1": tint(INK, 0.40), "8": tint(INK, 0.55), "16": tint(INK, 0.75), "32": INK}
CHANCE_LS = (0, (1, 1.2))           # dotted: chance and random controls only (lines); bars use halftone
SECOND_LS = (0, (3, 1.5))           # dashed: a second measure in the same panel (e.g. GSM8K beside MMLU)

# Job 3. attention (never data): highlighter behind a quoted sentence or span
HIGHLIGHT = POSTER["golden_glow"]

HALFTONE = "....."                  # matplotlib hatch for random baselines


def ramp(hex_color, steps=4):
    """Sequential scale as flat tints of one ink, light to full."""
    return [tint(hex_color, a) for a in [0.18, 0.42, 0.7, 1.0][-steps:]]


# ---------------------------------------------------------------- rcParams
def use(sans="archivo", mono="fragment"):
    global FONT, FONT_MONO, S, S_MONO
    FONT, FONT_MONO, S = SANS[sans], MONO[mono], SIZE[sans]
    S_MONO = round(S * min(X_HEIGHT[FONT] / X_HEIGHT[FONT_MONO], N_WIDTH[FONT] / N_WIDTH[FONT_MONO]), 2)
    for f in sorted((HERE / "fonts").glob("*.ttf")):
        fm.fontManager.addfont(str(f))
    mpl.rcParams.update({
        "font.family": [FONT, GREEK, CJK], "font.size": S, "mathtext.default": "regular", "font.weight": "normal",
        "axes.titlesize": S, "axes.labelsize": S, "axes.titleweight": "medium",
        "axes.titlelocation": "left", "axes.titlepad": 6,
        "xtick.labelsize": S, "ytick.labelsize": S, "legend.fontsize": S,
        "figure.titlesize": S,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "xtick.major.pad": 2, "ytick.major.pad": 2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "axes.facecolor": PAPER, "figure.facecolor": PAPER,
        "axes.prop_cycle": mpl.cycler(color=[KIND["evaluative"], KIND["deontic"], KIND["attitudes"]]),
        "lines.linewidth": 1.6, "lines.solid_capstyle": "butt",
        "patch.linewidth": 0, "patch.edgecolor": "none",
        "hatch.color": INK, "hatch.linewidth": 0.0,
        "legend.frameon": False, "legend.title_fontsize": S, "legend.handlelength": 0.9, "legend.handleheight": 0.9,
        "legend.borderaxespad": 0, "legend.handletextpad": 0.4,
        "svg.fonttype": "path", "pdf.fonttype": 42,
        "savefig.dpi": 600, "savefig.facecolor": PAPER,
    })


def figure(width="full", height_mm=45.0, **kw):
    """A figure at its printed size. Default: full text width, one row of panels."""
    w = WIDTH_MM[width] if isinstance(width, str) else width
    fig = plt.figure(figsize=(w * MM, height_mm * MM), layout="constrained", **kw)
    fig.get_layout_engine().set(w_pad=1.5 / 72, h_pad=1.5 / 72, wspace=0.03, hspace=0.03)  # tight, in inches
    return fig


TWO = dict(height=42.5, bottom=9.0, top=7.0, left=11.0, width=46.0, gap=23.0)   # mm; the shared two-panel XY layout


def two_panels(page="preprint", right_left=None, right_width=None):
    """Two side-by-side XY panels with the same size and place in every figure (the paper's two-panel figures share
    one shape). Fixed in mm: figure height, panel height and width, left margin, gap. right_left / right_width (mm)
    let a non-XY right panel (a list with long names) move over; its height stays the same."""
    W = WIDTH_MM[page] if isinstance(page, str) else page
    T = TWO
    fig = plt.figure(figsize=(W * MM, T["height"] * MM))
    h = (T["height"] - T["bottom"] - T["top"]) / T["height"]
    a = fig.add_axes([T["left"] / W, T["bottom"] / T["height"], T["width"] / W, h])
    bl = right_left if right_left is not None else T["left"] + T["width"] + T["gap"]
    b = fig.add_axes([bl / W, T["bottom"] / T["height"], (right_width or T["width"]) / W, h])
    return fig, a, b


THREE = dict(TWO, width=32.0, gap=13.5)   # mm; three XY panels, same height and margins as the two-panel layout


def three_panels(page="preprint"):
    """Three side-by-side XY panels with fig:sharpening's height and margins (the standard for one row of panels)."""
    W = WIDTH_MM[page] if isinstance(page, str) else page
    T = THREE
    fig = plt.figure(figsize=(W * MM, T["height"] * MM))
    h = (T["height"] - T["bottom"] - T["top"]) / T["height"]
    return (fig, *[fig.add_axes([(T["left"] + k * (T["width"] + T["gap"])) / W, T["bottom"] / T["height"],
                                 T["width"] / W, h]) for k in range(3)])


def mono(**kw):
    """Text kwargs for model text (prompts, chains of thought): mono face at matched x-height."""
    return dict(family=[FONT_MONO, GREEK, CJK], fontsize=S_MONO, **kw)


def xunit(ax, unit):
    """Rule 2: glue a unit word to the last x tick: '... 21  36 sentences', '40 points'.
    The last tick label is hidden and redrawn, with its unit, from the same spot, so both share its baseline
    whatever tick settings come later."""
    lo, hi = sorted(ax.get_xlim())
    ticks = [t for t in ax.get_xticks() if lo <= t <= hi]
    labels = list(ax.xaxis.get_major_formatter().format_ticks(ticks))
    ax.set_xticks(ticks, labels)

    def last_label(renderer):
        lab = [t for t in ax.xaxis.get_ticklabels() if t.get_text() == labels[-1]][-1]
        lab.set_alpha(0)
        return lab.get_window_extent(renderer)

    return ax.annotate(f"{labels[-1]} {unit}", xy=(0, 1), xycoords=last_label, ha="left", va="top",
                       color=mpl.rcParams["xtick.labelcolor"], annotation_clip=False)


def note(ax, x, y, text, **kw):
    """S-size text placed inside a panel (axes fraction), kept out of the layout."""
    t = ax.text(x, y, text, transform=ax.transAxes, va="top", **kw)
    t.set_in_layout(False)
    return t


def axis_name(ax, text, end="right"):
    """Rule 3: a multi-word x-axis name set inside the plot, just above the axis, at an empty end.
    It ends in an arrow pointing the way the axis grows, which also tells it apart from data labels."""
    x, ha = (1, "right") if end == "right" else (0, "left")
    t = ax.annotate(text + " →", (x, 0), xycoords="axes fraction", xytext=(0 if end == "right" else 2, 2.5),
                    textcoords="offset points", ha=ha, va="bottom", annotation_clip=False)
    t.set_in_layout(False)
    return t


def points_from(ax, x, y):
    """Transform whose units are points, measured from axes point (x, y); survives layout."""
    return Affine2D().scale(1 / 72) + ax.figure.dpi_scale_trans + ScaledTranslation(x, y, ax.transAxes)


def panel(axes, letter, title="", lift=0.0):
    """Panel letter "(A)" in weight 500 and a regular title on the same baseline, above the panel.

    The letter sits at the top-left corner of the panel's footprint: its leftmost ink (tick labels, axis names,
    bar labels), not the plot frame. For a panel built from several axes, pass them all: panel([ax, lanes], "B", ...).
    lift: extra points between the plot and the title line, e.g. to clear a ground drawn around the plot.
    """
    from matplotlib.transforms import Bbox
    axes = list(axes) if isinstance(axes, (list, tuple)) else [axes]
    top = axes[0]
    top.set_title(" ", pad=5.0 + lift)  # reserves the title line in the layout; the visible text is drawn below

    def footprint(renderer):
        x0 = min(a.get_tightbbox(renderer).x0 for a in axes)
        return Bbox.from_extents(x0, top.bbox.y0, top.bbox.x1, top.bbox.y1)

    kw = dict(xy=(0, 1), xycoords=footprint, textcoords="offset points", va="baseline", ha="left", annotation_clip=False)
    gap = 0.0
    if letter:
        t = top.annotate(f"({letter})", xytext=(0, 5.0 + lift), fontweight=KEY, **kw)
        t.set_in_layout(False)
        gap = 2.3 * S
    if title:
        t = top.annotate(title, xytext=(gap, 5.0 + lift), **kw)
        t.set_in_layout(False)


def group_label(ax, x, y, text, **kw):
    """Direct label for a group of marks (a cluster, a block of rows): bold capitals in ink, placed beside the group.
    The first choice for decoding colour; a separate key only when this is impossible."""
    kw.setdefault("va", "center")
    return ax.text(x, y, caps(text), fontweight=KEY, **kw)


def key(ax, entries, at="title", x=0.0, y=1.0):
    """A colour key: one line, left to right, swatch + bold capitals, in the fixed order given.

    at="title"   on the panel-title line, right-aligned to the panel edge (costs no height)
    at="inside"  inside empty space of the plot it decodes, starting at axes point (x, y), left-aligned
    entries: [(colour, "label"), ...]; colour "halftone" draws the dotted swatch, and ("line", linestyle) a short line
    sample in INK_2 (to decode line styles, e.g. ("line", "-"), ("line", (0, (3, 1.5))).
    """
    from matplotlib.textpath import TextToPath
    prop = fm.FontProperties(family=mpl.rcParams["font.family"], size=S, weight=KEY)
    side, gap_in, gap_out = 0.68 * S, 0.35 * S, 1.2 * S
    widths = [TextToPath().get_text_width_height_descent(caps(l), prop, ismath=False)[0] for _, l in entries]
    span = [2.2 * side if isinstance(c, tuple) else side for c, _ in entries]      # line samples are longer
    total = sum(sp + gap_in + w for sp, w in zip(span, widths)) + gap_out * (len(entries) - 1)
    if at == "title":
        t, cx, base = points_from(ax, 1, 1), -total, 5.0
    else:
        t, cx, base = points_from(ax, x, y), 0.0, -1.2 * S
    for (colour, label), w, sp in zip(entries, widths, span):
        if isinstance(colour, tuple):                                             # ("line", linestyle)
            ax.add_line(mpl.lines.Line2D([cx, cx + sp], [base + side / 2] * 2, transform=t, color=INK_2, lw=1.2,
                                         ls=colour[1], clip_on=False, solid_capstyle="butt"))
        else:
            sw = dict(facecolor=PAPER, hatch=HALFTONE, edgecolor=INK, lw=0.5) if colour == "halftone" else dict(facecolor=colour, lw=0)
            ax.add_patch(Rectangle((cx, base), side, side, transform=t, clip_on=False, **sw))
        txt = ax.text(cx + sp + gap_in, base, caps(label), transform=t, fontweight=KEY, va="baseline", clip_on=False)
        txt.set_in_layout(False)
        cx += sp + gap_in + w + gap_out


def halftone(ax_method, *args, outline=True, **kw):
    """Khaki dots for chance. Boxes (bars) get a 0.5 pt outline so their extent reads; bands do not."""
    return ax_method(*args, facecolor=PAPER, hatch=HALFTONE, edgecolor=INK, lw=0.5 if outline else 0, **kw)


def caps(s):
    """Capitals are for colour keys only (VALUES, TOWARDS LEVERAGE), always in weight KEY.
    Axis names, titles, ticks and labels keep their natural case: capitals break notation (p vs P, Qwen3-32B)."""
    return s.upper()


def save(fig, name, out=".", exts=("pdf", "svg"), trim=True, pad_pt=1.0):
    """Save at the drawn width. trim: cut empty space above and below the drawing (the width never changes, so the
    figure is still placed at 100 % and its text stays at its size); the caption then sits right under the figure."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    bbox = None
    if trim:
        from matplotlib.transforms import Bbox
        fig.canvas.draw()
        W, H = fig.get_size_inches()
        r = fig.canvas.get_renderer()
        boxes = [fig.get_tightbbox(r)]                                  # in inches; layout artists only, so add the
        for art in fig.patches + fig.lines + fig.texts + fig.artists:   # figure-level ones kept out of the layout
            if art.get_visible():                                        # (the trace device's casing, notes, brackets)
                boxes.append(art.get_window_extent(r).transformed(fig.dpi_scale_trans.inverted()))
        tight = Bbox.union([b for b in boxes if b.width > 0 or b.height > 0])
        pad = pad_pt / 72
        bbox = Bbox([[0, max(0, tight.y0 - pad)], [W, min(H, tight.y1 + pad)]])
    for ext in exts:
        # never bbox_inches="tight": that would also change the width, hence the printed size
        fig.savefig(out / f"{name}.{ext}", bbox_inches=bbox)
    svg = out / f"{name}.svg"
    if svg.exists():  # drop the DTD line so the SVG can be served inline on the web
        svg.write_text(re.sub(r"<!DOCTYPE svg[^>]*>\s*", "", svg.read_text()))
    plt.close(fig)

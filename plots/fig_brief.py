"""Appendix figure: the brief every bank-building agent received, simplified from bank/methodology.md ("Agent brief").
House style as the other prompts: Fragment Mono via fs.mono() on a light ground, the section names in the sans.
    python plots/fig_brief.py [--page full]     -> figures/fig_brief.pdf/.svg
"""
import argparse
import sys
from pathlib import Path

from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

PT = 25.4 / 72
BRIEF = [
    ("Task", "We are building a bank of normative concepts: moral, prudential, epistemic, aesthetic and social reasons. "
             "You are given one source. Go through what it lists and decide, item by item, how it enters the bank. "
             "The categories: {category definitions}."),
    ("Source", "{document}. What we are after: {scope}. If the list is short enough, read it item by item; otherwise "
               "start from what you know and confirm it against the table of contents, summaries and the text."),
    ("Decisions", "For each item: attach it to a concept already in the bank (same meaning and same category), as a new "
                  "source entry; add a new concept, in the category it really belongs to, whatever the source calls it; "
                  "or skip it if it is too niche to be a reason on its own or depends on accepting a religious doctrine."),
    ("Naming", "Short, general, modern nouns; rights and requirements named as such (right to ..., duty to ..., "
               "prohibition on ...). The same word can name different concepts in different categories, such as honesty "
               "as a value and as a virtue: give each its own entry when its role differs."),
    ("Flags", "Only add; never rename, move, merge or delete a concept. If you think one should change, or you are "
              "unsure of a decision, raise a flag with concrete options for the reviewer."),
    ("Output", "The edited bank, the skipped items with reasons, and the flags."),
]


def draw(page):
    fs.use()
    W = fs.WIDTH_MM[page]
    mono = fs.mono()
    adv = TextToPath().get_text_width_height_descent("M" * 40, FontProperties(family=mono["family"], size=mono["fontsize"]),
                                                     ismath=False)[0] * PT / 40
    pitch = 1.3 * fs.S * PT
    lab_w, pad = 16.0, 1.6                                      # section-name column (mm), padding of the ground
    room = W - lab_w - 2 * pad
    blocks = []
    for name, text in BRIEF:
        lines, cur = [], ""
        for w in text.split(" "):
            t = (cur + " " + w).strip()
            if cur and len(t) * adv > room:
                lines.append(cur); cur = w
            else:
                cur = t
        blocks.append((name, lines + [cur]))
    gap = 0.9 * pitch
    H = 2 * pad + sum(len(l) for _, l in blocks) * pitch + (len(blocks) - 1) * gap + 0.6
    fig = fs.figure(page, H)
    fig.set_layout_engine("none")
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.add_patch(Rectangle((0, 0), W, H, color=fs.tint(fs.INK, 0.07), lw=0, zorder=0))
    y = H - pad - 0.75 * fs.S * PT
    for name, lines in blocks:
        ax.text(pad, y, name, va="baseline", fontweight=fs.KEY)
        for line in lines:
            ax.text(pad + lab_w, y, line, va="baseline", **mono)
            y -= pitch
        y -= gap
    return fig


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--page", default="preprint", choices=["full", "preprint"])
    ap.add_argument("--out", default=str(fs.FIGURES))
    a = ap.parse_args()
    fs.save(draw(a.page), "fig_brief", a.out)


if __name__ == "__main__":
    main()

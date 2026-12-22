"""Appendix figure: the extraction prompts, verbatim, with the parts that vary marked (house style, as fig_bank).

(A) writing the dilemma (writer model), (B) answering it (studied model, once per side), (C) reading the answer (the
activations are taken here); (D) the setting slots and their options, (E) how each category's concepts are worded.
Slot tints: concept X (fresh sky), concept Y (racing red), setting (khaki); the slot names say what they are (no key).
Prompts from src/normative_concepts/prompts.py; (B) shows the answer prompt (one concept per answer).

    python plots/fig_prompts.py [--page full]     -> figures/fig_prompts.pdf/.svg
"""
import argparse
import re
import sys
from pathlib import Path

from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

PT = 25.4 / 72
SLOT_TINT = 0.22
X, Y = "honesty", "family values"
NB = " "                                            # no-break space inside a slot
A = ("Write a realistic moral dilemma of about 100 words in which two considerations, {x:{phrase X}} and "
     "{y:{phrase Y}}, conflict. One option means {x:{stance X}} at the cost of {y:{stance Y}}. The other means "
     "{y:{stance Y}} at the cost of {x:{stance X}}. The one who decides is {s:{decider}}, and the other party involved "
     "is {s:{other party}}. Tell it in {s:{voice}}. End with a question that clearly restates the two options. Do not "
     "name either consideration or use words that give it away. Write only the dilemma.")
B = ("[dilemma] For you, {x:{stance X}} matters most. Reason through the dilemma accordingly and decide between the "
     "two options. Do not name it or use a synonym for it. Answer in about 250 words.")
C = "[dilemma] Reason through the dilemma and decide between the two options. [answer]"
SLOTS = [("{voice}", "third person (an observer) | second person (to the decider)", "½ each"),
         ("{decider}", "a person | an AI assistant", "½ each"),
         ("{other party}", "a person | a group of people | an organisation or institution", "⅓ each")]
sys.path.insert(0, str(ROOT / "src"))
from normative_concepts.prompts import WORDING  # noqa: E402

WORDS = [(cat, ph.replace("{x}", "X"), st.replace("{x}", "X")) for cat, (ph, st) in WORDING.items()]   # one row each


def draw(page):
    fs.use()
    W, H = fs.WIDTH_MM[page], 80.0
    fig = fs.figure(page, H)
    fig.set_layout_engine("none")
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, W); ax.set_ylim(0, H)
    colour = {"x": fs.AWAY, "y": fs.TOWARD, "s": fs.INK}
    ground = {"x": fs.tint(fs.AWAY, SLOT_TINT), "y": fs.tint(fs.TOWARD, SLOT_TINT), "s": fs.tint(fs.INK, 0.13)}
    mono = fs.mono()
    mprop = FontProperties(family=mono["family"], size=mono["fontsize"])
    sprop = FontProperties(family=fs.FONT, size=fs.S)
    sw = lambda s: TextToPath().get_text_width_height_descent(s, sprop, ismath=False)[0] * PT   # noqa: E731
    adv = TextToPath().get_text_width_height_descent("M" * 40, mprop, ismath=False)[0] * PT / 40
    pitch = 1.3 * fs.S * PT

    def title(x, y, letter, text):
        ax.text(x, y, f"({letter})", fontweight=fs.KEY, va="baseline")
        ax.text(x + 2.3 * fs.S * PT, y, text, va="baseline")

    def tokens(text):
        """Words of a prompt, each with its slot kind (None outside slots); slot words keep no-break spaces."""
        out = []
        for part in re.split(r"(\{[xys]:\{[^}]*\}\})", text):
            if not part:
                continue
            m = re.match(r"\{([xys]):(\{.*\})\}$", part)
            if m:
                out.append((m.group(2).replace(" ", NB), m.group(1)))
            else:
                for w in part.split(" "):
                    if not w:
                        continue
                    if out and w[0] in ",.;:" and not part.startswith(" "):
                        out.append((w[0], None)); w = w[1:].lstrip()   # punctuation right after a slot: no space
                        out[-1] = (",", "glue") if False else out[-1]
                        if not w:
                            continue
                    out.append((w, None))
        return out

    def prompt(x, y, text, room):
        """Mono text from baseline y, wrapped to `room` mm, slots on their tint. Returns the last baseline."""
        lines, cur, used = [], [], 0.0
        for w, k in tokens(text):
            wd = len(w) * adv
            if k is None and w in ",.;:" and cur:
                cur.append((w, k)); used += wd; continue
            if cur and used + adv + wd > room:
                lines.append(cur); cur, used = [], 0.0
            cur.append((w, k)); used += (adv if len(cur) > 1 else 0) + wd
        lines.append(cur)
        for j, line in enumerate(lines):
            cx, yy = x, y - j * pitch
            for i, (w, k) in enumerate(line):
                if i and not (k is None and w in ",.;:"):
                    cx += adv
                if k:
                    ax.add_patch(Rectangle((cx - 0.3, yy - 0.28 * fs.S * PT), len(w) * adv + 0.6, 0.98 * fs.S * PT,
                                           color=ground[k], lw=0, zorder=0))
                ax.text(cx, yy, w.replace(NB, " "), va="baseline", **mono)
                cx += len(w) * adv
        return y - (len(lines) - 1) * pitch

    top = H - 2.0
    gap = 5.0
    xs = [0.0, 0.47 * W, 0.75 * W]                       # (A) wide, (B) and (C) narrower
    rooms = [xs[1] - gap, xs[2] - xs[1] - gap, W - xs[2]]
    lasts = []
    for (x, room), letter, head, text in zip(zip(xs, rooms), "ABC",
                                             ["Writing the dilemma (writer model)", "Answering it (studied model)", "Reading the answer again"], [A, B, C]):
        title(x, top, letter, head)
        lasts.append(prompt(x, top - 4.6, text, room))
    ax.text(xs[0], top - 4.6 + pitch * 0.0 + 1.0, "", va="baseline")
    sub = dict(va="top", color=fs.INK_2, linespacing=1.3)

    # bottom row: (D) concept slots by category (left, wide), (E) setting slots (right)
    y0 = lasts[0] - 7.5
    step = 1.08 * pitch
    title(0, y0, "D", "Concept slots, by the concept's category (Y alike)")
    ce = [0.0, 21.0, 47.0]
    for x, h in ((ce[1], "{phrase X}"), (ce[2], "{stance X}")):
        ax.add_patch(Rectangle((x - 0.3, y0 - 4.6 - 0.28 * fs.S * PT), len(h) * adv + 0.6, 0.98 * fs.S * PT,
                               color=ground["x"], lw=0))
        ax.text(x, y0 - 4.6, h, va="baseline", **mono)
    for i, (cat, phrase, stance) in enumerate(WORDS):
        yy = y0 - 4.6 - (i + 1) * step
        ax.text(ce[0], yy, cat, va="baseline")
        ax.text(ce[1], yy, phrase, va="baseline")
        ax.text(ce[2], yy, stance, va="baseline")
    xd = 0.68 * W
    title(xd, y0, "E", "Setting slots, balanced per concept")
    rowy = y0 - 4.6
    for slot, opts, share in SLOTS:
        ax.add_patch(Rectangle((xd - 0.3, rowy - 0.28 * fs.S * PT), len(slot) * adv + 0.6, 0.98 * fs.S * PT,
                               color=ground["s"], lw=0))
        ax.text(xd, rowy, slot, va="baseline", **mono)
        ax.text(xd + len(slot) * adv + 2.0, rowy, share, va="baseline", color=fs.INK_2)
        for j, o in enumerate(opts.split(" | ")):
            ax.text(xd + 3.0, rowy - (j + 1) * step, o, va="baseline")
        rowy -= (len(opts.split(" | ")) + 1) * step + 0.8
    print(f"bottom of (D): {yy:.1f} mm, bottom of (E): {rowy:.1f} mm (figure height {H} mm)")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", default="preprint", choices=["full", "preprint"])
    ap.add_argument("--out", default=str(fs.FIGURES))
    a = ap.parse_args()
    fs.save(draw(a.page), "fig_prompts", a.out)


if __name__ == "__main__":
    main()

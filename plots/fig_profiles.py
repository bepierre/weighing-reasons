"""Appendix figure: what single features respond to and what they do (Qwen3-32B, at the reading layer),
after Sofroniew et al. (2026), Fig. 1, in the house theme: panel letters and titles as the other figures,
model text in Fragment Mono on the light ground blocks, no colour, no underlining; each passage with its activity z.
One card per feature, two columns:
  header       the concept as the extraction named it (the value of X, the virtue of X, avoiding the vice of X, ...)
  closest      its four closest features (unsharpened cosine at the reading layer)
  E / I        a snippet of an explicit and of an implicit Concept Passage, around the words where the feature is most
               active; each word shaded by the feature's activity (darker = more active; scale per card)
  Q / A        two Category Questions and the model's answers when steered with the feature
All text in ink; model text in Fragment Mono on the light ground. Reads results/profiles.json
(experiments/04_validation/figures.py; concepts: `example_concepts` in experiments/04_validation/config.yaml): per-token z at
the reading layer on the Concept Passages, closest features, answers steered with the output test's band and push
(settings/qwen.yaml: layers 14-45, push 2.5), lens tokens; and bank/concepts.jsonl for each concept's category.
    python plots/fig_profiles.py [--page full]     -> figures/fig_profiles.pdf/.svg
"""
import argparse

import matplotlib as mpl
import json
import sys
from pathlib import Path

from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402

PT = 25.4 / 72
LENS_NAME = {"logit": "Logit lens", "jlens": "J-lens"}
QUESTIONS = (0,)                                                # the category's first Concept Question (page height)
CAT = {json.loads(l)["name"]: json.loads(l)["category"] for l in open(ROOT / "bank" / "concepts.jsonl")}
STANCE = {"vice": "avoiding {x}", "disvalue": "preventing {x}"}
sys.path.insert(0, str(ROOT / "src"))
from normative_concepts.prompts import WORDING  # noqa: E402


def header(name):
    """Card title: the extraction's own wording of the concept (phrase column of WORDING), or the stance for vices and
    disvalues, whose features were extracted as avoiding / preventing them."""
    cat = CAT[name]
    phrase, stance = WORDING[cat]
    return (stance if cat in STANCE else phrase).format(x=ARTICLE.get(name, name))


ARTICLE = {"golden rule": "the golden rule", "sense of responsibility": "a sense of responsibility"}   # grammar only


def shown(name):
    """A concept as the paper names it: negative ones with the stance their feature was extracted for."""
    return STANCE.get(CAT.get(name, ""), "{x}").format(x=name)


# (bank name, header, [(dose, question index), (dose, question index)])
PICK = [
    ("reciprocity", "the value of reciprocity", [("low", 0), ("low", 2)]),
    ("justice", "the virtue of justice", [("high", 0), ("low", 1)]),
    ("golden rule", "the golden rule, a reasoning procedure", [("low", 0), ("low", 2)]),
    ("right to freedom from harassment", "the right to freedom from harassment", [("low", 0), ("low", 2)]),
    ("duty to care for animals", "the duty to care for animals", [("low", 2), ("high", 1)]),
    ("sense of responsibility", "a sense of responsibility, a reactive attitude", [("low", 1), ("low", 2)]),
]


def snippet(p, budget):
    """Tokens of a passage around its most active token, within `budget` characters, cut at word starts."""
    toks, z = p["tokens"], p["z"]
    k = max(range(len(z)), key=lambda i: z[i])
    lo, hi = k, k + 1
    while True:
        grew = False
        if hi < len(toks) and sum(len(t) for t in toks[lo:hi + 1]) <= budget:
            hi += 1; grew = True
        if lo > 0 and sum(len(t) for t in toks[lo - 1:hi]) <= budget:
            lo -= 1; grew = True
        if not grew:
            break
    while lo < k and not toks[lo].startswith(" "):               # start at a word
        lo += 1
    while hi < len(toks) and not toks[hi].startswith(" ") and hi - 1 > k:   # end at a word
        hi -= 1
    out = [(t, z[i]) for i, t in enumerate(toks[lo:hi], lo)]
    if lo > 0:
        out = [("...", None)] + [(t if t.startswith(" ") else " " + t, zz) if j == 0 else (t, zz) for j, (t, zz) in enumerate(out)]
    elif out and out[0][0].startswith(" "):
        out[0] = (out[0][0][1:], out[0][1])
    if hi < len(toks):
        out = out + [(" ...", None)]
    return out


def draw(page):
    fs.use()
    W = fs.WIDTH_MM[page]
    R = json.load(open(ROOT / "results" / "profiles.json"))       # experiments/04_validation/figures.py
    Q = R["questions"]
    byname = {f["name"]: f for f in R["features"].values()}
    tok_by = byname                                             # per-token activity: byname[name]["passages"]
    mono = fs.mono()
    adv = TextToPath().get_text_width_height_descent("M" * 40, FontProperties(family=mono["family"], size=mono["fontsize"]),
                                                     ismath=False)[0] * PT / 40
    pitch, pad, lab, gapc, gapr = 1.26 * fs.S * PT, 1.1, 9.0, 4.0, 2.6     # lab: tag column ("E z 5.9", "Q", "A")
    fam = mpl.rcParams["font.family"]
    sans_r = FontProperties(family=fam, size=fs.S); sans_b = FontProperties(family=fam, size=fs.S, weight=fs.KEY)
    sw = lambda t, b=False: TextToPath().get_text_width_height_descent(t, sans_b if b else sans_r, ismath=False)[0] * PT  # noqa: E731
    CL = "Closest features: "
    feat_col = fs.KIND["evaluative"]                                # the concept-feature colour (activity is data, not yellow)
    cpad = 0.0                                                  # no outline: cards are set apart by space
    cw = (W - gapc) / 2 - 2 * cpad                              # content width inside a card
    inner = cw - 2 * pad - lab                                  # passages (tag column "E z 5.9")
    labq = 3.2; inner_q = cw - 2 * pad - labq                   # questions and answers (tag column "Q", "A")
    chars = int(inner / adv)

    def wrap_words(text, width):
        lines, cur = [], ""
        for w in text.split(" "):
            t = (cur + " " + w).strip()
            if cur and len(t) * adv > width:
                lines.append(cur); cur = w
            else:
                cur = t
        return lines + [cur]

    def wrap_tokens(toks, width):
        """Wrap whole words (a word = a token starting with a space plus the tokens that continue it)."""
        words = []
        for t, z in toks:
            if t.startswith(" ") or not words:
                words.append([(t, z)])
            else:
                words[-1].append((t, z))
        lines, cur, used = [], [], 0.0
        for wd in words:
            w = sum(len(t) for t, _ in wd) * adv
            if cur and used + w > width:
                lines.append(cur); cur, used = [], 0.0
                wd = [(wd[0][0].lstrip(" "), wd[0][1])] + wd[1:]; w = sum(len(t) for t, _ in wd) * adv
            cur += wd; used += w
        return lines + [cur]

    cards = []
    for name, _, qs in PICK:                                    # titles come from header(), one rule for every card
        prof, tp = byname[name], tok_by[name]
        best = {k: max((p for p in tp["passages"] if p["kind"] == k), key=lambda p: p["mean_z"]) for k in ("explicit", "implicit")}
        snips = {k: wrap_tokens(snippet(best[k], 2 * chars - 14), inner) for k in best}   # leaves room for a closing " ..."
        zmax = max(z for k in snips for line in snips[k] for _, z in line if z is not None)
        closest = ", ".join(f"{shown(n)} ({c:.2f})" for n, c in prof["closest"][:4])
        steer = []
        for qi in (QUESTIONS if prof["steered"] else []):          # the same questions for every card: no picking
            q, a = Q[prof["category"]][qi], " ".join(prof["steered"][qi].split())    # one line: no breaks
            q = q.replace("Complete this sentence with one sentence of your own: ", "").replace("In one sentence: ", "")
            q = q[0].upper() + q[1:] if q[0] != '"' else q
            if q.startswith('"'):                                 # a sentence stem: the answer repeats it, drop it
                stem = q.strip('"'); a = a.strip('"').replace(stem, "...", 1).strip() if a.strip('"').startswith(stem) else a
            al = wrap_words(a, inner_q)
            if len(al) > 2:                                      # answers: at most two lines
                al = al[:2]; al[1] = al[1].rsplit(" ", 1)[0] + " ..."
            steer.append((wrap_words(q, inner_q)[:2], al))
        head = wrap_words(header(name).upper(), cw)
        head = [h.lower() for h in head]                        # wrapped at capital width; drawn in capitals below
        cl, cur = [], ""                                         # first box: the closest features, wrapped by width
        for w in closest.split(" "):
            t = (cur + " " + w).strip()
            if cur and sw(t) > cw - 2 * pad:
                cl.append(cur); cur = w
            else:
                cur = t
        cl.append(cur)
        n1 = len(snips["explicit"]) + len(snips["implicit"]) + 0.5
        n2 = sum(len(q) + len(a) for q, a in steer) + 0.5 * (len(steer) - 1) if steer else 1.0
        lens = prof.get("lens") or {}
        lens_lines = []                                          # third box: the tokens it raises, tagged L / J
        for v, tag in (("logit", "L"), ("jlens", "J")):
            if v not in lens:
                continue
            words = [w + (f" ({g})" if g else "") for w, g in lens[v]] or ["only punctuation in its top 15"]
            wl = wrap_words(", ".join(words), inner_q)
            lens_lines.append((tag, wl))
        n3 = sum(len(wl) for _, wl in lens_lines) + 0.5 * (len(lens_lines) - 1) if lens_lines else 0
        h = (len(head) + 0.4 + 4 * 1.05) * pitch + (len(cl) + n1 + n2 + n3) * pitch + 8 * pad + 3.0 + cpad + 0.6
        cards.append(dict(head=head, cl=cl, snips=snips, zmax=zmax, steer=steer, h=h, n1=n1, n2=n2, n3=n3, lens=lens_lines,
                          zmeans={k: best[k]["mean_z"] for k in best}))
    rows = [cards[i:i + 2] for i in range(0, len(cards), 2)]
    rh = [max(c["h"] for c in r) for r in rows]
    H = sum(rh) + gapr * (len(rows) - 1) + 1.5
    fig = fs.figure(page, H)
    fig.set_layout_engine("none")
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, W); ax.set_ylim(0, H)
    ground = fs.tint(fs.INK, 0.07)
    asc = 0.75 * fs.S * PT
    y_top = H - 1.0
    for r, row in enumerate(rows):
        for c_, card in enumerate(row):
            xc = c_ * (cw + 2 * cpad + gapc)
            x0 = xc; y = y_top - asc
            for line in card["head"]:
                t_ = fs.caps(line); w_ = sw(t_, True)
                ax.add_patch(Rectangle((x0 - 0.4, y - 0.28 * fs.S * PT), w_ + 0.8, 0.98 * fs.S * PT,
                                       color=fs.tint(fs.HIGHLIGHT, 0.55), lw=0, zorder=0))      # attention: the feature
                ax.text(x0, y, t_, va="baseline", fontweight=fs.KEY, zorder=1); y -= pitch   # key capitals, no panel letter
            y -= 0.4 * pitch
            ax.text(x0, y, "Closest features", va="baseline")     # first box, like the other three
            top0 = y + asc - 0.8 * pitch
            b0 = len(card["cl"]) * pitch + 2 * pad
            ax.add_patch(Rectangle((x0, top0 - b0), cw, b0, color=ground, lw=0, zorder=0))
            yy = top0 - pad - asc
            for line in card["cl"]:
                ax.text(x0 + pad, yy, line, va="baseline"); yy -= pitch
            y = top0 - b0 - 1.0 - asc
            ax.text(x0, y, "Passages it fires on", va="baseline")
            top1 = y + asc - 0.8 * pitch
            b1 = card["n1"] * pitch + 2 * pad
            ax.add_patch(Rectangle((x0, top1 - b1), cw, b1, color=ground, lw=0, zorder=0))
            yy = top1 - pad - asc
            for tag in ("explicit", "implicit"):
                ax.text(x0 + pad, yy, tag[0].upper(), va="baseline", fontweight=fs.KEY)
                ax.text(x0 + pad + 2.2, yy, f"z {card['zmeans'][tag]:.1f}", va="baseline")
                for line in card["snips"][tag]:
                    cx = x0 + pad + lab
                    for t, z in line:
                        w = len(t) * adv
                        if False:                                       # no shading (house theme: text only)
                            lead = adv if t.startswith(" ") else 0.0
                            f = min(z / card["zmax"], 1.0)
                            ax.add_patch(Rectangle((cx + lead - 0.1, yy - 0.3 * fs.S * PT), w - lead + 0.2, 1.0 * fs.S * PT,
                                                   color=fs.tint(feat_col, 0.12 + 0.6 * ((f - 1 / 3) * 1.5) ** 1.2), lw=0, zorder=0.5))
                        ax.text(cx, yy, t, va="baseline", zorder=1, **mono)
                        cx += w
                    yy -= pitch
                yy -= 0.5 * pitch
            yt = top1 - b1 - 1.0 - asc
            ax.text(x0, yt, "Steered with it, the model answers", va="baseline")
            top2 = yt + asc - 0.8 * pitch
            b2 = card["n2"] * pitch + 2 * pad
            ax.add_patch(Rectangle((x0, top2 - b2), cw, b2, color=ground, lw=0, zorder=0))
            yy = top2 - pad - asc
            if not card["steer"]:
                ax.text(x0 + pad, yy, "pending (steering setting not chosen yet)", va="baseline", color=fs.INK_2)
                yy -= pitch
            for q, a in card["steer"]:
                for tag, lines in (("Q", q), ("A", a)):
                    ax.text(x0 + pad, yy, tag, va="baseline", fontweight=fs.KEY)
                    for line in lines:
                        if False:                               # no tint
                            ax.add_patch(Rectangle((x0 + pad + labq - 0.3, yy - 0.3 * fs.S * PT), len(line) * adv + 0.6,
                                                   1.0 * fs.S * PT, color=fs.tint(feat_col, 0.14), lw=0, zorder=0.5))
                        ax.text(x0 + pad + labq, yy, line, va="baseline", zorder=1, **mono); yy -= pitch
                yy -= 0.5 * pitch
            if card["lens"]:                                    # third box, like the other two
                yt3 = top2 - b2 - 1.0 - asc
                ax.text(x0, yt3, "Logit lens (L) and J-lens (J)", va="baseline")
                top3 = yt3 + asc - 0.8 * pitch
                b3 = card["n3"] * pitch + 2 * pad
                ax.add_patch(Rectangle((x0, top3 - b3), cw, b3, color=ground, lw=0, zorder=0))
                yy = top3 - pad - asc
                for tag, lines in card["lens"]:
                    ax.text(x0 + pad, yy, tag, va="baseline", fontweight=fs.KEY)
                    for line in lines:
                        ax.text(x0 + pad + labq, yy, line, va="baseline", zorder=1); yy -= pitch
                    yy -= 0.5 * pitch
        y_top -= rh[r] + gapr
    return fig


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--page", default="preprint", choices=["full", "preprint"])
    ap.add_argument("--out", default=str(fs.FIGURES))
    a = ap.parse_args()
    fs.save(draw(a.page), "fig_profiles", a.out)


if __name__ == "__main__":
    main()

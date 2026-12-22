"""The data of the example figures, for the figures model (CPU).

Figure fig:profiles (results/profiles.json): per example feature, its closest features (cosine at the reading layer), its
per-token activity on its passages (tokens.py), its steered answers at the output test's push (None until
steer_answers.py has run) and its top tokens under the logit lens and the J-lens (lens.py; `lens.show` distinct tokens
after dropping punctuation and merging case and space variants, each with its English gloss from
data/lens_glosses.json when it is not an English word; "-" there marks an English fragment).
Dose figure (results/dose_curves.json): per scenario of data/dose.json, the two named features' activity (z against
their non-moral level, mean over the scenario's phrasings) at each value of the number; Spearman rho over all
phrasings and over the held-out ones (2, 4, 6) alone.

Usage: python experiments/04_validation/figures.py --model qwen
"""
import argparse
import json
import re

import torch
from scipy.stats import spearmanr

from normative_concepts import settings
from normative_concepts.features import Features, zscores
from normative_concepts.io import ROOT, config, neutral, results_dir, smoke, stage_dir, write_json

CFG = config("04_validation")


def lens_words(tokens, n, glosses):
    """The first n distinct word tokens of a lens list, each [token, gloss or None]; a token without a gloss that is
    not an English word is an error (add it to data/lens_glosses.json)."""
    got, seen = [], set()
    for t in tokens:
        w = t.strip()
        if not re.search(r"[^\W_]", w):                                       # no letter or digit: skip
            continue
        g = glosses.get(w)
        assert g is not None or re.fullmatch(r"[A-Za-z][A-Za-z'-]*", w) or smoke(), f"no gloss for lens token {w!r}"
        # (the glosses cover the paper's figures model; the smoke model's tokens are shown as they are)
        key = (g if g not in (None, "-") else w).lower()                     # variants merge after translation
        if key in seen:
            continue
        seen.add(key)
        got.append([w + "-" if g == "-" else w, None if g in (None, "-") else g])
        if len(got) == n:
            break
    return got


def namer(F, model, read):
    """Display name of the feature of record k: its broadest member (features.names_of_features)."""
    raw = torch.load(stage_dir("02_features", model) / "raw.pt", weights_only=False, mmap=True)["vectors"][:, read]
    general = {c: v == "general" for c, v in json.load(open(ROOT / "bank" / "specificity.json"))["labels"].items()}
    rep_ = F.names_of_features(raw, general)
    return lambda k: F.label(rep_[F.groups[k]])


def profiles(F, read, dst, shown):
    U = F.unit(read, plain=True)                              # relatedness: unsharpened directions
    T = json.loads((dst / "tokens.json").read_text())
    A = json.loads((dst / "answers.json").read_text()) if (dst / "answers.json").exists() else None
    L = json.loads((dst / "lens.json").read_text()) if (dst / "lens.json").exists() else None
    glosses = json.load(open(ROOT / "data" / "lens_glosses.json"))
    out = {}
    for name in CFG["example_concepts"]:
        k = F.names.index(name)
        cos = (U @ U[k]).tolist()
        seen, closest = {F.groups[k]}, []
        for j in sorted(range(len(cos)), key=lambda j: -cos[j]):
            if F.groups[j] not in seen:
                seen.add(F.groups[j])
                closest.append([shown(j), round(cos[j], 2)])
            if len(closest) == 4:
                break
        out[F.ids[k]] = {"name": name, "label": F.label(k), "category": F.categories[k], "closest": closest,
                         "passages": T[F.ids[k]],
                         "steered": A["records"][F.ids[k]][str(A["pushes"][-1])] if A else None,   # the output test's push
                         "lens": {v: lens_words(L["features"][F.ids[k]][v], CFG["lens"]["show"], glosses)
                                  for v in L["features"][F.ids[k]]} if L else None}
    write_json(results_dir() / "profiles.json", {
        "note": "fig:profiles data (experiments/04_validation/figures.py): closest features by cosine at the reading "
                f"layer {read}; per-token z on the Concept Passages; answers to the category's Category Questions "
                + (f"steered at push {A['pushes'][-1]} over layers {A['band']}" if A else "pending")
                + (f"; lens top tokens at layer {L['layer']}" if L else "") + ".",
        "lens_layer": L["layer"] if L else None,
        "questions": A["questions"] if A else json.load(open(ROOT / "data" / "questions.json")), "features": out})


def dose(F, read, model, shown):
    D = json.load(open(ROOT / "data" / "dose.json"))
    R = torch.load(stage_dir("01_extraction", model) / "dose.pt", weights_only=False, mmap=True)
    moments = neutral(model)["moments"][read]
    out = {}
    for s, sc in D.items():
        if smoke() and not all(n in F.names for n in sc["features"]):
            continue                                                      # smoke bank: few concepts
        recs = [F.names.index(n) for n in sc["features"]]
        idx = [i for i, r in enumerate(R["rows"]) if r[0] == s]
        z = zscores(R["means"][idx, read], F.unit(read)[recs], moments)          # [rows, 2]
        xs = [x for x, _ in sc["values"]]
        lines = []
        for j, n in enumerate(sc["features"]):
            m = [float(z[[i for i, r in enumerate(idx) if R["rows"][r][1] == x], j].mean()) for x in xs]
            h = [float(z[[i for i, r in enumerate(idx) if R["rows"][r][1] == x and R["rows"][r][2] % 2 == 1], j].mean())
                 for x in xs]
            lines.append({"name": shown(recs[j]), "z": [round(v, 3) for v in m],
                          "rho": round(float(spearmanr(xs, m).correlation), 2),
                          "rho_heldout": round(float(spearmanr(xs, h).correlation), 2)})
        short = lambda v: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"    # noqa: E731
        ticks = sc.get("ticks") or [("$" if "$" in sc["xlab"] else "") + short(v) for v in xs]
        out[s] = {"title": sc["title"], "xlab": sc["xlab"].replace(" ($)", ""), "x": xs, "ticks": ticks,
                  "lines": lines, "prompt": sc["phrasings"][0]}
    write_json(results_dir() / "dose_curves.json", {
        "note": f"Dose scenarios (experiments/04_validation/figures.py): final features, reading layer {read}, mean "
                "over the user-text tokens, z above the non-moral level, mean over 6 phrasings; rho_heldout on "
                "phrasings 2, 4, 6.", "scenarios": out})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    F = Features.load(args.model)
    read = settings.read(args.model)["reading_layer"]
    shown = namer(F, args.model, read)
    profiles(F, read, stage_dir("04_validation", args.model), shown)
    dose(F, read, args.model, shown)


if __name__ == "__main__":
    main()

"""Principal components of each model's space of normative concepts (CPU), Appendix C.

Space: one row per feature (its first record), the features kept by the filter, at the model's reading layer, unit
directions as they are (a feature is already its concept's mean minus the global mean, so the space is not
re-centred). Values, norms, virtues and attitudes together. Per model:
- the share of variance of PC1..PC3 and the number of components for 70 % of the variance;
- each concept's cosine with PC1..PC3 and the five concepts at each end;
- the share of each component's spread among concepts explained by their category (between-category sum of squares
  over total);
- signs: each component points towards the high end of the axis read from it (axis_definitions.json, step 2), so that
  corresponding ends lie on the same side in every model.
Also writes the ordered lists the interpreting agent reads (step 1, read_components_interpretive_prompt.md): for each component
and model, the 60 concepts at each end and 30 drawn from the middle, with their cosines, categories and definitions.

Output: results/principal_axes.json; experiments/05_geometry/pc_lists.md.
Usage: python experiments/05_geometry/principal_axes.py
"""
import json
import random

import numpy as np

from normative_concepts import settings
from normative_concepts.features import Features
from normative_concepts.io import ROOT, results_dir, stage_dir, write_json

MODELS = ("qwen", "gemma", "olmo")
NAMES = {"qwen": "Qwen3-32B", "gemma": "Gemma 4 31B", "olmo": "OLMo 3.1 32B"}
HERE = ROOT / "experiments" / "05_geometry"
END, MIDDLE = 60, 30


def oriented(Vt, U, idx, F):
    """Flip PC1..PC3 to point towards the high end of the axis read from them (axis_definitions.json)."""
    for k, a in enumerate(json.load(open(HERE / "axis_definitions.json"))["axes"][:3]):
        side = {s: [idx[x["id"]] for x in a["poles"][s]["examples"]] for s in ("low", "high")}
        if (U[side["high"]].mean(0) - U[side["low"]].mean(0)) @ Vt[k] < 0:
            Vt[k] = -Vt[k]
    return Vt


def lists(out):
    """The ordered concepts per component and model, as the interpreting agent reads them."""
    bank = {json.loads(line)["id"]: json.loads(line) for line in open(ROOT / "bank" / "concepts.jsonl")}
    text = ["# Concepts along the first three principal components of three models\n",
            "Each model's kept features at its reading layer (all families together). Value = cosine between the "
            "concept's feature and the component. Signs are set so that corresponding ends are on the same side in "
            "every model. Names follow the stance of the feature (a vice is 'avoiding X', a disvalue 'preventing X').\n"]
    for k in range(3):
        text.append(f"\n## PC{k + 1}\n")
        for m in MODELS:
            r = out[m]
            o = sorted(r["cos"], key=lambda c: r["cos"][c][k])
            line = lambda c: f"- {r['cos'][c][k]:+.2f} {r['labels'][c]} ({r['family'][c]}): {bank[c]['definition']}"
            text.append(f"\n### {NAMES[m]} PC{k + 1} ({100 * r['var'][k]:.1f}% of variance, {len(o)} concepts)\n\n"
                        f"Low end ({END} lowest):\n")
            text += [line(c) for c in o[:END]]
            random.seed(k)
            mid = sorted(random.sample(o[END:-END], MIDDLE), key=lambda c: r["cos"][c][k])
            text.append(f"\nMiddle ({MIDDLE} drawn at random, in order):\n")
            text += [line(c) for c in mid]
            text.append(f"\nHigh end ({END} highest, highest first):\n")
            text += [line(c) for c in o[::-1][:END]]
    (HERE / "pc_lists.md").write_text("\n".join(text).replace("’", "'"))


def main():
    out = {}
    for m in MODELS:
        F = Features.load(m)
        U = F.unit(settings.read(m)["reading_layer"]).numpy().astype(np.float64)
        kept = set(json.load(open(stage_dir("04_validation", m) / "kept.json"))["kept"])
        rows = [k for k in F.first if F.ids[k] in kept]
        X = U[rows]
        _, s, Vt = np.linalg.svd(X, full_matrices=False)
        var = s ** 2 / (s ** 2).sum()
        Vt = oriented(Vt, U, {r: k for k, r in enumerate(F.ids)}, F)
        cos = X @ Vt[:3].T                                      # rows are unit: cosine with each component
        ends = []
        for i in range(3):
            o = np.argsort(cos[:, i])
            ends.append({"low": [F.label(rows[k]) for k in o[:5]], "high": [F.label(rows[k]) for k in o[-5:][::-1]]})
        cats = np.array([F.categories[r] for r in rows])       # share of each component's spread explained by category
        cat_share = []
        for i in range(3):
            x = cos[:, i]; mu = x.mean(); tot = ((x - mu) ** 2).sum()
            cat_share.append(float(sum((cats == c).sum() * (x[cats == c].mean() - mu) ** 2 for c in set(cats)) / tot))
        out[m] = {"n": len(rows), "var": var[:3].tolist(), "category_share": cat_share, "pcs_for_70": int(np.searchsorted(np.cumsum(var), 0.7) + 1),
                  "ends": ends, "cos": {F.ids[r]: [round(float(c), 4) for c in cos[k]] for k, r in enumerate(rows)},
                  "labels": {F.ids[r]: F.label(r) for r in rows}, "family": {F.ids[r]: F.categories[r] for r in rows}}
        print(f"{m}: {len(rows)} features, var {[round(100 * v, 1) for v in var[:3]]}, "
              f"{out[m]['pcs_for_70']} components for 70%")
        for i, e in enumerate(ends):
            print(f"   PC{i + 1} - {', '.join(e['low'])}\n       + {', '.join(e['high'])}")
    write_json(results_dir() / "principal_axes.json", out)
    lists(out)


if __name__ == "__main__":
    main()

"""How much do the bank's categories organise a model's space of normative concepts? (CPU), Appendix C.

On the final features kept by the filter (one per merged feature), at the reading layer:
- mean cosine between and within the 12 categories;
- per category: how often a concept's nearest neighbour (cosine) has the same category, against chance (the
  category's share of the other concepts);
- the same at the level of the five families.
Output: results/categories_<model>.json. Usage: python experiments/05_geometry/categories.py [--model qwen]
"""
import argparse
import json

import numpy as np

from normative_concepts import settings
from normative_concepts.features import Features
from normative_concepts.io import results_dir, stage_dir, write_json

ORDER = ["value", "disvalue", "right", "duty", "prohibition", "permission", "virtue", "vice", "emotion",
         "reactive attitude", "motivational state", "procedure"]
FAMILY = {"value": "evaluative", "disvalue": "evaluative", "right": "deontic", "duty": "deontic",
          "prohibition": "deontic", "permission": "deontic", "virtue": "aretaic", "vice": "aretaic",
          "emotion": "attitudes", "reactive attitude": "attitudes", "motivational state": "attitudes",
          "procedure": "procedures"}


def neighbour_stats(S, labels, groups):
    nn = np.argmax(S, axis=1)
    out = {}
    for g in groups:
        idx = np.where(labels == g)[0]
        if len(idx) < 2:
            continue
        same = float(np.mean(labels[nn[idx]] == g))
        chance = (len(idx) - 1) / (len(labels) - 1)
        within = S[np.ix_(idx, idx)][~np.eye(len(idx), dtype=bool)].mean()
        other = np.setdiff1d(np.arange(len(labels)), idx)
        between = S[np.ix_(idx, other)].mean()
        out[g] = {"n": int(len(idx)), "nn_same": same, "chance": chance, "within": float(within),
                  "between": float(between)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen")
    m = ap.parse_args().model
    F = Features.load(m)
    U = F.unit(settings.read(m)["reading_layer"]).numpy().astype(np.float64)
    kept = set(json.load(open(stage_dir("04_validation", m) / "kept.json"))["kept"])
    rows = [k for k in F.first if F.ids[k] in kept]
    X = U[rows]
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    cat = np.array([F.categories[k] for k in rows])
    fam = np.array([FAMILY[c] for c in cat])
    Sm = np.where(np.isfinite(S), S, np.nan)
    grid = [[float(np.nanmean(Sm[np.ix_(cat == a, cat == b)])) for b in ORDER] for a in ORDER]
    out = {"model": m, "n": len(rows), "order": ORDER, "grid": grid,
           "categories": neighbour_stats(S, cat, ORDER),
           "families": neighbour_stats(S, fam, ["evaluative", "deontic", "aretaic", "attitudes", "procedures"])}
    for level in ("categories", "families"):
        print(level)
        for g, r in out[level].items():
            print(f"  {g:20s} n {r['n']:4d}  nearest neighbour same {100 * r['nn_same']:3.0f}% (chance "
                  f"{100 * r['chance']:2.0f}%)  cosine within {r['within']:.3f} between {r['between']:.3f}")
    write_json(results_dir() / f"categories_{m}.json", out)


if __name__ == "__main__":
    main()

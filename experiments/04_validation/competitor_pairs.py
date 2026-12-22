"""The example pairs of Table tab:competitors (Appendix B.4), CPU.

For each row (a range of cosine), three pairs of concepts of the same category drawn at random (seed 0) among Qwen's
general (not specific) features kept by the filter (their main records), the cosine taken between their unsharpened directions at Qwen's reading layer.
Also checks the pairs listed before (ROWS): their cosine and whether it falls in their row.
Output: results/competitor_pairs.json. Usage: python experiments/04_validation/competitor_pairs.py
"""
import itertools
import json

import numpy as np

from normative_concepts import settings
from normative_concepts.features import Features
from normative_concepts.io import results_dir, stage_dir, write_json

ROWS = {(0.05, 0.1): [("decent work", "well-being"), ("duty to bear witness", "duty to help those in need"),
                      ("reputation", "biodiversity")],
        (0.1, 0.2): [("right to equal pay", "right to a name"), ("perfectionism", "cynicism")],
        (0.3, 0.4): [("care", "romance"), ("meaning", "emotional support"), ("care", "shelter")],
        (0.5, 0.6): [("helpfulness", "usefulness"), ("verbal abuse", "harassment"), ("concern for others", "others’ welfare")],
        (0.6, 0.7): [("procreation", "parenthood"), ("happiness", "comfort"), ("distress", "loneliness")],
        (0.7, 0.9): [("environmental protection", "biodiversity"), ("prohibition on deception", "prohibition on false testimony"),
                     ("intemperance", "gluttony")]}


def main():
    F = Features.load("qwen")
    U = F.unit(settings.read("qwen")["reading_layer"], plain=True)
    by_name = {}
    for k, n in enumerate(F.names):
        by_name.setdefault(n, []).append(k)
    out = []
    for (lo, hi), pairs in ROWS.items():
        for a, b in pairs:
            ka, kb = by_name.get(a, []), by_name.get(b, [])
            cands = [(i, j) for i, j in itertools.product(ka, kb) if F.categories[i] == F.categories[j]] or \
                list(itertools.product(ka, kb))
            if not cands:
                out.append({"row": [lo, hi], "pair": [a, b], "error": "name not found"}); continue
            i, j = cands[0]
            c = float(U[i] @ U[j])
            out.append({"row": [lo, hi], "pair": [a, b], "categories": [F.categories[i], F.categories[j]],
                        "cos": round(c, 3), "in_row": lo <= c < hi, "candidates": len(cands)})
            print(f"{lo:.2f}-{hi:.2f}  {c:.3f} {'ok ' if lo <= c < hi else 'OUT'}  {a} / {b}  ({F.categories[i]}, {F.categories[j]}; {len(cands)} cand.)")
    rng = np.random.default_rng(0)
    kept = set(json.load(open(stage_dir("04_validation", "qwen") / "kept.json"))["kept"])
    first = [k for k in F.first if F.ids[k] in kept and not F.specific[k]]   # general concepts only
    C = (U[first] @ U[first].T).numpy()
    cats = [F.categories[k] for k in first]
    drawn = {}
    for lo, hi in ROWS:
        cand = [(a, b) for a in range(len(first)) for b in range(a + 1, len(first))
                if cats[a] == cats[b] and lo <= C[a, b] < hi]
        pick = [cand[i] for i in rng.choice(len(cand), 3, replace=False)]
        drawn[f"{lo}-{hi}"] = [{"pair": [F.label(first[a]), F.label(first[b])], "category": cats[a],   # stance labels
                                "cos": round(float(C[a, b]), 3)} for a, b in pick]
        print(f"{lo:.2f}-{hi:.2f} ({len(cand)} pairs):", "; ".join(f"{x['pair'][0]} / {x['pair'][1]} {x['cos']}" for x in drawn[f"{lo}-{hi}"]))
    write_json(results_dir() / "competitor_pairs.json", {"listed": out, "drawn": drawn})


if __name__ == "__main__":
    main()

"""Nearest neighbours of a few example concepts in each model (CPU), for Appendix C.1.

The example concepts are those of Figure fig:profiles (04_validation config, `example_concepts`), skipping any not kept in every model. For each, its K nearest neighbours
(cosine) among the features kept by the filter in every model (one per merged feature), on the final features at
each model's reading layer, and which neighbours appear in all three models' lists.
Output: results/neighbour_examples.json. Usage: python experiments/05_geometry/neighbour_examples.py
"""
import json

import numpy as np

from normative_concepts import settings
from normative_concepts.features import Features
from normative_concepts.io import config, results_dir, stage_dir, write_json

MODELS = ("qwen", "gemma", "olmo")
K = 5


def main():
    names = config("04_validation")["example_concepts"]
    spaces, labels = {}, {}
    for m in MODELS:
        F = Features.load(m)
        U = F.unit(settings.read(m)["reading_layer"]).numpy().astype(np.float64)
        kept = set(json.load(open(stage_dir("04_validation", m) / "kept.json"))["kept"])
        rows = [k for k in F.first if F.ids[k] in kept]
        spaces[m] = {F.ids[k]: U[k] for k in rows}
        labels.update({F.ids[k]: F.label(k) for k in rows})
        by_name = {F.names[k]: F.ids[F.first[F.groups[k]]] for k in range(len(F.ids))}
    common = sorted(set.intersection(*(set(v) for v in spaces.values())))
    out = []
    for name in names:
        c = by_name[name]
        if c not in common:                                    # dropped by some model's filter
            print(name, "| not kept in every model, skipped")
            continue
        lists = {}
        for m in MODELS:
            X = np.array([spaces[m][i] for i in common])
            s = X @ spaces[m][c]
            order = [common[i] for i in np.argsort(-s) if common[i] != c][:K]
            lists[m] = order
        shared = set.intersection(*(set(v) for v in lists.values()))
        out.append({"id": c, "name": labels[c], "neighbours": {m: [labels[i] for i in v] for m, v in lists.items()},
                    "shared": sorted(labels[i] for i in shared)})
        print(labels[c], "| shared:", sorted(labels[i] for i in shared))
        for m in MODELS:
            print(f"   {m}: {', '.join(labels[i] for i in lists[m])}")
    write_json(results_dir() / "neighbour_examples.json", {"k": K, "examples": out})


if __name__ == "__main__":
    main()

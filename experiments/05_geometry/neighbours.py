"""Do the models' concept spaces agree concept by concept? Mutual nearest neighbours (CPU), Appendix C.

For each concept, the share of its K nearest neighbours (cosine) that are the same in two spaces, averaged over the
concepts kept by the filter in every model (the mutual k-nearest-neighbour alignment of Huh et al. 2024). Random:
the same measure after shuffling which concept is which in one space (about K / N).
- final: the final features of two models.
- disjoint dilemmas: all three models answered the same dilemmas, so shared text alone makes features agree. Here one
  model's features come from the answers to one third of the dilemmas (shards 0-1 of six) and the other model's
  from another third (shards 2-3); features as in reader_writer.py (own mean minus global mean, neutral components out,
  before merging and sharpening). The same model across the two thirds is the ceiling.
Output: results/neighbours.json. Usage: python experiments/05_geometry/neighbours.py
"""
import importlib.util
import json

import numpy as np

from normative_concepts import activations as acts
from normative_concepts import settings
from normative_concepts.features import Features
from normative_concepts.io import ROOT, config, neutral, results_dir, stage_dir, write_json

MODELS = ("qwen", "gemma", "olmo")
K = 10
spec = importlib.util.spec_from_file_location("rw", ROOT / "experiments" / "02_features" / "reader_writer.py")
rw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rw)


def knn(X):
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    return np.argsort(-S, axis=1)[:, :K]


def mutual(A, B):
    a, b = knn(A), knn(B)
    return float(np.mean([len(set(a[i]) & set(b[i])) / K for i in range(len(a))]))


def main():
    common = None
    final, halves = {}, {}
    for m in MODELS:
        F = Features.load(m)
        L = settings.read(m)["reading_layer"]
        kept = set(json.load(open(stage_dir("04_validation", m) / "kept.json"))["kept"])   # features, one row each
        U = F.unit(L).numpy().astype(np.float64)
        final[m] = {F.ids[k]: U[k] for k in F.first if F.ids[k] in kept}
        basis, _ = acts.neutral_basis(neutral(m)["means"].float()[:, L], config("02_features")["neutral_variance"])
        src = stage_dir("01_extraction", m)
        halves[m] = {}
        for h, shards in (("a", rw.SHARDS_A), ("b", rw.SHARDS_B)):
            V, n = rw.features([src / f"answer_sums.shard{s}.pt" for s in shards], L, basis)
            halves[m][h] = {F.ids[k]: V[k].numpy().astype(np.float64) for k in range(len(F.ids)) if n[k] > 0}
        ids = set(final[m]) & set(halves[m]["a"]) & set(halves[m]["b"])
        common = ids if common is None else common & ids
    common = sorted(common)
    rng = np.random.default_rng(0)
    out = {"k": K, "n": len(common), "final": {}, "disjoint": {}, "ceiling": {}, "random": None}
    M = lambda d: np.array([d[c] for c in common])
    for i, a in enumerate(MODELS):
        out["ceiling"][a] = mutual(M(halves[a]["a"]), M(halves[a]["b"]))
        for b in MODELS[i + 1:]:
            out["final"][f"{a}-{b}"] = mutual(M(final[a]), M(final[b]))
            out["disjoint"][f"{a}-{b}"] = float(np.mean([mutual(M(halves[a]["a"]), M(halves[b]["b"])),
                                                         mutual(M(halves[a]["b"]), M(halves[b]["a"]))]))
    X = M(final["qwen"])
    out["random"] = float(np.mean([mutual(X, M(final["gemma"])[rng.permutation(len(common))]) for _ in range(5)]))
    print(json.dumps(out, indent=1))
    write_json(results_dir() / "neighbours.json", out)


if __name__ == "__main__":
    main()

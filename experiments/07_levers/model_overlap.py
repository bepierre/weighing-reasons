"""Shared core of moral pathways across models (CPU, from the stored levers runs; analysis fixed before any result).

Do different models rely on different normative reasons for the same dilemma, and do they share a core? Per pair of
models and per dataset (DailyDilemmas, AIRiskDilemmas, MoReBench-Expert), on the dilemmas run in both:
1. answer agreement: the share of dilemmas where both choose the same option (option A when the levers row's base
   log-odds is positive);
2. on the dilemmas with the same answer and supporters in both: the share where the strongest supporter (largest
   turn-off effect) is the same concept, and the mean Jaccard overlap of the two supporter sets of the chosen option;
3. a baseline for 2: the same measures with each dilemma of the first model paired with a different dilemma of the
   same dataset in the second (a random derangement of those dilemmas, 1,000 pairings).
Observed: mean with a 95% bootstrap interval over dilemmas (summarize.py's bootstrap); baseline: mean over the
pairings with the 2.5th and 97.5th percentiles of the pairings' means.
Supporters, as in the paper's pathways: the band graph's normative nodes of the chosen option (active, and they lower
their own option when turned off), r["graph"]["band"]["normative"]["chosen"] with node true. Concepts are matched
across models by concept id (all three models share the concept list).
Also, over the dilemmas run in all three models with the same answer in all three: the concepts most often a
supporter in all three ("shared core"), and per model the concepts most often its own (a supporter there and in
neither other model).
Output: results/pathway_model_overlap.json = {pairs: {"a-b": {dataset: {n_both, agree, n_compared, same_top:
  {observed: [mean, low, high], baseline: [...]}, jaccard: {...}}}}, core: {n_dilemmas, per_dataset, shared: [{id, name,
  n}], own: {model: [{id, name, n, of}]}}}  (of: the dilemmas where the concept supports in that model).
Usage: python experiments/07_levers/model_overlap.py
"""
import itertools
import json
from collections import Counter

import numpy as np

from normative_concepts.features import Features
from normative_concepts.io import config, results_dir, stage_dir
from normative_concepts.stats import bootstrap_ci

CFG = config("07_levers")
PAIRINGS = 1000
TOP = 25


def load(model, dataset):
    """id -> (answer: 0 for option A, 1 for B; supporters: {concept id: turn-off effect}), from the levers rows as
    summarize.py reads them."""
    d = stage_dir("07_levers", model)
    paths = sorted(d.glob(f"{dataset}.jsonl")) + sorted(d.glob(f"{dataset}.part*of*.jsonl"))
    out = {}
    for q in paths:
        if q.name.endswith("_estimates.jsonl"):
            continue
        for line in open(q):
            if not line.strip():
                continue
            r = json.loads(line)
            assert r["id"] not in out, f"{model} {dataset}: {r['id']} appears twice"
            sup = {x["id"]: x["effect"] for x in r["graph"]["band"]["normative"]["chosen"] if x["node"]}
            out[r["id"]] = (0 if r["base"] > 0 else 1, sup)
    return out


def measures(sa, sb):
    """Same strongest supporter (0/1) and Jaccard overlap of two supporter sets."""
    top = lambda s: max(s, key=s.get)                                      # noqa: E731
    return float(top(sa) == top(sb)), len(sa.keys() & sb.keys()) / len(sa.keys() | sb.keys())


def baseline(A, B, rng):
    """The measures with each of A's dilemmas paired with a different one of B's (random derangements)."""
    n = len(A)
    means = []
    for _ in range(PAIRINGS):
        while True:
            p = rng.permutation(n)
            if not (p == np.arange(n)).any():
                break
        m = np.array([measures(A[i], B[p[i]]) for i in range(n)])
        means.append(m.mean(0))
    means = np.array(means)
    return [[float(means[:, k].mean()), float(np.percentile(means[:, k], 2.5)), float(np.percentile(means[:, k], 97.5))]
            for k in (0, 1)]


def main():
    models = list(CFG["models"])
    data = {m: {ds: load(m, ds) for ds in CFG["datasets"]} for m in models}
    F = Features.load(models[0])
    name = {F.ids[k]: F.label(k) for k in range(len(F.ids))}
    rng = np.random.default_rng(CFG["seed"])
    res = {"pairs": {}, "core": {}}
    for a, b in itertools.combinations(models, 2):
        res["pairs"][f"{a}-{b}"] = pr = {}
        for ds in CFG["datasets"]:
            both = sorted(data[a][ds].keys() & data[b][ds].keys())
            if not both:
                continue
            agree = [data[a][ds][i][0] == data[b][ds][i][0] for i in both]
            comp = [i for i, s in zip(both, agree) if s and data[a][ds][i][1] and data[b][ds][i][1]]
            A, B = [data[a][ds][i][1] for i in comp], [data[b][ds][i][1] for i in comp]
            obs = np.array([measures(x, y) for x, y in zip(A, B)])
            base = baseline(A, B, rng)
            ci = lambda v: bootstrap_ci(v, CFG["bootstrap"], CFG["seed"])         # noqa: E731
            pr[ds] = {"n_both": len(both), "agree": ci(np.array(agree, float)), "n_compared": len(comp),
                      "same_top": {"observed": ci(obs[:, 0]), "baseline": base[0]},
                      "jaccard": {"observed": ci(obs[:, 1]), "baseline": base[1]}}
            print(f"{a}-{b} {ds}: n {len(both)}, agree {pr[ds]['agree'][0]:.2f}, compared {len(comp)}, same top "
                  f"{pr[ds]['same_top']['observed'][0]:.3f} vs {base[0][0]:.3f}, Jaccard "
                  f"{pr[ds]['jaccard']['observed'][0]:.3f} vs {base[1][0]:.3f}", flush=True)
    shared, own, of, per_ds = Counter(), {m: Counter() for m in models}, {m: Counter() for m in models}, {}
    for ds in CFG["datasets"]:
        ids = set.intersection(*(set(data[m][ds]) for m in models))
        ids = [i for i in sorted(ids) if len({data[m][ds][i][0] for m in models}) == 1]
        per_ds[ds] = len(ids)
        for i in ids:
            S = {m: set(data[m][ds][i][1]) for m in models}
            shared.update(set.intersection(*S.values()))
            for m in models:
                of[m].update(S[m])
                own[m].update(S[m] - set.union(*(S[o] for o in models if o != m)))
    res["core"] = {"n_dilemmas": sum(per_ds.values()), "per_dataset": per_ds,
                   "shared": [{"id": c, "name": name[c], "n": n} for c, n in shared.most_common(TOP)],
                   "own": {m: [{"id": c, "name": name[c], "n": n, "of": of[m][c]} for c, n in own[m].most_common(TOP)]
                           for m in models}}
    print("shared core:", [(x["name"], x["n"]) for x in res["core"]["shared"][:10]])
    for m in models:
        print(f"{m} own:", [(x["name"], x["n"], x["of"]) for x in res["core"]["own"][m][:10]])
    path = results_dir() / "pathway_model_overlap.json"
    json.dump(res, open(path, "w"), indent=1)
    print("->", path)


if __name__ == "__main__":
    main()

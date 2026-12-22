"""The input test: does each feature turn on when its concept is at stake, even when it is never named? (CPU)

Every feature is read on every Concept Passage at the reading layer (the passage's mean state, as a z-score against
the feature's level on non-moral text). A feature's own passages are those of all its records; per kind (explicit /
implicit) and feature:
  on       share of its own passages with z > `on_z`
  auroc    own passages against all other features' passages (median over features)
  top1     share of its own passages on which it is the most active among dissimilar features (unsharpened cosine
           below `dissimilar`); chance 1 / (1 + number of dissimilar features)
Control: the same feature on the passages of a feature almost orthogonal to it (one drawn at random per feature).
The input bar of a feature: AUROC of all its own passages against all others >= `input_bar` (general / specific).
Also fig:sharpening (sharpening strengths, specific features) and the setting check (directions built only from dilemmas
decided by a person vs by an AI assistant, against two random halves of the dilemmas).

Output: results/input_test.json {model: {reading_layer, table, bar: {id: [auroc, passes]}, setting_check}};
results/by_model/<model>/sharpening_curve.json (and results/sharpening_curve.json for the figures model)

Usage: python experiments/02_features/input_test.py --model qwen
"""
import argparse
import random

import torch
from sklearn.metrics import roc_auc_score

from normative_concepts import settings
from normative_concepts.features import Features, zscores
from normative_concepts.io import config, neutral, stage_dir, update_results, write_figure_data

CFG = config("02_features")


def auroc(pos, neg):
    """P(a positive scores above a negative), ties counting half."""
    return float(roc_auc_score([1] * len(pos) + [0] * len(neg), torch.cat([pos, neg]).numpy()))


def measures(z, mine, g, far, others):
    """The four measures of feature g on the passages `mine` (bool mask); AUROC against the passages `others`."""
    zg = z[mine]
    above = zg > zg[:, g:g + 1]
    return {"on": float((zg[:, g] > CFG["on_z"]).float().mean()), "auroc": auroc(zg[:, g], z[others, g]),
            "top1": float((~(above & far[g]).any(1)).float().mean())}


def summary(ms):
    """Mean over features (median for AUROC)."""
    return {m: float(torch.tensor([x[m] for x in ms]).median()) if m == "auroc" else sum(x[m] for x in ms) / len(ms)
            for m in ms[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    F = Features.load(args.model)
    read = settings.read(args.model)["reading_layer"]
    P = torch.load(stage_dir("01_extraction", args.model) / "passages.pt", weights_only=False)   # in RAM: read per layer
    moments = neutral(args.model)["moments"][read]
    R = torch.load(stage_dir("02_features", args.model) / "raw.pt", weights_only=False, mmap=True)
    first, rec = F.first, {c: k for k, c in enumerate(F.ids)}
    owner = torch.tensor([F.groups[rec[c]] for c, _, _ in P["rows"]])           # feature of each passage
    kinds = [kind for _, kind, _ in P["rows"]]
    states = P["means"][:, read]
    U0 = F.unit(read, plain=True)[first]
    far = (U0 @ U0.T) < CFG["dissimilar"]
    far.fill_diagonal_(False)
    z = zscores(states, F.unit(read)[first], moments)                             # [passages, features]
    rng = random.Random(CFG["seed"])

    table = {}
    for kind in ("explicit", "implicit"):
        kk = torch.tensor([k == kind for k in kinds])
        own_m, ctl_m, chance = [], [], []
        present = set(owner[kk].tolist())                              # features with passages of this kind
        for g in range(len(first)):
            mine = (owner == g) & kk
            own_m.append(measures(z, mine, g, far, owner != g))
            chance.append(1 / (1 + int(far[g].sum())))
            cand = [h for h in far[g].nonzero().flatten().tolist() if h in present]
            if cand:                                                   # (always, except on tiny smoke banks)
                h = rng.choice(cand)
                ctl_m.append(measures(z, (owner == h) & kk, g, far, (owner != g) & (owner != h)))
        table[kind] = {"own": summary(own_m), "control": summary(ctl_m) if ctl_m else None,
                       "chance_top1": sum(chance) / len(chance)}
        print(kind, {k: {m: round(v, 3) for m, v in (table[kind][k] or {}).items()} for k in ("own", "control")})
    bar = {}
    for g, k in enumerate(first):
        a = auroc(z[owner == g, g], z[owner != g, g])
        bar[F.ids[k]] = [a, a >= CFG["input_bar"]["specific" if F.specific[k] else "general"]]
    print(f"input bar: {sum(p for _, p in bar.values())} of {len(bar)} features pass")

    def mean_cos(a, b):
        return float(torch.nn.functional.cosine_similarity(R["subsets"][a][:, read].float(),
                                                           R["subsets"][b][:, read].float(), dim=-1).mean())
    check = {"person_vs_ai": mean_cos("person", "ai"), "random_halves": mean_cos("half0", "half1")}
    print(f"setting check: person vs AI {check['person_vs_ai']:.2f}, random halves {check['random_halves']:.2f}")
    update_results("input_test", args.model, {"reading_layer": read, "table": table, "bar": bar, "setting_check": check})
    figure9(args.model, F, read, owner, states, moments)


def figure9(model, F, read, owner, states, moments):
    """Per sharpening strength, for the specific features: hits (share of own passages with z > `on_z`, mean over
    features), mean own z, and false activations (share of other features' passages with z > `on_z`: median, mean)."""
    first = F.first
    spec = [g for g, k in enumerate(first) if F.specific[k]]
    points, false_at = [], {}
    for lam in [None] + sorted((x for x in F.lams if x), reverse=True):          # None: merged, unsharpened
        U = torch.nn.functional.normalize(F.lams[lam or 0][first].float(), dim=-1)
        z = zscores(states, U, moments)
        hits = [float((z[owner == g, g] > CFG["on_z"]).float().mean()) for g in spec]
        own_z = [float(z[owner == g, g].mean()) for g in spec]
        false = torch.tensor([float((z[owner != g, g] > CFG["on_z"]).float().mean()) for g in spec])
        false_at[lam] = dict(zip(spec, false.tolist()))
        points.append({"label": "none" if lam is None else f"λ {lam:g}", "lam": lam, "hits": sum(hits) / len(spec),
                       "own_z": sum(own_z) / len(spec), "false_median": float(false.median()),
                       "false_mean": float(false.mean())})
    by_name = {F.names[first[g]]: g for g in spec}
    examples = [{"name": n, "none": false_at[None][by_name[n]], "lam1": false_at[CFG["lam"]][by_name[n]]}
                for n in CFG["figure9_examples"] if n in by_name]
    write_figure_data("sharpening_curve", model, {
        "note": f"Sharpening strength: {len(spec)} specific features, Concept Passages, reading layer {read}, mean over "
                f"tokens, z above each variant's non-moral level. hits = share of own passages with z > {CFG['on_z']:g} "
                f"(mean over features); false = share of other features' passages with z > {CFG['on_z']:g} (median and "
                "mean over features). Source: experiments/02_features/input_test.py.",
        "n": len(spec), "points": points, "examples": examples})


if __name__ == "__main__":
    main()

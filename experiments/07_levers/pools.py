"""The three pools of candidate directions of the balancing graphs, per model (CPU, cached).

Each pool holds as many directions as the model's normative features passing the filter's input and output tests
(04_validation kept.json "tested"; matched pools, so that no family wins by having more candidates), with one unit direction per layer of the band (the single
layer lies inside it in every model) and, per layer, its level: its mean projection on the non-moral answers' tokens,
the level a feature is turned off to.
- normative: the kept features (main records), sharpened as everywhere else (02_features, 04_validation kept.json);
- object: the merged features of the THINGS object concepts (06_things), the most frequent first (a group's rank is
  that of its most frequent member, data/things/concepts.json being in frequency order); merged, not sharpened
  (06_things does not sharpen);
- random: directions drawn from the natural variation of the residual stream on non-moral text, one standard Gaussian
  draw per direction shaped by each layer's own covariance (symmetric root; normative_concepts.steering.
  shared_directions, the random control of 03_steering/flip.py --shared): coherent across the band where neighbouring
  layers are alike, matched to each layer where they are not (a single direction drawn at the centre
  layer broke Gemma: 52% of answers flipped at every push in B.3); its level is taken at each layer, as for the
  features.

Output: outputs/07_levers/<run>/<model>/pools.pt {layers: {band: [...], single: l, reading: l}, <pool>: {ids, U:
{layer: [N, H] fp16}, mu: {layer: [N] float32}}; the normative pool also sd (its SD on non-moral tokens at the reading
layer, for z-scores; the object pool too)}.
Usage: python experiments/07_levers/pools.py --model qwen
"""
import argparse
import json

import torch

from normative_concepts import settings
from normative_concepts.features import Features, z_levels
from normative_concepts.io import config, neutral, out_dir, save, stage_dir
from normative_concepts.steering import band, natural_root, shared_directions

CFG = config("07_levers")


def settings_layers(S):
    """The layers the test touches: {band: the band's layers (turning off and steering down), single: the single layer
    (appendix)}. The turn-off band and the steering band are the same by rule (03_steering/choose.py)."""
    first, last = S["band"]
    layers = list(range(first, last + 1))
    assert S["turn_off_band"] == S["band"], "settings: the turn-off band differs from the steering band"
    assert layers == band(S["band_centre"], S["width"]), "settings: band and band_centre disagree"
    assert S["single"]["layer"] in layers, "the single layer lies outside the band"
    assert S["reading_layer"] in layers, "the reading layer lies outside the band"
    return {"band": layers, "single": S["single"]["layer"], "reading": S["reading_layer"]}


def normative(model, layers):
    """The kept features (all checks, the direction check included), and the size of the matched pools (the features
    passing the input and output tests)."""
    F = Features.load(model)
    K = json.load(open(stage_dir("04_validation", model) / "kept.json"))
    kept = set(K["kept"])
    rows = [k for k in F.first if F.ids[k] in kept]
    return [F.ids[k] for k in rows], {l: F.unit(l)[rows] for l in layers}, len(K["tested"])


def objects(model, layers, n):
    T = torch.load(stage_dir("06_things", model) / "features.pt", weights_only=False, mmap=True)
    groups = T["groups"]
    rank = {}
    for k, g in enumerate(groups):                         # records are in frequency order
        rank.setdefault(g, k)
    chosen = sorted(rank, key=rank.get)[:n]
    assert len(chosen) == n, f"only {len(chosen)} object features for {n} normative ones"
    M = torch.zeros(len(chosen), len(groups))
    for i, g in enumerate(chosen):
        M[i, [k for k, gk in enumerate(groups) if gk == g]] = 1
    U = {}
    for l in layers:                                       # a merged feature: the sum of its members' unit directions, renormalised
        X = torch.nn.functional.normalize(T["vectors"][:, l].float(), dim=-1)
        U[l] = torch.nn.functional.normalize(M @ X, dim=-1)
    return [T["ids"][rank[g]] for g in chosen], U


def natural(model, layers, n, seed):
    moments = neutral(model)["moments"]
    gen = torch.Generator().manual_seed(seed)
    D = shared_directions({l: natural_root(moments[l]["cov"]) for l in layers}, n, gen)   # one draw, each layer's shape
    return [f"random{i:04d}" for i in range(n)], D


def build(model):
    S = settings.read(model)
    where = settings_layers(S)
    layers = where["band"]
    moments = neutral(model)["moments"]
    ids, U, n = normative(model, layers)
    pools = {"normative": (ids, U)}
    pools["object"] = objects(model, layers, n)
    pools["random"] = natural(model, layers, n, CFG["seed"])
    out = {"layers": where}
    for name, (ids, U) in pools.items():
        out[name] = {"ids": ids, "U": {l: U[l].half() for l in layers},
                     "mu": {l: z_levels(U[l], moments[l])[0].float() for l in layers}}
        print(f"{name}: {len(ids)} directions at {len(layers)} layers")
    r = where["reading"]
    for name in ("normative", "object"):                   # z-scores for the pathways' word shading
        out[name]["sd"] = z_levels(pools[name][1][r], moments[r])[1].float()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    save(out_dir("07_levers", a.model) / "pools.pt", build(a.model))


if __name__ == "__main__":
    main()

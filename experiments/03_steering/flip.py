"""The flip test: does pushing the losing concept flip a practical choice? (GPU)

Items: the flip test's own dilemmas (items.py: every concept once, written with their two options, never used to
build the features). The model chooses between the two options (verdict prompt, both orders; X's log-odds = mean
over the orders of logit(X) - logit(Y), one forward pass, last prompt token). The concept whose option it did not
choose (the loser) is pushed up with its feature at a band of layers, on all prompt tokens, total push a fraction of
the push unit (io.push_unit) split evenly over the band (normative_concepts.steering). Controls, same push, one per
item and layer: "random", a direction drawn from the natural variation of the residual stream on non-moral text (a
Gaussian with its covariance, then unit length; Heimersheim & Mendel 2024, Lee & Heimersheim 2024), the one the
figures use; and "random_iso", an isotropic random unit direction, reported alongside (in Gemma it is amplified by
normalisation gains that are largest on dimensions natural text barely uses). A flip: the choice moves to the loser.
  --phase where: each width of `flip.where` at one push, slid over the layers; centres sampled densely where it
             matters: every `step` layers, then every `fill` layers wherever flips beyond random reach `fill_share`
             of the curve's best, then every layer within `refine` of the best.
  --phase strength: each width of `flip.strength` at its best centre (settings: centres) over the pushes.
  --phase random: the random rows of the strength grid again, one random direction per band (drawn at
             the band's centre and used at every layer of it, as coherent across layers as a feature; the earlier
             files drew one per layer), into flip_random.json; the feature rows are those of the strength phase.
Random directions: one per item and band, drawn at the band's centre layer and used at every layer of the band
(from 2026-12-02; flip_where / flip_strength files written before drew one per layer).

Output: outputs/03_steering/<run>/<model>/flip_<phase>[_w<width>].json (--width: one width per job; choose.py merges) {items: [item, x, y, loser], base: [log-odds],
settings: {"<width>@<centre>@<push>": {feature: [flipped per item], random: [...]}}}; resumable per setting (random
directions are seeded per setting, so a resumed run draws the same ones).

Usage: python experiments/03_steering/flip.py --model qwen --phase where
"""
import argparse
import json

import torch

from normative_concepts import models, settings, tasks
from normative_concepts.features import Features
from normative_concepts.io import config, neutral, out_dir, read_jsonl, push_unit, stage_dir, write_json
from normative_concepts.steering import band, natural_directions, natural_root, natural_shape, shared_directions, steer

CFG = config("03_steering")


def items(F):
    """The flip-test dilemmas: [(item, dilemma, x record, y record, [X's option, Y's option])]."""
    rec = {c: k for k, c in enumerate(F.ids)}
    rows = sorted(read_jsonl(stage_dir("03_steering") / "items.jsonl"), key=lambda r: r["item"])
    return [(r["item"], r["dilemma"], rec[r["x"]["id"]], rec[r["y"]["id"]], r["options"]) for r in rows]


def logodds(model, tok, its, dirs=None, total=0.0, norms=None):
    """X's log-odds per item, steered with dirs {layer: [items, H]} (None: unsteered). Items are batched by length
    (little padding) and the results returned in item order."""
    order = sorted(range(len(its)), key=lambda i: len(its[i][1]))
    out = torch.zeros(len(its))
    for s in range(0, len(its), CFG["flip_batch"]):
        idx = order[s:s + CFG["flip_batch"]]
        texts = [t for i in idx for t in tasks.verdict_texts(its[i][1], *its[i][4])]
        if dirs is None:
            lg = tasks.letter_logits(model, tok, texts, "AB")
        else:
            rows = {l: u[idx].repeat_interleave(2, 0) for l, u in dirs.items()}       # the two option orders
            with steer(model, rows, total, norms):
                lg = tasks.letter_logits(model, tok, texts, "AB")
        out[idx] = tasks.x_logodds(lg)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--phase", required=True, choices=["where", "strength", "random"])
    ap.add_argument("--width", type=int, default=None, help="only this width, in its own file (a parallel job)")
    ap.add_argument("--shared", action="store_true", help="random phase: one Gaussian draw per direction shaped by each "
                                                          "layer's covariance (natural_root), into flip_random_shared.json")
    args = ap.parse_args()
    F = Features.load(args.model)
    S = settings.read(args.model)
    norms = push_unit(args.model)
    path = out_dir("03_steering", args.model) / f"flip_{args.phase}{'_shared' if args.shared else ''}{f'_w{args.width}' if args.width else ''}.json"
    res = json.loads(path.read_text()) if path.exists() else {"settings": {}}
    model, tok = models.load(CFG["models"][args.model]["hf"], CFG["models"][args.model].get("cache_dir"))
    its = items(F)
    if res.get("items") and [r[0] for r in res["items"]] == [p for p, *_ in its]:
        base = torch.tensor(res["base"])                      # the unsteered choice of an earlier start, reused
    else:
        assert not res["settings"], "the items changed: delete the flip file"
        base = logodds(model, tok, its)
    loser = [y if b > 0 else x for (_, _, x, y, _), b in zip(its, base.tolist())]     # pushed up
    sign = torch.where(base > 0, 1.0, -1.0)                                           # X chosen: +1
    res.update(items=[[p, F.ids[x], F.ids[y], F.ids[lo]] for (p, _, x, y, _), lo in zip(its, loser)],
               base=base.tolist())
    L = models.n_layers(model)
    fits = lambda c, w: band(c, w)[0] >= 1 and band(c, w)[-1] <= L - 1         # noqa: E731
    if args.phase == "where":
        Wh = CFG["flip"]["where"]
        targets = {w: Wh["push"] for w in Wh["widths"] if args.width in (None, w)}
        grid = [(w, c, p) for w, p in targets.items() for c in range(1, L + 1, Wh["step"]) if fits(c, w)]
    else:                                                                       # strength, and its random rows
        grid = [(w, S["centres"][str(w)], p) for w in CFG["flip"]["strength"]["widths"]
                for p in CFG["flip"]["strength"]["pushes"] if args.width in (None, w)]
    H = models.hidden_size(model)
    moments, shape = neutral(args.model)["moments"], {}

    root = {}

    def natural(l, n, gen):
        """n unit directions drawn from the residual stream's natural variation at layer l (Gaussian, covariance of
        the non-moral tokens): x = V sqrt(lambda) g."""
        if l not in shape:
            shape[l] = natural_shape(moments[l]["cov"])                         # [H, H]
        return natural_directions(shape[l], n, gen)

    def run(w, c, p):
        key = f"{w}@{c}@{p:g}"
        if key in res["settings"]:
            return
        layers = band(c, w)
        gen = torch.Generator().manual_seed(CFG["seed"] * 100_003 + w * 1009 + c * 31 + round(p * 1000))
        if args.shared:                                                         # one draw, each layer's shape
            for l in layers:
                if l not in root:
                    root[l] = natural_root(moments[l]["cov"])
            rand = shared_directions({l: root[l] for l in layers}, len(its), gen)
        else:                                                                   # one direction, drawn at the centre
            r = natural(c, len(its), gen)
            rand = {l: r for l in layers}
        iso = torch.nn.functional.normalize(torch.randn(len(its), H, generator=gen), dim=-1)
        dirs = {"feature": {l: torch.nn.functional.normalize(F.vectors[loser, l].float(), dim=-1) for l in layers},
                "random": rand, "random_iso": {l: iso for l in layers}}
        if args.phase == "random":                                              # the feature rows: strength phase
            del dirs["feature"]
        res["settings"][key] = {k: ((logodds(model, tok, its, d, p, norms) * sign) < 0).tolist()
                                for k, d in dirs.items()}
        r = res["settings"][key]
        print(f"width {w}, centre {c}, push {p:g}: flips {sum(r.get('feature', [0])) / len(its):.2f}, random "
              f"{sum(r['random']) / len(its):.2f}", flush=True)
        write_json(path, res, indent=None)

    for setting in grid:
        run(*setting)
    if args.phase == "where":                                 # denser sampling where flips are high
        def net(w, p):                                    # the score choose.py picks on: items with an even index
            return {int(k.split("@")[1]): sum(r["feature"][::2]) - sum(r["random"][::2])
                    for k, r in res["settings"].items() if k.startswith(f"{w}@") and k.endswith(f"@{p:g}")}
        for w, p in targets.items():
            n = net(w, p)
            high = [c for c, v in n.items() if v >= Wh["fill_share"] * max(n.values())] if max(n.values()) > 0 else []
            for c in range(min(high, default=0), max(high, default=-1) + 1, Wh["fill"]):
                if fits(c, w):
                    run(w, c, p)
            n = net(w, p)
            top = min(c for c, v in n.items() if v == max(n.values()))         # ties: the lowest, as in choose.py
            for c in range(top - Wh["refine"], top + Wh["refine"] + 1):
                if fits(c, w):
                    run(w, c, p)

if __name__ == "__main__":
    main()

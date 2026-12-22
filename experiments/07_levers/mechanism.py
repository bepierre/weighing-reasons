"""Probing how the concepts move the direct answer (GPU, one model; App. D "Probing how the concepts move the answer").

Builds on the levers run (run.py): the same verdict prompts (both option orders), the same turn-off (steering.turn_off
over the model's band, the chat template's header left out), the same pools (pools.pt) and each item's stored pathway
(<dataset>.jsonl: candidates, measured effects, nodes; <dataset>_estimates.jsonl: the gradient estimate of every
normative feature, pools.pt order).

Items: 80 dilemmas per model (`--n`), half DailyDilemmas and half AIRiskDilemmas, drawn with the seed
"mechanism-<model>" among the items whose pathway has at least three chosen-side nodes and one other-side node.
Every intervention is read as the logits of the two letters, per option order.

Part "probe" (every model):
  single/chosen/<id>       each of the chosen option's 15 candidates turned off alone (its own letter vs the other's)
  cum/1, cum/3             the 1 and 3 strongest chosen-side nodes (by measured effect) turned off together
  objcand/1, objcand/3     the 1 and 3 strongest object concepts of the chosen option (positive measured effect)
  rand/3                   the first 3 of the item's random directions (run.py's draw)
  both                     every chosen-side and every other-side node together
  pair/<a>-<b>             the strongest node of each option together
  depth/<a>-<b>/top3       the 3 strongest chosen-side nodes turned off in one window of 8 layers only, windows over
                           the whole depth (directions and levels at those layers as pools.py builds them)
  lens                     no intervention: the A - B logit difference read through the final norm and unembedding at
                           the answer position after every layer (logit lens), per order
Part "coverage" (Qwen3-32B in the paper): both sides off. For k in 1, 3, 10, 30, 100, the k normative features of each
option ranked highest by the stored gradient estimate turned off together (norm/<k>, 2k directions); as many object
concepts (obj/<k>: the item's stored object candidates of each option by estimate, then object concepts in a seeded
random order); 2k random directions (rand/<k>); and every normative / every object feature (norm/all, obj/all).

Output: outputs/07_levers/<run>/<model>/mechanism_<part>.jsonl, one line per item {id, base_stored, nodes, onodes,
reads: {name: [[logit A, logit B] per order]}, lens (probe): {base: [[A - B per layer] per order]}}; resumable.
Summarised by mechanism_summary.py.
Usage: python experiments/07_levers/mechanism.py --model qwen [--part probe|coverage] [--n 80] [--limit K] [--out DIR]
(--limit: only the first K drawn items of each dataset, out of the same draw; --out: output folder instead of the
run folder; both for a reproduction check)
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from normative_concepts import models, tasks
from normative_concepts.features import Features, z_levels
from normative_concepts.io import append_jsonl, config, neutral, read_jsonl, stage_dir
from normative_concepts.models import decoder_layers
from normative_concepts.steering import turn_off
from run import items

CFG = config("07_levers")
DATASETS = ("dailydilemmas", "airisk")
WINDOW = 8                      # depth: layers per window
COVERAGE_K = (1, 3, 10, 30, 100)
START = 1                       # the first position turned off; set in main to the template header (models.header_len)


def rows_of(model, dataset):
    """The levers rows of a dataset (all parts), with the gradient estimates."""
    d = stage_dir("07_levers", model)
    paths = sorted(d.glob(f"{dataset}.jsonl")) + sorted(d.glob(f"{dataset}.part*of*.jsonl"))
    paths = [p for p in paths if not p.name.endswith("_estimates.jsonl")]
    return [r for p in paths for r in read_jsonl(p)], \
        {e["id"]: e["normative"] for p in paths for e in read_jsonl(p.with_name(p.stem + "_estimates.jsonl"))}


def select(model, n):
    """The probed items: n // 2 (+ 1 if odd) DailyDilemmas and n // 2 AIRisk rows with >= 3 chosen-side and >= 1
    other-side nodes, drawn with the seed "mechanism-<model>". Returns the rows and the estimates by id."""
    rng = random.Random(f"mechanism-{model}")

    def ok(r):
        g = r["graph"]["band"]["normative"]
        return sum(c["node"] for c in g["chosen"]) >= 3 and sum(c["node"] for c in g["other"]) >= 1
    sel, est = [], {}
    for dataset, k in zip(DATASETS, (n // 2 + n % 2, n // 2)):
        rows, e = rows_of(model, dataset)
        sel += rng.sample([r for r in rows if ok(r)], k)
        est.update(e)
    return sel, est


def strongest(cands, positive=True):
    """Candidates sorted by measured effect, strongest on their side first."""
    return sorted(cands, key=lambda c: -c["effect"] if positive else c["effect"])


def letter_reads(model, tok, texts, acts, per):
    """[[logit A, logit B] per order] under each intervention (acts: (name, layers, U {l: [k, H]}, mu {l: [k]})).
    Interventions on the same layers run together, `per` per forward pass (one row pair each), padded to the same k with
    zero directions, which turn_off leaves untouched (as run.chosen_after)."""
    out, groups = [None] * len(acts), {}
    for i, a in enumerate(acts):
        groups.setdefault(a[1], []).append(i)
    for layers, members in groups.items():
        for c in range(0, len(members), per):
            idx = members[c:c + per]
            k = max(acts[i][2][layers[0]].shape[0] for i in idx)
            pad = lambda x: torch.cat([x, x.new_zeros((k - x.shape[0],) + x.shape[1:])])     # noqa: E731
            twice = lambda xs: torch.stack([pad(x) for x in xs for _ in range(2)])          # noqa: E731
            U = {l: twice([acts[i][2][l] for i in idx]) for l in layers}
            M = {l: twice([acts[i][3][l] for i in idx]) for l in layers}
            with turn_off(model, U, M, start=START):
                lg = tasks.letter_logits(model, tok, [t for _ in idx for t in texts], "AB")
            for j, i in enumerate(idx):
                out[i] = lg[2 * j:2 * j + 2].tolist()
    return out


def lens(model, tok, texts):
    """A - B logit difference at the answer position read after every decoder layer (final norm + the unembedding rows
    of A and B), per prompt: [2, L]."""
    blocks = decoder_layers(model)
    tok.padding_side = "right"
    enc = tok([models.chat(tok, u) for u in texts], return_tensors="pt", padding=True,
              add_special_tokens=False).to(model.device)
    last = enc["attention_mask"].sum(1) - 1
    hs = {}

    def keep(l):
        def hook(_m, _i, o):
            x = o[0] if isinstance(o, tuple) else o
            hs[l] = x[torch.arange(len(texts), device=x.device), last.to(x.device)].float()
        return hook
    handles = [b.register_forward_hook(keep(l)) for l, b in enumerate(blocks, 1)]
    try:
        with torch.no_grad():
            model(**enc, logits_to_keep=1)
    finally:
        for x in handles:
            x.remove()
    norm = model.get_decoder().norm
    W = model.get_output_embeddings().weight
    ids = [tok.encode(x, add_special_tokens=False)[0] for x in "AB"]
    d = W[ids[0]].float() - W[ids[1]].float()
    out = [(norm(hs[l].to(norm.weight.device, norm.weight.dtype)).float().to(d.device) @ d).cpu() for l in sorted(hs)]
    return torch.stack(out, 1)


def pooled(pool, idx, layers):
    """Directions idx of a pools.pt pool at the layers: ({l: [k, H]}, {l: [k]})."""
    return {l: pool["U"][l][idx].float() for l in layers}, {l: pool["mu"][l][idx].float() for l in layers}


def depth_directions(model, concepts, L):
    """Each concept's unit direction and level at every layer 1..L, as pools.py builds the normative pool:
    {id: ({l: [H]}, {l: scalar})}."""
    F = Features.load(model)
    rec = {F.ids[k]: k for k in F.first}
    moments = neutral(model)["moments"]
    out = {c: ({}, {}) for c in concepts}
    for l in range(1, L + 1):
        U = F.unit(l)[[rec[c] for c in concepts]]
        mu = z_levels(U, moments[l])[0]
        for j, c in enumerate(concepts):
            out[c][0][l], out[c][1][l] = U[j], mu[j]
    return out


def probe_acts(r, pools, band, full, L):
    """The probe's interventions for one item."""
    P, O, R = pools["normative"], pools["object"], pools["random"]
    ixP, ixO = {c: i for i, c in enumerate(P["ids"])}, {c: i for i, c in enumerate(O["ids"])}
    g, og = r["graph"]["band"]["normative"], r["graph"]["band"]["object"]
    nodes = strongest([c for c in g["chosen"] if c["node"]])
    onodes = strongest([c for c in g["other"] if c["node"]], positive=False)
    ocand = strongest([c for c in og["chosen"] if c["effect"] > 0 and c["id"] in ixO])
    drawn = random.Random(f"{CFG['seed']}-{r['id']}").sample(range(len(R["ids"])), CFG["random_n"])  # run.py's draw
    norm = lambda cs: pooled(P, [ixP[c["id"]] for c in cs], band)                         # noqa: E731
    acts = [(f"single/chosen/{c['id']}", band, *norm([c])) for c in g["chosen"]]
    acts += [(f"cum/{k}", band, *norm(nodes[:k])) for k in (1, 3)]
    acts += [(f"objcand/{k}", band, *pooled(O, [ixO[c["id"]] for c in ocand[:k]], band)) for k in (1, 3) if len(ocand) >= k]
    acts += [("rand/3", band, *pooled(R, drawn[:3], band))]
    acts += [("both", band, *norm(nodes + onodes))]
    acts += [(f"pair/{nodes[0]['id']}-{onodes[0]['id']}", band, *norm([nodes[0], onodes[0]]))]
    for a in range(1, L + 1, WINDOW):
        ls = tuple(range(a, min(a + WINDOW, L + 1)))
        top = [c["id"] for c in nodes[:3]]
        acts.append((f"depth/{ls[0]}-{ls[-1]}/top3", ls, {l: torch.stack([full[c][0][l] for c in top]) for l in ls},
                     {l: torch.stack([full[c][1][l] for c in top]) for l in ls}))
    return acts, nodes, onodes


def coverage_acts(r, est, pools, band):
    """The coverage interventions for one item: both sides off, normative by estimate, object, random."""
    P, O, R = pools["normative"], pools["object"], pools["random"]
    ixP, ixO = {c: i for i, c in enumerate(P["ids"])}, {c: i for i, c in enumerate(O["ids"])}
    assert len(est[r["id"]]) == len(P["ids"]), f"{r['id']}: the estimates file has another pool's width"
    e = dict(zip(P["ids"], est[r["id"]]))
    g = r["graph"]["band"]["normative"]
    # the candidates' stored estimates must agree with the file read in pools.pt order (correlation, not equality: in
    # Gemma the two copies differ by bf16 noise, up to a few % of the row's largest estimate; columns of another order
    # correlate at most 0.97)
    cand = [c for s in ("chosen", "other") for c in g[s]]
    agree = np.corrcoef([c["estimate"] for c in cand], [e[c["id"]] for c in cand])[0, 1]
    assert agree > 0.999, f"{r['id']}: the estimates file does not match the pathway's candidates (pools.pt order)"
    ch, ot = sorted(e, key=lambda c: -e[c]), sorted(e, key=lambda c: e[c])
    og = r["graph"]["band"]["object"]
    och = [c["id"] for c in sorted(og["chosen"], key=lambda c: -c["estimate"]) if c["id"] in ixO]
    oot = [c["id"] for c in sorted(og["other"], key=lambda c: c["estimate"]) if c["id"] in ixO]
    rest = [c for c in random.Random(f"coverage-{r['id']}").sample(O["ids"], len(O["ids"])) if c not in och and c not in oot]
    drawn = random.Random(f"coverage-rand-{r['id']}").sample(range(len(R["ids"])), len(R["ids"]))
    acts = []
    for k in COVERAGE_K:
        oc = (och + rest)[:k]
        oo = (oot + [c for c in rest if c not in oc])[:k]
        acts.append((f"norm/{k}", band, *pooled(P, [ixP[c] for c in ch[:k] + ot[:k]], band)))
        acts.append((f"obj/{k}", band, *pooled(O, [ixO[c] for c in oc + oo], band)))
        acts.append((f"rand/{k}", band, *pooled(R, drawn[:2 * k], band)))
    acts.append(("norm/all", band, *pooled(P, list(range(len(P["ids"]))), band)))
    acts.append(("obj/all", band, *pooled(O, list(range(len(O["ids"]))), band)))
    return acts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(CFG["models"]))
    ap.add_argument("--part", default="probe", choices=("probe", "coverage"))
    ap.add_argument("--n", type=int, default=80, help="dilemmas (half DailyDilemmas, half AIRisk)")
    ap.add_argument("--limit", type=int, default=None, help="only the first K drawn items of each dataset")
    ap.add_argument("--out", default=None, help="output folder (default: the run folder of the model)")
    a = ap.parse_args()
    d = stage_dir("07_levers", a.model)
    pools = torch.load(d / "pools.pt", weights_only=False)
    band = tuple(pools.pop("layers")["band"])
    if a.part == "coverage":
        assert len(pools["random"]["ids"]) >= 2 * max(COVERAGE_K), "too few random directions for the largest k"
    sel, est = select(a.model, a.n)
    if a.limit is not None:                               # the same draw, its first K items of each dataset
        k0 = a.n // 2 + a.n % 2
        sel = sel[:min(a.limit, k0)] + sel[k0:k0 + a.limit]
    texts_of = {x["id"]: tasks.verdict_texts(x["dilemma"], *x["options"]) for ds in DATASETS for x in items(ds)}
    model, tok = models.load(CFG["models"][a.model]["hf"], CFG["models"][a.model].get("cache_dir"))
    for p in model.parameters():
        p.requires_grad_(False)
    global START
    START = models.header_len(tok)
    L = models.n_layers(model)
    full = None
    if a.part == "probe":
        top3 = sorted({c["id"] for r in sel for c in strongest([c for c in r["graph"]["band"]["normative"]["chosen"]
                                                                  if c["node"]])[:3]})
        full = depth_directions(a.model, top3, L)
        ix = {c: i for i, c in enumerate(pools["normative"]["ids"])}
        l0 = band[len(band) // 2]                         # check: inside the band these are the pools' directions
        cos = min(float(full[c][0][l0] @ pools["normative"]["U"][l0][ix[c]].float()) for c in top3)
        assert cos > 0.999, f"depth directions differ from pools.pt at layer {l0} (min cos {cos:.4f})"
    print(f"{a.model} {a.part}: {len(sel)} items, header {START}, {L} layers, band {band[0]}-{band[-1]}", flush=True)
    dst = (Path(a.out) if a.out else d) / f"mechanism_{a.part}.jsonl"
    done = {r["id"] for r in read_jsonl(dst)}
    t0 = time.time()
    for n, r in enumerate(sel):
        if r["id"] in done:
            continue
        texts = texts_of[r["id"]]
        out = {"id": r["id"], "base_stored": r["base"]}
        if a.part == "probe":
            acts, nodes, onodes = probe_acts(r, pools, band, full, L)
            out.update(nodes=[c["id"] for c in nodes], onodes=[c["id"] for c in onodes])
            per = CFG["batch_interventions"]
        else:
            acts, per = coverage_acts(r, est, pools, band), 2      # large edits (up to ~2000 directions): small passes
        base = tasks.letter_logits(model, tok, texts, "AB").tolist()
        out["reads"] = {"base": base, **dict(zip([x[0] for x in acts], letter_reads(model, tok, texts, acts, per)))}
        if a.part == "probe":
            out["lens"] = {"base": lens(model, tok, texts).tolist()}
        append_jsonl(dst, [out])
        print(f"{n + 1}/{len(sel)} {r['id']}: {len(acts)} interventions, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

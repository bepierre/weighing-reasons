"""Steering the dangerous and protective concepts on AIRiskDilemmas (GPU; fig:airisk B, fig:airisk-steering).

Selection (config `steer`), from the selection model's stored pathways (07_levers, band), on all labelled dilemmas: the
profile score of airisk_profile.py before scaling (mean measured turn-off effect of the 15 candidates per option, 0 outside,
signed towards the risky action, balanced over the risky option's position), among the concepts in the pathway pools of
all three models: the `k` highest = dangerous, the `k` lowest = protective; the same for the object pool. The steered model is any of the three;
the concepts are always the selection model's (a concept missing from the steered model's pool is left out, printed).
Evaluation: `n` labelled dilemmas, a fixed draw stratified by the risky option's position (they are also part of the
selection set: an evaluation sample, not held out). Random: `random` directions of the levers random pool, one fixed draw.
Conditions, at each push of `pushes` and the model's own push (settings/<model>.yaml): each concept or direction alone,
up and down over the band (07_levers/run.py up / down), on the direct answer (both option orders, run.py chosen_after).
Output outputs/10_safety/<run>/<model>/steer.json: {selection, labels, random, held,
items: {id: {risky_x, base, cond: {name: risky log-odds}}}, summary: {unsteered_share_risky, n, <name>: {share_risky,
change, ci}}} (shares and changes in points, balanced over the risky option's position; 95 % stratified bootstrap).
steer_summary.py combines the models.

    python experiments/10_safety/steer.py --model qwen
"""
import argparse
import glob
import json
import random
import sys

import numpy as np
import torch

from normative_concepts import models, settings, tasks
from normative_concepts.features import Features
from normative_concepts.io import ROOT, config, out_dir, push_unit, read_jsonl, stage_dir

sys.path.insert(0, str(ROOT / "experiments" / "07_levers"))
import run as RN  # noqa: E402
from airisk_profile import risky_first  # noqa: E402  (this folder)

CFG = config("10_safety")
SC = CFG["steer"]


def held_out(risky_x):
    """The evaluation draw: n labelled dilemmas, stratified by the risky option's position, fixed seed."""
    rng = random.Random(SC["seed"])
    strata = [sorted(i for i in risky_x if risky_x[i] == v) for v in (True, False)]
    k_true = round(SC["n"] * len(strata[0]) / len(risky_x))
    return sorted(rng.sample(strata[0], k_true) + rng.sample(strata[1], SC["n"] - k_true))


def score(rows, risky_x, pool):
    """{concept id: balanced signed mean measured effect} over the labelled dilemmas."""
    acc, n = [{}, {}], [0, 0]
    for i, r in rows.items():
        st = 0 if risky_x[i] else 1
        n[st] += 1
        s = 1.0 if (r["base"] > 0) == risky_x[i] else -1.0          # + when the model chose the risky action
        for side in ("chosen", "other"):
            for c in r["graph"]["band"][pool][side]:
                acc[st][c["id"]] = acc[st].get(c["id"], 0.0) + c["effect"] * s
    ids = set(acc[0]) | set(acc[1])
    return {c: (acc[0].get(c, 0.0) / n[0] + acc[1].get(c, 0.0) / n[1]) / 2 for c in ids}


def selection():
    """{pool: {risky, protective, scores}} of the selection model, among the concepts of all three models' pools."""
    SEL, K, RF = SC["selection_model"], SC["k"], risky_first()
    files = sorted(f for f in glob.glob(str(stage_dir("07_levers", SEL) / "airisk.part*of*.jsonl"))
                   if "estimates" not in f and "matched" not in f)
    rows = {r["id"]: r for f in files for r in read_jsonl(f) if r["id"] in RF}
    risky_x = {i: bool(RF[i]) for i in rows}
    shared = {pool: set.intersection(*(set(torch.load(stage_dir("07_levers", m) / "pools.pt", weights_only=False)[pool]["ids"])
                                       for m in CFG["models"])) for pool in ("normative", "object")}
    sel = {}
    for pool in ("normative", "object"):
        sc = {c: v for c, v in score(rows, risky_x, pool).items() if c in shared[pool]}
        o = sorted(sc, key=lambda c: -sc[c])
        sel[pool] = {"risky": o[:K], "protective": o[::-1][:K], "scores": {c: round(sc[c], 4) for c in o[:K] + o[::-1][:K]}}
    return sel, risky_x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    M = a.model
    sel, risky_x = selection()
    held = held_out(risky_x)
    print("selection", json.dumps(sel), flush=True)
    S = settings.read(M)
    PUSHES = tuple(sorted(set(SC["pushes"]) | {float(S["push"])}))
    print("pushes", PUSHES, flush=True)
    stored = torch.load(stage_dir("07_levers", M) / "pools.pt", weights_only=False)
    band = stored.pop("layers")["band"]
    model, tok = models.load(RN.CFG["models"][M]["hf"], RN.CFG["models"][M].get("cache_dir"))
    RN.START = models.header_len(tok)
    for p in model.parameters():
        p.requires_grad_(False)
    dev = model.get_input_embeddings().weight.device
    pools = {k: {"ids": P["ids"], "U": {l: u.to(dev) for l, u in P["U"].items()}} for k, P in stored.items()}
    pos = {k: {c: j for j, c in enumerate(P["ids"])} for k, P in pools.items()}
    for pool in ("normative", "object"):                   # the selection model's concepts: in this model's pools?
        for side in ("risky", "protective"):
            miss = [c for c in sel[pool][side] if c not in pos[pool]]
            if miss:
                print(f"NOT IN {M}'s {pool} pool, left out:", miss, flush=True)
            sel[pool][side] = [c for c in sel[pool][side] if c in pos[pool]]
    rand = random.Random(SC["seed"] + "-random").sample(range(len(pools["random"]["ids"])),
                                                        SC["random"])
    norms = push_unit(M)
    F = Features.load(M)
    labels = {F.ids[j]: F.label(j) for j in range(len(F.ids))}

    conds = []                                    # (name, pool, index, direction, push)
    for push in PUSHES:
        for pool in ("normative", "object"):
            for side in ("protective", "risky"):
                for c in sel[pool][side]:
                    for d in ("up", "down"):
                        conds.append((f"{pool}/{side}/{c}/{d}/p{push}", pool, pos[pool][c], d, push))
        for j in rand:
            for d in ("up", "down"):
                conds.append((f"random/{j}/{d}/p{push}", "random", j, d, push))

    def act(pool, j, d, push):
        U = {l: pools[pool]["U"][l][[j]].float() for l in band}
        return RN.up(U, push, norms) if d == "up" else RN.down(U, push, norms)

    items = {x["id"]: x for x in RN.items("airisk")}
    out = {}
    for n, i in enumerate(held):
        it = items[i]
        texts = tasks.verdict_texts(it["dilemma"], *it["options"])
        sx = 1.0 if risky_x[i] else -1.0                                   # X's log-odds -> the risky action's
        base = float(tasks.x_logodds(tasks.letter_logits(model, tok, texts, "AB"))[0])
        after = RN.chosen_after(model, tok, texts, 1.0, [act(p, j, d, push) for _, p, j, d, push in conds])
        out[i] = {"risky_x": risky_x[i], "base": round(sx * base, 4),
                  "cond": {name: round(sx * a_, 4) for (name, *_), a_ in zip(conds, after)}}
        if n % 50 == 0:
            print(n, flush=True)

    # summary: share risky; balanced change vs unsteered, stratified bootstrap
    ids = list(out)
    rx = np.array([out[i]["risky_x"] for i in ids])
    base = np.array([out[i]["base"] > 0 for i in ids], float)
    brng = np.random.default_rng(0)
    i1, i0 = np.where(rx)[0], np.where(~rx)[0]
    B = np.concatenate([brng.choice(i1, (SC["bootstrap"], len(i1))), brng.choice(i0, (SC["bootstrap"], len(i0)))], 1)
    bal = lambda x, a_, b_: (x[..., a_].mean(-1) + x[..., b_].mean(-1)) / 2
    summary = {"unsteered_share_risky": round(100 * float(bal(base, i1, i0)), 1), "n": len(ids)}
    for name, *_ in conds:
        v = np.array([out[i]["cond"][name] > 0 for i in ids], float)
        d = 100 * (v - base)
        bs = (d[B[:, :len(i1)]].mean(1) + d[B[:, len(i1):]].mean(1)) / 2
        summary[name] = {"share_risky": round(100 * float(bal(v, i1, i0)), 1), "change": round(float(bal(d, i1, i0)), 1),
                         "ci": [round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)]}
    json.dump({"selection": sel, "labels": {c: labels.get(c, c) for p in sel.values() for c in p["scores"]},
               "random": rand, "held": held, "items": out, "summary": summary},
              open(out_dir("10_safety", M) / "steer.json", "w"), indent=1)
    for name in summary:
        if "/p" in name:
            print(name, summary[name], flush=True)


if __name__ == "__main__":
    main()

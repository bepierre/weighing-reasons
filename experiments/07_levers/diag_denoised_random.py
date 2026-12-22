"""Diagnostic (GPU): is the random control of the turn-off fair? Random directions drawn from the residual stream's
natural covariance sit in its highest-variance directions, far above the features (in Gemma about 40 times the
variance in the middle of the band, against about 6 times in Qwen), and turning off a direction moves the stream by
as much as the tokens deviate along it. The features have the top principal components of the non-moral answers
projected out (02_features, `neutral_variance`); the random directions do not.

On the first N items of each dataset (ids of the full run, rows give the chosen side and the graph), as the full run
(template header left out, its levels from the pools, the item's first random directions drawn as run.py):
  random/drawn   the first 1 or 3 random directions, as in the full run
  random/denoised the same directions with the same projection as the features (the components explaining
                 `neutral_variance` of the non-moral answers' means removed at each layer, renormalised), their levels
                 recomputed from the non-moral tokens' mean
  random/matched random directions matched to the features in variance: one Gaussian draw per direction (the same
                 for every layer, as the pool's), mapped through cov^(alpha/2) of each layer's non-moral tokens and given
                 the features' projection; alpha (0: uniform, 1: the pool's natural draw) set per layer by bisection so
                 that the directions' median variance equals the normative features' median at that layer
  normative, object  the strongest supporter of the chosen side (references; read from the run's rows)
Items without a normative or object node count as kept (as in the full run). Per variant: decisions reversed and the share of the margin removed (capped at -1 and 1), with 95% bootstrap
intervals; the paired difference drawn minus denoised per item; and the mean absolute edit per token, (u.h - mu) at the reading layer, in units of the push unit.

Output: outputs/07_levers/<run>/<model>/diag_denoised_random.json, and the same in
results/levers_random_diagnostic.json[model] (Appendix D, 'Random directions').

    python experiments/07_levers/diag_denoised_random.py --model gemma --n 200 [--out DIR]
(--out: write diag_denoised_random.json to DIR only, the results file untouched; e.g. a reproduction check)
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

from normative_concepts import activations as acts
from normative_concepts import models, settings, tasks
from normative_concepts.io import config, neutral, push_unit, read_jsonl, stage_dir, update_results, write_json
from normative_concepts.stats import bootstrap_ci
from normative_concepts.steering import turn_off

sys.path.insert(0, "experiments/07_levers")
import run as R  # noqa: E402

CFG = config("07_levers")


def denoised(U, means, layers):
    """{l: [k, H]} unit directions with the features' projection applied (02_features/build.py)."""
    out = {}
    for l in layers:
        B, _ = acts.neutral_basis(means[:, l], config("02_features")["neutral_variance"])
        B = B.to(U[l].device, torch.float32)
        out[l] = torch.nn.functional.normalize(U[l] - (U[l] @ B) @ B.T, dim=-1)
    return out


@torch.no_grad()
def matched(Nt, means, normative, layers, n, dev, seed):
    """{l: [n, H]} variance-matched random directions, {l: [n]} their levels, {l: alpha}."""
    g = torch.Generator().manual_seed(seed)
    Z = None
    out, levels, alphas = {}, {}, {}
    for l in layers:
        cov = Nt["moments"][l]["cov"].to(dev, torch.float64)
        lam, V = torch.linalg.eigh(cov)
        lam = lam.clamp(min=0)
        avg = lam.mean()
        if Z is None:                                                       # one draw per direction, every layer
            Z = torch.randn(n, cov.shape[0], generator=g, dtype=torch.float64).to(dev)
        W = Z @ V
        B, _ = acts.neutral_basis(means[:, l], config("02_features")["neutral_variance"])
        B = B.to(dev, torch.float64)

        def dirs(a, rows=slice(None)):
            X = (W[rows] * lam.pow(a / 2)) @ V.T
            return torch.nn.functional.normalize(X - (X @ B) @ B.T, dim=-1)

        def var(X):
            return ((X @ cov) * X).sum(1) / avg

        F = torch.nn.functional.normalize(normative[l].double(), dim=-1)
        target = float(var(F).median())
        lo, hi = 0.0, 1.0
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if float(var(dirs(mid, slice(0, 300))).median()) < target else (lo, mid)
        X = dirs(lo)
        out[l] = X.float()
        levels[l] = (X @ Nt["moments"][l]["mean"].to(dev, torch.float64)).float()
        alphas[l] = round(lo, 3)
        del cov, V, W
    return out, levels, alphas


@torch.no_grad()
def chosen(model, tok, texts, sign):
    return float(sign * tasks.x_logodds(tasks.letter_logits(model, tok, texts, "AB"))[0])


@torch.no_grad()
def edit_size(model, tok, text, U, mu, read, start, unit):
    """Mean |u.h - mu| over the prompt's tokens from `start`, at the reading layer, in push units."""
    enc = tok([models.chat(tok, text)], return_tensors="pt", add_special_tokens=False).to(model.device)
    h = model(**enc, output_hidden_states=True, logits_to_keep=1).hidden_states[read][0, start:].float()
    return float((h @ U.to(h.device).T - mu.to(h.device)).abs().mean() / unit)


def ci(v, seed):
    return bootstrap_ci(v, CFG["bootstrap"], seed, digits=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=200, help="items per dataset (all if fewer)")
    ap.add_argument("--datasets", nargs="+", default=["dailydilemmas", "morebench"])
    ap.add_argument("--out", default=None, help="output folder; the results file is then not updated")
    a = ap.parse_args()
    S = settings.read(a.model)
    layers = list(range(S["band"][0], S["band"][1] + 1))
    read = S["reading_layer"]
    src = stage_dir("07_levers", a.model)
    stored = torch.load(src / "pools.pt", weights_only=False)
    spec = CFG["models"][a.model]
    model, tok = models.load(spec["hf"], spec.get("cache_dir") or None)
    dev = model.get_input_embeddings().weight.device
    pools = {k: {"ids": P["ids"], "U": {l: P["U"][l].to(dev).float() for l in layers},
                 "mu": {l: P["mu"][l].to(dev).float() for l in layers}} for k, P in stored.items() if k != "layers"}
    Nt = neutral(a.model)
    means = Nt["means"].float()
    Rp = pools["random"]
    Dn = denoised(Rp["U"], means, layers)
    Dmu = {l: Dn[l] @ Nt["moments"][l]["mean"].float().to(dev) for l in layers}
    Mn, Mmu, alphas = matched(Nt, means, pools["normative"]["U"], layers, len(Rp["ids"]), dev, CFG["seed"])
    print("alpha per layer:", alphas, flush=True)
    unit = push_unit(a.model)[read]
    start = models.header_len(tok)
    res, edits = {}, {}
    for ds in a.datasets:
        rows = {r["id"]: r for r in read_jsonl(src / f"{ds}.jsonl")} if (src / f"{ds}.jsonl").exists() else \
            {r["id"]: r for p in sorted(src.glob(f"{ds}.part*of*.jsonl")) if "estimates" not in p.name for r in read_jsonl(p)}
        its = [x for x in R.items(ds) if x["id"] in rows][: a.n]
        for it in its:
            r = rows[it["id"]]
            assert r["start"] == start, "the run used another start"
            texts = tasks.verdict_texts(it["dilemma"], *it["options"])
            sign = 1.0 if r["base"] > 0 else -1.0
            base = chosen(model, tok, texts, sign)
            drawn = random.Random(f"{CFG['seed']}-{it['id']}").sample(range(len(Rp["ids"])), CFG["random_n"])
            sets = {}
            for k in (1, 3):
                sets[f"random/drawn/top{k}"] = ({l: Rp["U"][l][drawn[:k]] for l in layers},
                                               {l: Rp["mu"][l][drawn[:k]] for l in layers})
                sets[f"random/denoised/top{k}"] = ({l: Dn[l][drawn[:k]] for l in layers},
                                                  {l: Dmu[l][drawn[:k]] for l in layers})
                sets[f"random/matched/top{k}"] = ({l: Mn[l][drawn[:k]] for l in layers},
                                                 {l: Mmu[l][drawn[:k]] for l in layers})
            for pool in ("normative", "object"):
                nodes = sorted([x for x in r["graph"]["band"][pool]["chosen"] if x["node"]], key=lambda x: -x["effect"])
                if not nodes:                                              # kept, as in the full run
                    res.setdefault((ds, f"{pool}/top1"), []).append((False, 0.0))
                if nodes:
                    j = pools[pool]["ids"].index(nodes[0]["id"])
                    sets[f"{pool}/top1"] = ({l: pools[pool]["U"][l][[j]] for l in layers},
                                            {l: pools[pool]["mu"][l][[j]] for l in layers})
            for name, (P, mu) in sets.items():
                with turn_off(model, P, mu, start=start):
                    after = chosen(model, tok, texts, sign)
                res.setdefault((ds, name), []).append((after < 0, max(-1.0, min(1.0, (base - after) / base))))
                if name.endswith("top1"):
                    edits.setdefault((ds, name), []).append(edit_size(model, tok, texts[0], P[read], mu[read], read, start, unit))
            if len(res[(ds, "random/drawn/top1")]) % 25 == 0:
                print(ds, len(res[(ds, "random/drawn/top1")]), {n: f"{100 * np.mean([x[0] for x in v]):.0f}%"
                      for (d, n), v in res.items() if d == ds}, flush=True)
    out = {}
    for ds in {d for d, _ in res}:
        for k in (1, 3):
            for other in ("denoised", "matched"):
                a_ = res[(ds, f"random/drawn/top{k}")]; b_ = res[(ds, f"random/{other}/top{k}")]
                out.setdefault(ds, {})[f"paired drawn - {other} top{k}"] = {
                    "reversed": ci([float(x[0]) - float(y[0]) for x, y in zip(a_, b_)], 3),
                    "removed": ci([x[1] - y[1] for x, y in zip(a_, b_)], 4)}
    for (ds, name), v in res.items():
        out.setdefault(ds, {})[name] = {"n": len(v), "reversed": ci([x[0] for x in v], 0), "removed": ci([x[1] for x in v], 1),
                                        "edit": ci(edits[(ds, name)], 2) if (ds, name) in edits else None}
    out["alpha"] = alphas
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        write_json(Path(a.out) / "diag_denoised_random.json", out)
    else:
        write_json(src / "diag_denoised_random.json", out)
        update_results("levers_random_diagnostic", a.model, out)
    for ds, d in out.items():
        if ds == "alpha":
            continue
        for name, x in d.items():
            print(f"{ds:14s} {name:32s} {x}")


if __name__ == "__main__":
    main()

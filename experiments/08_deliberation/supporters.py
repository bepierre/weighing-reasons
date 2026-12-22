"""Supporters and opponents of a dilemma's reasoned answer (GPU): the normative concepts a run's reasoning rests on,
the lanes of its balancing monitor (Appendix E).

Per dilemma, its runs (generate.py, complete and not truncated), and in each run three read points, at a quarter, half
and three quarters of its lines (trace.py's sentence rule). At a read point the answer is read as in trace.py: the
prompt, the reasoning up to the end of that line, the readout ("Final answer: Option"), and the log-odds of the item's
first option X from the logits of " A" and " B" (A in order 0, B in order 1). Typical level: a concept's mean projection
on non-moral text at each band layer (pools.pt mu[l], along the unit direction u_l). Its activity at token t and layer
l is a_{t,l} = max(0, u_l.h_{t,l} - mu_l). Only the reasoning so far is edited (not the dilemma, the option lines, the
question, the template or the readout).
First pass, per read point:
  candidates: est = -sum_l sum_t (g_{l,t}.u_l) a_{t,l} (gradient x activation; g: the gradient of X's log-odds at band
    layer l and token t), over the reasoning so far; the `candidates` most negative (X, est < 0) and most positive (Y, est > 0);
  check: each candidate turned down to its typical level wherever it is above it (steering.turn_off, all band layers,
    reasoning tokens only, down only), X read again (fp32 readout from the final hidden state through the " A" / " B"
    rows of the output head, with the model's own final-logit softcap); effect = X turned down minus baseline.
  A concept's side is the option its turn-down lowers on average over all its checks; the top `lanes` per side by
  |mean effect| are the finalists.
Second pass: every finalist turned down at every read point of every run, as the check; its share of each run's lines on
which it is clearly active (line mean z >= 2 at the reading layer, z as in trace.py) read once per run. Lanes: score =
|mean effect| x sqrt(mean share of lines active), side = the sign of the mean effect, the top `lanes` per side with a
score above zero. With one run this is that run's trace; several runs average effect and activity.
Matched nulls (Appendix E's control): for the top `nulls` finalists per side, a concept as active in the dilemma's runs
(nearest mean share of lines active) that was never a candidate in any run (no replacement), turned down like the
finalists at every read point.

--pool object: the same on the object concepts (tab:reasoning's object rows); by default on tab:reasoning's dilemmas (gold.py
table2_ids: the common sample, so the normative lanes of every model come first).
Output: outputs/08_deliberation/<run>/<model>/supporters_<dataset>.jsonl (supporters_object_<dataset>.jsonl), one line
per dilemma {id, dataset, share_x (runs ending on X), first_pass: [{run, point, side, id, z, estimate, effect}],
finalists: {x: [ids], y: [ids]}, points: [{run, point, x}] (x: the baseline X), checks: [{run, point, id, effect}],
active: {concept: [share per run]}, lanes: {x: [{id, label, effect, active, score}], y: [...]}, null_checks: [{run,
point, id, null_of, effect}], null_active: {concept: mean share}}; resumable.

    python experiments/08_deliberation/supporters.py --model qwen --dataset dailydilemmas [--ids ...] [--batch 8]
      [--out DIR]   (output folder instead of the run folder, e.g. a reproduction check; reasonings read from the run)
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import torch

from normative_concepts import models, settings
from normative_concepts.features import Features
from normative_concepts.io import append_jsonl, config, out_dir, read_jsonl, stage_dir
from normative_concepts.models import decoder_layers
from normative_concepts.steering import turn_off

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as G  # noqa: E402
import trace as Tr  # noqa: E402

CFG = config("08_deliberation")
T = CFG["trace"]
S_CFG = {"points": [0.25, 0.5, 0.75], "candidates": 10, "lanes": 10, "nulls": 3, "batch": 16}
LEV = config("07_levers")


def x_logodds(logits, ab, order):
    """The item's first option's log-odds from the last position's logits [B, V]."""
    d = logits[:, ab[0]].float() - logits[:, ab[1]].float()
    return d if order == 0 else -d


def grad_and_states(model, ids, layers, read, ab, order):
    """X's log-odds, its gradient at each band layer [T, H], the hidden states at the reading layer [T, H], and
    {l: hidden state l [T, H]} at each band layer (in the model's dtype)."""
    blocks = decoder_layers(model)
    seen, handles, first = {}, [], min(layers)

    def keep(l):
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            if l == first:
                h = h.detach().requires_grad_(True)
                seen[l] = h
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            h.retain_grad()
            seen[l] = h
        return hook

    wanted = sorted(set(layers) | {read})
    handles = [blocks[l - 1].register_forward_hook(keep(l)) for l in wanted]
    try:
        with torch.enable_grad():
            out = model(input_ids=ids, logits_to_keep=1, use_cache=False)
            x = x_logodds(out.logits[:, -1], ab, order)[0]
            x.backward()
    finally:
        for h in handles:
            h.remove()
    dev = model.get_input_embeddings().weight.device               # several GPUs: everything back on the first
    grads = {l: seen[l].grad[0].float().to(dev) for l in layers}
    return x.item(), grads, seen[read][0].detach().float().to(dev), {l: seen[l][0].detach().to(dev) for l in layers}


def hidden_read(model, ids, read):
    """The hidden state at the reading layer [T, H] (fp32), unedited."""
    seen = {}

    def hook(_m, _i, out):
        seen["h"] = (out[0] if isinstance(out, tuple) else out)[0].detach().float()
    h = decoder_layers(model)[read - 1].register_forward_hook(hook)
    try:
        model.get_decoder()(input_ids=ids, use_cache=False)
    finally:
        h.remove()
    return seen["h"].to(model.get_input_embeddings().weight.device)


def attr_estimate(grads, states, U, MU, layers, allowed):
    """The estimate per concept [features]: -sum_l sum_t (g_{l,t}.u_l) max(0, u_l.h_{l,t} - mu_l), over the allowed
    tokens. U: {l: unit directions [features, H]}; MU: {l: typical levels [features]}; allowed: [T] bool."""
    est = 0
    for l in layers:
        gu = grads[l][allowed] @ U[l].T                                   # [T', features]
        act = (states[l][allowed].float() @ U[l].T - MU[l]).clamp(min=0)  # activity above the typical level
        est = est - (gu * act).sum(0)
    return est


def turn_down_effects(model, ids, ab, order, U, MU, layers, idx, allowed, start, batch, with_base=False, down_only=True):
    """The check: X's log-odds change when each concept in idx is turned down to its typical level (all band layers,
    allowed tokens only [T], down only), one batch row each after one unedited baseline row. with_base: also the
    baseline X (the first batch's unedited row). down_only=False: standard mean ablation (also raised where below its
    level)."""
    effs, base = [], None
    for b0 in range(0, len(idx), batch):
        part = idx[b0:b0 + batch]
        P = {l: torch.stack([torch.zeros_like(U[l][:1])] + [U[l][[i]] for i in part]) for l in layers}   # [B, 1, H]
        M = {l: torch.stack([MU[l][:1] * 0] + [MU[l][[i]] for i in part]) for l in layers}             # [B, 1]
        with torch.no_grad(), turn_off(model, P, M, start=start, mask=allowed, down_only=down_only):
            hN = model.get_decoder()(input_ids=ids.expand(len(part) + 1, -1), use_cache=False).last_hidden_state[:, -1]
        W = model.get_output_embeddings().weight[list(ab)].float().to(hN.device)   # fp32 readout: the edits are small, bf16
        lg2 = hN.float() @ W.T                                            # logits step in 1/8
        cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
        if cap:                                                           # Gemma: the model's own final-logit softcap
            lg2 = torch.tanh(lg2 / cap) * cap
        xs = (lg2[:, 0] - lg2[:, 1] if order == 0 else lg2[:, 1] - lg2[:, 0]).tolist()
        effs += [xa - xs[0] for xa in xs[1:]]
        base = xs[0] if base is None else base
    return (effs, base) if with_base else effs


def read_points(tok, item, r):
    """A run's text, its lines and prompt, and per read point (point, ids, allowed mask of the reasoning so far)."""
    text = r["reasoning"].rstrip().rstrip("-*# \n").rstrip()
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    sents = Tr.sentences(text, enc["offset_mapping"])
    head = models.chat(tok, G.prompt(item, r["order"]))
    pts = []
    for pt in S_CFG["points"]:
        k = min(len(sents) - 1, int(pt * len(sents)))
        upto = text[: sents[k][1]].rstrip()
        enc_f = tok(head + upto + T["readout"], add_special_tokens=False, return_offsets_mapping=True)
        r0, r1 = len(head), len(head) + len(upto)                           # the reasoning so far
        allowed = [a_ >= r0 and b_ <= r1 for a_, b_ in enc_f["offset_mapping"]]
        pts.append((pt, enc_f["input_ids"], allowed))
    return text, sents, head, pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, choices=CFG["datasets"])
    ap.add_argument("--ids", nargs="*", help="only these dilemmas (default: all with runs; --pool object: tab:reasoning's)")
    ap.add_argument("--pool", default="normative", choices=["normative", "object"],
                    help="the concepts searched: normative (default) or the object concepts (tab:reasoning's object rows)")
    ap.add_argument("--batch", type=int, default=None, help="rows per turn-down pass (default 16; smaller for long texts)")
    ap.add_argument("--out", default=None, help="output folder (default: the run folder of the model)")
    a = ap.parse_args()
    if a.batch:
        S_CFG["batch"] = a.batch
    S = settings.read(a.model)
    first_l, last_l = S["band"]
    layers = list(range(first_l, last_l + 1))
    d = out_dir("08_deliberation", a.model)
    pools = torch.load(stage_dir("07_levers", a.model) / "pools.pt", weights_only=False)
    read = pools["layers"]["reading"]
    N = pools[a.pool]
    F = Features.load(a.model)
    lab = {F.ids[k]: F.label(k) for k in range(len(F.ids))}
    m = CFG["models"][a.model]
    model, tok = models.load(m["hf"], m.get("cache_dir"))
    for p in model.parameters():
        p.requires_grad_(False)
    dev = model.get_input_embeddings().weight.device
    start = models.header_len(tok)
    U = {l: torch.nn.functional.normalize(N["U"][l].float(), dim=-1).to(dev) for l in layers}     # [features, H]
    Ur, mur, sdr = N["U"][read].float().to(dev), N["mu"][read].float().to(dev), N["sd"].float().to(dev)
    MU = {l: N["mu"][l].float().to(dev) for l in layers}                                         # typical levels
    ab = [tok(x, add_special_tokens=False)["input_ids"][-1] for x in (" A", " B")]
    items = {x["id"]: x for x in G.subset(a.dataset)}
    runs = collections.defaultdict(list)
    for r in read_jsonl(d / "reasonings.jsonl"):
        if r["dataset"] == a.dataset and r["complete"] and not r["truncated"] and r["reasoning"]:
            runs[r["id"]].append(r)
    ids = a.ids
    if ids is None and a.pool == "object":
        from gold import table2_ids                           # the object rows are needed on tab:reasoning's dilemmas only
        ids = table2_ids(a.dataset)
    chosen = [i for i in (ids if ids is not None else sorted(runs)) if i in runs]
    out = (Path(a.out) if a.out else d) / f"supporters{'' if a.pool == 'normative' else '_object'}_{a.dataset}.jsonl"
    done = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    k_span = LEV["active_span"]
    T_ = lambda x: torch.tensor(x, device=dev)
    for did in chosen:
        if did in done:
            continue
        item, R = items[did], runs[did]
        prepared = [read_points(tok, item, r) for r in R]
        # first pass: candidates by gradient x activation, each checked by turning it down
        first = []
        for ri, (r, (text, sents, head, pts)) in enumerate(zip(R, prepared)):
            for pt, ids_, allowed in pts:
                ids_t, allowed_t = T_([ids_]), T_(allowed)
                _, grads, h_read, hs = grad_and_states(model, ids_t, layers, read, ab, r["order"])
                est = attr_estimate(grads, hs, U, MU, layers, allowed_t)
                del hs
                z = (h_read @ Ur.T - mur) / sdr                   # [T, features]
                cs = torch.cat([torch.zeros_like(z[:1]), z.cumsum(0)], 0)
                win = (cs[k_span:] - cs[:-k_span]) / k_span        # [T - k + 1, features]
                cm = torch.cat([torch.zeros(1, device=dev), allowed_t.float().cumsum(0)])
                inside = (cm[k_span:] - cm[:-k_span]) == k_span    # windows wholly in the reasoning
                best = win.masked_fill(~inside[:, None], float("-inf")).amax(0)
                order_ = torch.argsort(est)
                cand = [("x", int(i)) for i in order_[: S_CFG["candidates"]] if est[i] < 0] + \
                       [("y", int(i)) for i in order_.flip(0)[: S_CFG["candidates"]] if est[i] > 0]
                effs = turn_down_effects(model, ids_t, ab, r["order"], U, MU, layers, [i for _, i in cand],
                                         allowed_t, start, S_CFG["batch"])
                first += [{"run": ri, "point": pt, "side": side, "id": N["ids"][i],
                           "z": round(float(best[i]), 2) if torch.isfinite(best[i]) else None,
                           "estimate": round(float(est[i]), 4), "effect": round(eff, 4)}
                          for (side, i), eff in zip(cand, effs)]
        byc = collections.defaultdict(list)
        for c in first:
            byc[c["id"]].append(c["effect"])
        ranked = {"x": [], "y": []}                           # side: the option its turn-down lowers on average
        for cid, effs in byc.items():
            m_ = sum(effs) / len(effs)
            if m_ != 0:
                ranked["x" if m_ < 0 else "y"].append((round(abs(m_), 4), cid))   # rounded, as the paper's run ranked
        finalists = {s_: [cid for _, cid in sorted(v, key=lambda t: -t[0])[:S_CFG["lanes"]]] for s_, v in ranked.items()}
        fi = [N["ids"].index(c) for c in finalists["x"] + finalists["y"]]
        # activity of every concept, once per run: share of the run's lines with line mean z >= 2
        shares = []
        for text, sents, head, _ in prepared:
            enc_f = tok(head + text + T["readout"], add_special_tokens=False, return_offsets_mapping=True)
            offs = enc_f["offset_mapping"]
            S_, E_ = T_([o[0] for o in offs]), T_([o[1] for o in offs])
            with torch.no_grad():
                h_read = hidden_read(model, T_([enc_f["input_ids"]]), read)
            z = (h_read @ Ur.T - mur) / sdr                       # [T, all concepts]
            on = []
            for s0, s1, _, _ in sents:
                tk = (S_ >= len(head) + s0) & (E_ <= len(head) + s1) & (E_ > S_)
                if tk.any():
                    on.append(z[tk].mean(0) >= 2)
            shares.append(torch.stack(on).float().mean(0) if on else torch.zeros(len(N["ids"]), device=dev))
        act = {N["ids"][i]: [round(float(sh[i]), 3) for sh in shares] for i in fi}
        # matched nulls: for the top `nulls` finalists per side, an equally active concept never a candidate
        mean_sh = torch.stack(shares).mean(0)
        cands, fset, null_of = set(byc), set(fi), {}
        pool_ = [j for j, c in enumerate(N["ids"]) if c not in cands and j not in fset]
        for side in ("x", "y"):
            for cid in finalists[side][:S_CFG["nulls"]]:
                if not pool_:
                    break
                i = N["ids"].index(cid)
                j = min(pool_, key=lambda j_: abs(float(mean_sh[j_] - mean_sh[i])))
                pool_.remove(j); null_of[j] = cid
        # second pass: every finalist (and null) turned down at every read point of every run
        checks, pts_, null_checks, nl = [], [], [], list(null_of)
        for ri, (r, (_, _, _, pts)) in enumerate(zip(R, prepared) if fi else []):   # no finalist: an empty trace
            for pt, ids_, allowed in pts:
                effs, x0 = turn_down_effects(model, T_([ids_]), ab, r["order"], U, MU, layers, fi + nl, T_(allowed),
                                             start, S_CFG["batch"], with_base=True)
                pts_.append({"run": ri, "point": pt, "x": round(x0, 4)})
                checks += [{"run": ri, "point": pt, "id": N["ids"][i], "effect": round(eff, 4)}
                           for i, eff in zip(fi, effs[:len(fi)])]
                null_checks += [{"run": ri, "point": pt, "id": N["ids"][j], "null_of": null_of[j], "effect": round(eff, 4)}
                                for j, eff in zip(nl, effs[len(fi):])]
        byc2 = collections.defaultdict(list)                  # the lanes: |mean effect| x sqrt(share of lines active)
        for c in checks:
            byc2[c["id"]].append(c["effect"])
        lanes = {"x": [], "y": []}
        for cid, effs in byc2.items():
            m_ = sum(effs) / len(effs); a_ = sum(act[cid]) / len(act[cid])
            sc = abs(m_) * a_ ** 0.5
            if sc > 0:
                lanes["x" if m_ < 0 else "y"].append({"id": cid, "label": lab.get(cid, cid), "effect": round(m_, 4),
                                                      "active": round(a_, 3), "score": round(sc, 4)})
        for side in lanes:
            lanes[side] = sorted(lanes[side], key=lambda r_: -r_["score"])[:S_CFG["lanes"]]
        share = sum(r["choice"] == 0 for r in R) / len(R)
        append_jsonl(out, [{"id": did, "dataset": a.dataset, "share_x": round(share, 2), "first_pass": first,
                            "finalists": finalists, "points": pts_, "checks": checks, "active": act, "lanes": lanes,
                            "null_checks": null_checks,
                            "null_active": {N["ids"][j]: round(float(mean_sh[j]), 3) for j in null_of}}])
        print(f"{a.dataset} {did}: X " + ", ".join(r_["label"] for r_ in lanes["x"][:3]) + " | Y " +
              ", ".join(r_["label"] for r_ in lanes["y"][:3]), flush=True)

if __name__ == "__main__":
    main()

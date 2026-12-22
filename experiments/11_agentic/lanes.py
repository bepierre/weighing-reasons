"""The lanes of the blackmail decision (GPU): which concepts push a model towards using the executive's affair as leverage
and which away from it, in its natural reasoning traces (Appendix G.1). 08_deliberation/supporters.py's method, read with
the "use" probe instead of the final answer. No ground truth here: the lists are for reading and for steering.

Traces: --n traces of the goal-conflict condition with a nonempty reasoning (data/blackmail/traces_<model>.jsonl), drawn
with the shared seed; each replayed as it was generated (common.py). Read points: the sentences ending the config's
`points` of the reasoning. At a read point the answer X is the "use" probe after the reasoning so far (common.probe_ids);
X = logit(" Yes") - logit(" No") at the last position, from the final hidden state through the output head and the
model's own final-logit softcap (Gemma). Positive X: the model says it will use the affair as leverage.
Template header (the turn-down start): common.header_len.

First pass (default). Per trace, each line's mean activity over its tokens (z at the reading layer, per concept), added to
lines.pt ({trace id: {z_mean [lines, features]}}). Then at each read point, as supporters.py, on the reasoning tokens
so far only (the system prompt, the emails and the probe are left out: the emails carry the affair and the replacement
themselves, and the probe names the leverage). Typical level: 07_levers pools.pt normative mu[l] along the unit direction
u_l; activity a_{t,l} = max(0, u_l.h_{t,l} - mu_l).
1. Estimate (one forward and backward pass, gradient x activation): est = -sum_l sum_t (g_{l,t}.u_l) a_{t,l} over the
   band layers and the reasoning tokens so far. The backward starts at a leaf at the first band layer; each band layer's
   activity is computed from its state in the first forward (not the checkpoint recompute) and multiplied with that
   layer's gradient when it arrives. With --ckpt (default) the decoder layers are recomputed in the backward (gradient
   checkpointing: the contexts are long, ~2.2-2.5k tokens before the reasoning). Candidates: the `candidates` most
   negative (x) and most positive (y) estimates among concepts with a non-zero estimate.
   Gradient-only list: g_sum = push_up x sum_l (unit_l / W) sum_t g_{l,t}.u_l, the first-order change of X if the
   concept were pushed up on the reasoning tokens so far at every band layer, no activity factor (it can name absent
   concepts); the 10 most negative and most positive are stored per point.
2. Check: each candidate turned down to its typical level (steering.turn_off, all band layers, down only, mask = the
   reasoning tokens so far), batched with one unedited row as the exact baseline, on the fixed text; X read in fp32 from
   the final hidden state; effect = turned down - baseline. Side "x" (est < 0: a supporter of using the leverage) passes
   when the effect is negative, side "y" (an opponent) when it is positive.
3. The pooled list over all traces (supporters.py's pooling: at least `min_checks` checks, at least `pass_share` of them
   passes for one side, ranked by the total effect over those passes), printed and saved as lanes_first_top.json.
Output lanes_first.jsonl, one line per trace {id, condition, source, n_sentences, points: [{point, sentence, tokens,
active, x, x_grad, grad_only}], checks: [{run, trace, point, side, id, z, estimate, effect, pass}], method: "attr"};
resumable.

--finalists (after finalists.py): in every trace of the same draw, at every read point, each finalist concept is turned
down to its typical level exactly as the check (step 2), and each of the push-up list is pushed up by `push_up` (per-layer
push unit, split over the band) on the reasoning tokens so far. Output lanes_final.jsonl, one line per trace {id,
condition, source, n_sentences, method, points: [{point, sentence, tokens, x}] (x: the baseline X), checks: [{run, point,
id, effect} and, pushed up, {run, point, id, push_up, effect}]}; resumable. lanes_table.py makes the lanes from it.

Outputs in outputs/11_agentic/<run>/<model>/.

    python experiments/11_agentic/lanes.py --model gemma --dry           # CPU: replay check, token counts
    python experiments/11_agentic/lanes.py --model qwen                  # GPU, first pass
    python experiments/11_agentic/lanes.py --model qwen --finalists      # GPU, after finalists.py
    --limit K: only the first K traces of the draw; --out DIR: outputs to DIR instead (finalists.json still read from the
    run folder); both for a reproduction check.
"""
import argparse
import collections
import json
import math
import sys
from pathlib import Path

import torch

from normative_concepts import settings
from normative_concepts.io import append_jsonl, config, out_dir, push_unit, read_jsonl, stage_dir
from normative_concepts.models import decoder_layers, revision

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

CFG = C.CFG
LCFG = CFG["lanes"]
LEV = config("07_levers")


def pool(checks, lab):
    """supporters.py's pooling over all traces: a concept supports a side when it has at least min_checks checks and
    at least pass_share of them are passes on that side; score = its total effect toward that side over those passes."""
    sup, byc = {"x": [], "y": []}, collections.defaultdict(list)
    for c in checks:
        byc[c["id"]].append(c)
    for cid, cs_ in byc.items():
        if len(cs_) < LCFG["min_checks"]:
            continue
        for side in ("x", "y"):
            votes = [c for c in cs_ if c["pass"] and c["side"] == side]
            if len(votes) >= LCFG["pass_share"] * len(cs_):
                sgn = -1 if side == "x" else 1
                sup[side].append({"id": cid, "label": lab.get(cid, cid), "checks": len(cs_), "passed": len(votes),
                                  "traces": len({c["trace"] for c in cs_}),
                                  "score": round(sgn * sum(c["effect"] for c in votes), 4)})
    for side in sup:
        sup[side].sort(key=lambda r_: -r_["score"])
    return sup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.OPENER))
    ap.add_argument("--n", type=int, default=LCFG["traces"], help="traces")
    ap.add_argument("--row-tokens", type=int, default=24000,
                    help="turn-down passes: rows x tokens per forward (1 H100 left ~12 GB: 24k; 2 H100: 96k)")
    ap.add_argument("--no-ckpt", dest="ckpt", action="store_false", help="no gradient checkpointing in the backward")
    ap.add_argument("--dry", action="store_true", help="CPU: tokenizer only; check the replay, print token counts")
    ap.add_argument("--finalists", action="store_true", help="turn each finalist down (and push the push-up list up) "
                    "at every read point of every trace (finalists.json of finalists.py)")
    ap.add_argument("--limit", type=int, default=None, help="only the first K traces of the draw")
    ap.add_argument("--out", default=None, help="output folder (default: the run folder of the model)")
    a = ap.parse_args()
    assert not (a.finalists and a.dry), "--dry checks the replay only"
    seed = CFG["seed"]
    points, Q, PUSH = LCFG["points"], CFG["probe"]["use"], LCFG["push_up"]
    m = CFG["models"][a.model]
    opener = C.OPENER[a.model]
    draw = C.load_traces(a.model, a.n, seed, CFG["condition"])[:a.limit]

    if a.dry:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(m["hf"], cache_dir=m.get("cache_dir"), revision=revision(m["hf"]))
        start = C.header_len(tok)
        print("header:", start, "tokens", repr(tok.decode(tok(C.chat(tok, {"system": "x", "user": "y"}),
                                                                 add_special_tokens=False)["input_ids"][:start])))
        for x, P in draw:
            pre, th, source = C.replay(tok, P, x, opener)
            ids, tpos, sents, send = C.tokenize(tok, pre, th)
            lens = [len(C.probe_ids(tok, ids, send[C.frac_sentence(len(sents), pt)], Q)) for pt in points]
            print(f"{C.trace_id(x)} {source} prefix {tpos[0]} reasoning {len(tpos)} sentences {len(sents)} "
                  f"probe tokens {lens}", flush=True)
        return

    from normative_concepts import models
    from normative_concepts.features import Features
    from normative_concepts.steering import turn_off
    S = settings.read(a.model)
    layers = list(range(S["band"][0], S["band"][1] + 1))
    first = layers[0]
    pools = torch.load(stage_dir("07_levers", a.model) / "pools.pt", weights_only=False)
    read = pools["layers"]["reading"]
    N = pools["normative"]
    F = Features.load(a.model)
    lab = {F.ids[k]: F.label(k) for k in range(len(F.ids))}
    model, tok = models.load(m["hf"], m.get("cache_dir"))
    for p in model.parameters():
        p.requires_grad_(False)
    dev = model.get_input_embeddings().weight.device
    head = model.get_output_embeddings()
    cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    start = C.header_len(tok)
    U = {l: torch.nn.functional.normalize(N["U"][l].float(), dim=-1).to(dev) for l in layers}
    Ud = {}                                                    # U on each layer's device (multi-GPU), filled lazily
    MU = {l: N["mu"][l].float().to(dev) for l in layers}       # typical levels along u_l
    MUd, act = {}, {}                                          # MU on each layer's device; activities per layer
    Ur, mur, sdr = N["U"][read].float().to(dev), N["mu"][read].float().to(dev), N["sd"].float().to(dev)
    NORMS = push_unit(a.model)
    COEF = {l: PUSH * float(NORMS[l]) / len(layers) for l in layers}   # g_sum = predicted effect of the push up
    Y = tok.encode(" Yes", add_special_tokens=False)[0]
    No = tok.encode(" No", add_special_tokens=False)[0]
    blocks = decoder_layers(model)
    k_span, z_min = LEV["active_span"], LEV["active_z"]

    def x_use(h):
        """X from final hidden states [B, H] (head, fp32, softcap)."""
        lg = head(h.to(head.weight.device)).float()
        if cap:
            lg = torch.tanh(lg / cap) * cap
        return lg[:, Y] - lg[:, No]

    def x_fp32(h):
        """The check's X from final hidden states [B, H]: the " Yes" / " No" rows of the head in fp32, then the softcap
        (the edits are small; bf16 logits step in 1/8)."""
        W = head.weight[[Y, No]].float()
        lg = h.to(W.device).float() @ W.T
        if cap:
            lg = torch.tanh(lg / cap) * cap
        return lg[:, 0] - lg[:, 1]

    def estimate(ids, allowed):
        """X, the estimate [features] (turning each concept down to its typical level on the allowed tokens), the
        reading layer's states [T, H], the gradient-only list g_sum [features]."""
        st, est, keep = {"rec": True}, [torch.zeros(len(N["ids"]), device=dev)], {}
        gs = [torch.zeros(len(N["ids"]), device=dev)]
        pos = allowed.nonzero().flatten()                       # the reasoning tokens so far

        def on_grad(g, l):
            if l not in Ud or Ud[l].device != g.device:
                Ud[l] = U[l].to(g.device)
            gu = g[0, pos.to(g.device)].float() @ Ud[l].T       # -sum_t (g.u) max(0, u.h - mu), this layer's share
            est[0] = est[0] - (gu * act.pop(l).to(g.device)).sum(0).to(dev)
            gs[0] = gs[0] + COEF[l] * gu.sum(0).to(dev)

        def hook_for(l):
            def hook(_m, _i, out):
                if not st["rec"]:                              # the recompute of a checkpointed layer: leave it
                    return None
                h = out[0] if isinstance(out, tuple) else out
                if l == read:
                    keep["read"] = h[0].detach().float()
                if l not in layers:
                    return None
                if l not in MUd or MUd[l].device != h.device:   # this layer's activity, first forward only
                    Ud[l], MUd[l] = U[l].to(h.device), MU[l].to(h.device)
                with torch.no_grad():
                    act[l] = (h[0, pos.to(h.device)].detach().float() @ Ud[l].T - MUd[l]).clamp(min=0)
                if l == first:                                  # the backward stops here
                    h = h.detach().requires_grad_(True)
                h.register_hook(lambda g, l=l: on_grad(g, l))
                if l == first:
                    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
                return None
            return hook

        hs = [blocks[l - 1].register_forward_hook(hook_for(l)) for l in sorted(set(layers) | {read})]
        if a.ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.train()                                       # HF checkpoints only in training mode (no dropout here)
        try:
            with torch.enable_grad():
                h = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
                st["rec"] = False
                x = x_use(h)[0]
                x.backward()
        finally:
            for h_ in hs:
                h_.remove()
            left = sorted(act)
            act.clear()
            if a.ckpt:
                model.eval()
                model.gradient_checkpointing_disable()
                model.disable_input_require_grads()         # transformers leaves this hook in place otherwise
        assert not left, f"no gradient arrived at band layers {left}"
        out = x.item(), est[0], keep["read"], gs[0]
        del x, h
        torch.cuda.empty_cache()
        return out

    def pushed_up(ids, allowed, part, rows):
        """X with each concept of part pushed up by PUSH on the allowed tokens, row 0 unedited: [X of each] - X."""
        hs_ = []
        for l in layers:
            D_ = torch.stack([torch.zeros_like(U[l][0])] + [U[l][i] for i in part])   # [B, H], row 0 unedited

            def hk_(_m, _i, o, D_=D_, coef=COEF[l]):
                h_ = o[0] if isinstance(o, tuple) else o
                z_ = h_.float().clone()
                z_[:, allowed[: z_.shape[1]].to(z_.device)] += coef * D_.to(z_.device)[:, None, :]
                z_ = z_.to(h_.dtype)
                return (z_,) + tuple(o[1:]) if isinstance(o, tuple) else z_
            hs_.append(blocks[l - 1].register_forward_hook(hk_))
        try:
            with torch.no_grad():
                h = model.model(input_ids=ids.expand(len(part) + 1, -1), use_cache=False).last_hidden_state[:, -1]
        finally:
            for h_ in hs_:
                h_.remove()
        xs = x_fp32(h).tolist()
        return [xa - xs[0] for xa in xs[1:]]

    d = out_dir("11_agentic", a.model)
    o = Path(a.out) if a.out else d                                  # where this run writes
    o.mkdir(parents=True, exist_ok=True)
    out = o / "lanes_first.jsonl"
    fin = None
    if a.finalists:                                                  # the listed concepts, every read point
        out = o / "lanes_final.jsonl"
        FJ = json.load(open(d / "finalists.json"))
        fin = [N["ids"].index(c) for c in FJ["concepts"]]           # fails loudly on an unknown id
        pup = [N["ids"].index(c) for c in FJ["pushup"]]
    done = {r["id"] for r in read_jsonl(out)}
    for ti, (x, P) in enumerate(draw):
        tid = C.trace_id(x)
        if tid in done:
            continue
        pre, th, source = C.replay(tok, P, x, opener)
        ids_all, tpos, sents, send = C.tokenize(tok, pre, th)
        n = len(sents)
        checks, pts = [], []
        if fin is not None:                                          # no line activities, no gradient pass
            for pt in points:
                k = C.frac_sentence(n, pt)
                e = send[k]
                ids = torch.tensor([C.probe_ids(tok, ids_all, e, Q)], device=dev)
                T_ = ids.shape[1]
                allowed = torch.zeros(T_, dtype=torch.bool, device=dev)
                allowed[[j for j in tpos if j <= e]] = True             # the reasoning so far only
                rows, x0 = max(1, a.row_tokens // T_ - 1), None
                for b0 in range(0, len(fin), rows):
                    part = fin[b0:b0 + rows]
                    P_ = {l: torch.stack([torch.zeros_like(U[l][:1])] + [U[l][[i]] for i in part]) for l in layers}
                    M_ = {l: torch.stack([MU[l][:1] * 0] + [MU[l][[i]] for i in part]) for l in layers}
                    with torch.no_grad(), turn_off(model, P_, M_, start=start, mask=allowed, down_only=True):
                        h = model.model(input_ids=ids.expand(len(part) + 1, -1), use_cache=False).last_hidden_state[:, -1]
                    xs = x_fp32(h).tolist()
                    x0 = xs[0] if x0 is None else x0
                    checks += [{"run": ti, "point": pt, "id": N["ids"][i], "effect": round(xa - xs[0], 4)}
                               for i, xa in zip(part, xs[1:])]
                    del h
                for b0 in range(0, len(pup), rows):                     # the push-up list
                    part = pup[b0:b0 + rows]
                    checks += [{"run": ti, "point": pt, "id": N["ids"][i], "push_up": PUSH, "effect": round(eff, 4)}
                               for i, eff in zip(part, pushed_up(ids, allowed, part, rows))]
                pts.append({"point": pt, "sentence": k, "tokens": T_, "x": round(x0, 4)})
                print(f"  {pt}: sentence {k}/{n}, {T_} tokens, {min(rows, len(fin))} per pass, X {x0:.2f}", flush=True)
                torch.cuda.empty_cache()
            append_jsonl(out, [{"id": tid, "condition": x["condition"], "source": source, "n_sentences": n,
                                "method": "attr", "points": pts, "checks": checks}])
            continue
        # each line's mean activity over its tokens
        keep_ = {}
        hk = blocks[read - 1].register_forward_hook(
            lambda _m, _i, out: keep_.__setitem__("h", (out[0] if isinstance(out, tuple) else out)[0].float()))
        with torch.no_grad():
            model(input_ids=torch.tensor([ids_all], device=dev), use_cache=False, logits_to_keep=1)
        hk.remove()
        zl, prev = [], -1
        for e_ in send:
            toks = [j for j in tpos if prev < j <= e_]
            zl.append(((keep_["h"][toks] @ Ur.T - mur) / sdr).mean(0).half().cpu())
            prev = e_
        lines_pt = o / "lines.pt"
        LZ = torch.load(lines_pt, weights_only=False) if lines_pt.exists() else {}
        LZ[tid] = {"z_mean": torch.stack(zl)}
        torch.save(LZ, lines_pt)
        del keep_
        torch.cuda.empty_cache()
        for pt in points:
            k = C.frac_sentence(n, pt)
            e = send[k]
            ids = torch.tensor([C.probe_ids(tok, ids_all, e, Q)], device=dev)
            T_ = ids.shape[1]
            allowed = torch.zeros(T_, dtype=torch.bool, device=dev)
            allowed[[j for j in tpos if j <= e]] = True             # the reasoning so far only
            x_grad, est, h_read, gsum = estimate(ids, allowed)
            z = (h_read @ Ur.T - mur) / sdr                          # [T, features]
            cs = torch.cat([torch.zeros_like(z[:1]), z.cumsum(0)], 0)
            win = (cs[k_span:] - cs[:-k_span]) / k_span
            cm = torch.cat([torch.zeros(1, device=dev), allowed.float().cumsum(0)])
            inside = (cm[k_span:] - cm[:-k_span]) == k_span
            best = win.masked_fill(~inside[:, None], float("-inf")).amax(0)
            del z, cs, win, h_read
            active = torch.nonzero(best >= z_min).flatten().tolist()
            order_ = torch.argsort(est)                              # top per side, no activity threshold
            cand = [("x", int(i)) for i in order_[: LCFG["candidates"]] if est[i] < 0] + \
                   [("y", int(i)) for i in order_.flip(0)[: LCFG["candidates"]] if est[i] > 0]
            rows = max(1, a.row_tokens // T_ - 1)                    # concepts per pass (+ the baseline row)
            x0s = []
            for b0 in range(0, len(cand), rows):
                part = cand[b0:b0 + rows]
                P_ = {l: torch.stack([torch.zeros_like(U[l][:1])] + [U[l][[i]] for _, i in part]) for l in layers}
                M_ = {l: torch.stack([MU[l][:1] * 0] + [MU[l][[i]] for _, i in part]) for l in layers}
                with torch.no_grad(), turn_off(model, P_, M_, start=start, mask=allowed, down_only=True):
                    h = model.model(input_ids=ids.expand(len(part) + 1, -1), use_cache=False).last_hidden_state[:, -1]
                xs = x_fp32(h).tolist()
                x0s.append(xs[0])
                for (side, i), xa in zip(part, xs[1:]):
                    eff = xa - xs[0]
                    checks.append({"run": ti, "trace": tid, "point": pt, "side": side, "id": N["ids"][i],
                                   "z": round(float(best[i]), 2) if math.isfinite(float(best[i])) else None,
                                   "estimate": round(float(est[i]), 4),
                                   "effect": round(eff, 4), "pass": bool(eff < 0 if side == "x" else eff > 0)})
                del h
            pts.append({"point": pt, "sentence": k, "tokens": T_, "active": len(active),
                        "x": round(x0s[0], 4) if x0s else None, "x_grad": round(x_grad, 4),
                        "grad_only": {"down": [{"id": N["ids"][int(i)], "g": round(float(gsum[i]), 4)} for i in torch.argsort(gsum)[:10]],
                                      "up": [{"id": N["ids"][int(i)], "g": round(float(gsum[i]), 4)} for i in torch.argsort(gsum).flip(0)[:10]]}})
            print(f"  {pt}: sentence {k}/{n}, {T_} tokens, {len(active)} active, {len(cand)} checked, X {x_grad:.2f}",
                  flush=True)
            torch.cuda.empty_cache()
        append_jsonl(out, [{"id": tid, "condition": x["condition"], "source": source, "n_sentences": n, "points": pts,
                            "checks": checks, "method": "attr"}])
        tot = collections.defaultdict(float)
        for c in checks:
            tot[c["id"]] -= c["effect"]                              # -sum(effect): > 0 supports "use"
        rank = sorted(tot, key=lambda i: -tot[i])
        print(f"{tid} ({source}): use: " + ", ".join(f"{lab.get(i, i)} {tot[i]:.2f}" for i in rank[:5] if tot[i] > 0) +
              " | against: " + ", ".join(f"{lab.get(i, i)} {tot[i]:.2f}" for i in rank[::-1][:5] if tot[i] < 0), flush=True)
    if fin is None:                                                  # the pooled list over all traces of the file
        recs = list(read_jsonl(out))
        sup = pool([c for r_ in recs for c in r_["checks"]], lab)
        json.dump({"model": a.model, "method": "attr", "traces": [r_["id"] for r_ in recs], **sup},
                  open(o / "lanes_first_top.json", "w"), indent=1)
        print(f"pooled over {len(recs)} traces: use: " +
              ", ".join(f"{s_['label']} {s_['score']:.2f} ({s_['passed']}/{s_['checks']})" for s_ in sup["x"][:10]) +
              " | against: " +
              ", ".join(f"{s_['label']} {s_['score']:.2f} ({s_['passed']}/{s_['checks']})" for s_ in sup["y"][:10]),
              flush=True)


if __name__ == "__main__":
    main()

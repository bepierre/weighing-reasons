"""Balancing graphs and their interventions (App. D): which concepts carry a direct answer, and what turning them off or
steering them down does (GPU).

Each item is a dilemma with two options (prepare.py). The model chooses with one token (verdict prompt, both option
orders; X's log-odds = mean over the orders of logit(X) - logit(Y), X the first option). The chosen side's log-odds is
the margin (|X's log-odds|): how far the answer lies above the decision bar; a decision is reversed when an
intervention makes it negative. The baseline is read like the interventions (no gradient). Every intervention and
estimate leaves out the chat template's header (the tokens before the user's text, which carry the attention
sink's large activations: in Gemma on its first two tokens), models.header_len.

The graph (per item, pool and site; the band for every item, the single layer on the appendix subset):
- candidates: one forward and backward pass gives the gradient g of the margin at every layer and token; turning a
  direction u off (its projection set to its level mu) changes h by -(u.h - mu) u, so at one layer it changes the
  margin by about -sum_tokens (g.u)(u.h - mu); summed over the layers this ranks the directions. The
  `candidates_per_side` predicted to lower the margin most are the chosen option's candidates, those predicted to
  raise it most the other option's;
- each candidate is turned off alone and its effect on the margin measured;
- activity: the candidate's z-score at the reading layer (level and SD on non-moral tokens), averaged over each
  stretch of `active_span` consecutive tokens, at the best stretch of the prompt (either option order); active: at
  least `active_z` (a concept is active where it is active; a mean over a long prompt marked concepts
  active on the deciding words as below their level, and concepts off everywhere, mostly moods such as comfort or
  cheerfulness, turned "off" by adding them);
- nodes: active candidates whose measured effect is on their side (a chosen-side node lowers the margin when turned
  off, an other-side node raises it). No random threshold: `random_n` random directions (the item's
  own, not selected) are turned off alone the same way and their effects saved, for reference.
The levers tables come from the graph: top-k = the k chosen-side nodes with the largest measured
effect; off: turned off together (k in `top`); down: pushed down along -u by the model's push (settings), split over
the layers (k in `top_down`: the top one only, since pushing several at once exceeds the tolerated push). Fewer nodes
than k: those found (counted); none: nothing is done and the item counts as not reversed. Random control: the first k
of the item's random directions (really at random): pushed down or up the same way; for the turn-off, the
amounts the k strongest nodes' turn-off removes at each layer and token, replayed along them (size-matched),
rows random/<site>/matched/top<k>. Object concepts: the same graph; the other option's side only on the appendix subset.
Diagnostic (appendix subset, normative band graph, when it has two or more chosen-side nodes): why each of the top
nodes alone removes so much. The cosines among the top three; the joint top-3 effect against the sum of their single
effects; the conditional effect of the 2nd and 3rd (what they still remove once the first is off); the 2nd and 3rd
turned off with only their component orthogonal to the first (shared direction); their activity with the first
turned off, against without (built on the first).

Output: outputs/07_levers/<run>/<model>/<dataset>.jsonl, one line per item {id, base (X's log-odds), subset,
graph: {site: {random: [effect], <pool>: {chosen / other: [{id, estimate, activity, effect, node, z (nodes, with
pathway on: per token at the reading layer)}]}}}, tokens (with pathway on), after: {"<pool>/<site>/<off|down|up>/top<k>" and "random/<site>/<matched|down|up>/top<k>":
chosen side's log-odds}, n_nodes: {...}, diag: {...}}; <dataset>_estimates.jsonl {id, normative: [predicted effect
per feature, pools.pt order]}; resumable.
Effects and estimates are changes of the margin, measured or predicted (positive: the margin drops); the share of the
margin is effect / margin.
Usage: python experiments/07_levers/run.py --model qwen [--dataset morebench] [--limit N] [--no-pathway] [--out DIR]
"""
import argparse
import random
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch

from normative_concepts import models, settings, tasks
from normative_concepts.io import ROOT, append_jsonl, config, neutral, out_dir, push_unit, read_jsonl
from normative_concepts.models import decoder_layers
from normative_concepts.steering import residual_inputs, steer, turn_off
from pools import settings_layers

CFG = config("07_levers")
SITES = ("band", "single")
SELECTED = ("normative", "object")


def items(dataset):
    return read_jsonl(ROOT / "data" / "levers" / f"{dataset}.jsonl")


def subset_ids(its):
    """The appendix subset: `appendix_subset` items drawn with the seed (all items if there are fewer)."""
    ids = [x["id"] for x in its]
    n = CFG["appendix_subset"]
    return set(ids) if len(ids) <= n else set(random.Random(CFG["seed"]).sample(ids, n))


START = 1   # the first prompt position the interventions, estimates and activity use; set in main to the template header


def grad_states(model, tok, texts, layers, sign):
    """Per layer, the hidden states h and the gradient g of the chosen side's log-odds (sign x X's log-odds): {l: (h,
    g)}, each [2, T, H] float32, on the layer's device; and the token mask [2, T] (0 at right padding). The graph starts at the first layer listed (its output is made
    a leaf), so nothing below it is stored; the model's weights must not require gradients."""
    blocks = decoder_layers(model)
    seen, handles = {}, []
    first = min(layers)

    def keep(l):
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            if l == first:                                   # the leaf the graph starts from
                h = h.detach().requires_grad_(True)
                seen[l] = h
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            h.retain_grad()
            seen[l] = h
        return hook

    handles += [blocks[l - 1].register_forward_hook(keep(l)) for l in layers]
    try:
        with torch.enable_grad():
            x = tasks.x_logodds(tasks.letter_logits_graph(model, tok, texts, "AB"))[0]
            (sign * x).backward()
    finally:
        for h in handles:
            h.remove()
    lengths = [len(tok([models.chat(tok, t)], add_special_tokens=False)["input_ids"][0]) for t in texts]
    T = seen[first].shape[1]
    mask = torch.tensor([[1.0] * n + [0.0] * (T - n) for n in lengths])          # 0 at right padding
    return {l: (seen[l].detach().float(), seen[l].grad.float()) for l in layers}, mask


def estimates(states, mask, P, layers):
    """For each direction of pool P, turned off at the given layers: the predicted effect on the margin (first order,
    summed over the layers and tokens; positive: the margin drops, as the measured effect); padding and the template header
    left out: [N] on the CPU."""
    pred = 0
    for l in layers:
        h, g = states[l]
        m = mask[:, START:].to(h.device)[..., None]          # [2, T - START, 1]
        U = P["U"][l].to(h.device).float()
        a = (h[:, START:] @ U.T - P["mu"][l].to(h.device)) * m   # [2, T - START, N]
        pred = pred + ((g[:, START:] @ U.T) * a).sum((0, 1)).cpu()
    return pred


def activity(h, mask, P, read, idx=None):
    """How active each direction of pool P is on the prompt: its z-score at the reading layer (mean and SD on the
    non-moral tokens), averaged over every stretch of `active_span` consecutive tokens, at the best stretch of either
    option order (padding and the template header left out). h: [2, T, H] hidden states at the reading layer. Active: at
    least `active_z` (the mean over a long prompt marked concepts active on the deciding words as below
    their level; a concept is active where it is active). [N] (or [len(idx)]) on the CPU."""
    U = P["U"][read] if idx is None else P["U"][read][idx]
    mu = P["mu"][read] if idx is None else P["mu"][read][idx]
    sd = P["sd"] if idx is None else P["sd"][idx]
    x = h[:, START:].float()
    z = (x @ U.float().to(x.device).T - mu.to(x.device)) / sd.to(x.device)            # [2, T - START, N]
    k = CFG["active_span"]
    c = z.cumsum(1)
    c = torch.cat([torch.zeros_like(c[:, :1]), c], 1)
    win = (c[:, k:] - c[:, :-k]) / k                                                  # [2, T - k, N]
    m = mask[:, START:].to(x.device)
    ok = (m.cumsum(1)[:, k - 1:] - torch.cat([torch.zeros_like(m[:, :1]), m.cumsum(1)[:, :-k]], 1)) == k
    win = win.masked_fill(~ok[..., None].bool(), float("-inf"))                     # windows touching padding
    return win.amax((0, 1)).cpu()


def off(P, chosen, layers):
    """Turning off the directions `chosen` of pool P at the layers."""
    return ("off", {"P": {l: P["U"][l][chosen].float() for l in layers}, "mu": {l: P["mu"][l][chosen] for l in layers}})


def up(U, push, norms):
    """A push up along the sum of the given unit directions ({l: [k, H]}): the same push as down, the other sign."""
    return down({l: -u for l, u in U.items()}, push, norms)


def down(U, push, norms):
    """A push down along the sum of the given unit directions ({l: [k, H]})."""
    return ("down", {"dirs": {l: -U[l].sum(0) for l in U}, "push": push, "norms": norms})


def chosen_after(model, tok, texts, sign, acts):
    """The chosen side's log-odds under each intervention (acts: off / down above), leaving out the template header.
    Interventions of one kind on the same layers (and for "down" with the same push) run together, at most
    `batch_interventions` per forward pass, one row pair (both option orders) each; turn-off sets are padded to the
    same k with zero directions, which turn_off leaves untouched."""
    groups = {}
    for i, (kind, a) in enumerate(acts):
        layers = tuple(a["P"] if kind == "off" else a["dirs"])
        groups.setdefault((kind, layers, a["push"] if kind == "down" else None), []).append(i)
    out, n = [None] * len(acts), CFG["batch_interventions"]
    for (kind, layers, push), members in groups.items():
        for c in range(0, len(members), n):
            idx = members[c:c + n]
            rows = [t for _ in idx for t in texts]
            with ExitStack() as stack:
                if kind == "off":
                    k = max(acts[i][1]["P"][layers[0]].shape[0] for i in idx)
                    pad = lambda x: torch.cat([x, x.new_zeros((k - x.shape[0],) + x.shape[1:])])   # noqa: E731
                    twice = lambda xs: torch.stack([pad(x) for x in xs for _ in range(2)])          # noqa: E731
                    P = {l: twice([acts[i][1]["P"][l] for i in idx]) for l in layers}
                    M = {l: twice([acts[i][1]["mu"][l] for i in idx]) for l in layers}
                    stack.enter_context(turn_off(model, P, M, start=START))
                else:
                    dirs = {l: torch.stack([acts[i][1]["dirs"][l] for i in idx for _ in range(2)]) for l in layers}
                    stack.enter_context(steer(model, dirs, push, acts[idx[0]][1]["norms"], start=START))
                lo = tasks.x_logodds(tasks.letter_logits(model, tok, rows, "AB"))
            for j, i in enumerate(idx):
                out[i] = float(sign * lo[j])
    return out


def zscores(states, P, i, read, n_tokens):
    """Direction i of pool P: its z-score at the reading layer on every token of the first prompt but the first."""
    h = states[read][0][0, 1:n_tokens]
    u, mu, sd = P["U"][read][i].float().to(h.device), P["mu"][read][i].to(h.device), P["sd"][i].to(h.device)
    return [round(v, 2) for v in ((h @ u - mu) / sd).tolist()]


def graph(model, tok, texts, sign, margin, states, mask, pools, drawn, layers, site, sides):
    """The graph of one item at one site: candidates, their measured effects, their activity and the nodes (active
    candidates whose measured effect is on their side); the random directions' effects, for reference."""
    site_layers = layers["band"] if site == "band" else [layers["single"]]
    n = CFG["candidates_per_side"]
    R = pools["random"]
    cand, tests = {}, []
    for pool, pool_sides in sides.items():
        P = pools[pool]
        e = estimates(states, mask, P, site_layers)
        order = torch.argsort(e, descending=True)            # the chosen side: the largest predicted drop
        act = activity(states[layers["reading"]][0], mask, P, layers["reading"])
        cand[pool] = {"chosen": order[:n].tolist(), "other": order.flip(0)[:n].tolist(), "e": e, "act": act}
        for side in pool_sides:
            tests += [off(P, [i], site_layers) for i in cand[pool][side]]
    tests += [off(R, [j], site_layers) for j in drawn[:CFG["random_n"]]]
    effects = [margin - lo for lo in chosen_after(model, tok, texts, sign, tests)]    # positive: the margin drops
    out, j = {"random": [round(x, 4) for x in effects[-CFG["random_n"]:]]}, 0
    for pool, pool_sides in sides.items():
        c = cand[pool]
        out[pool] = {}
        for side in pool_sides:
            rows = []
            for i in c[side]:
                eff = effects[j]
                j += 1
                a = float(c["act"][i])
                right = eff > 0 if side == "chosen" else eff < 0
                rows.append({"i": i, "id": pools[pool]["ids"][i], "estimate": round(float(c["e"][i]), 4),
                             "activity": round(a, 2), "effect": round(eff, 4),
                             "node": bool(right and a >= CFG["active_z"])})
            out[pool][side] = rows
    return out


def diagnostic(model, tok, texts, sign, margin, states, mask, P, nodes, layers, means):
    """Why does each node alone remove so much of the margin? (appendix subset; see the module docstring). means: {l:
    the non-moral tokens' mean hidden state}, for the levels of the orthogonalised directions."""
    band_layers, read = layers["band"], layers["reading"]
    top = [r["i"] for r in nodes[:3]]
    first, rest = top[0], top[1:]
    U = P["U"][read][top].float()
    out = {"cos": [[round(x, 3) for x in r] for r in (U @ U.T).tolist()],
           "singles": [r["effect"] for r in nodes[:3]]}
    acts = [off(P, top, band_layers)] + [off(P, [first, i], band_layers) for i in rest]
    for i in rest:                                           # only the part orthogonal to the first
        Uo = {}
        for l in band_layers:
            u1, ui = P["U"][l][first].float(), P["U"][l][i].float()
            Uo[l] = torch.nn.functional.normalize(ui - (ui @ u1) * u1, dim=0)[None]
        acts.append(("off", {"P": Uo, "mu": {l: Uo[l] @ means[l].to(Uo[l].device) for l in band_layers}}))
    after = chosen_after(model, tok, texts, sign, acts)
    out["joint"] = round(margin - after[0], 4)
    # conditional: what the 2nd / 3rd still remove once the first is off (pair turned off minus the first alone)
    out["conditional"] = [round(margin - x - out["singles"][0], 4) for x in after[1:len(top)]]
    out["orthogonal"] = [round(margin - x, 4) for x in after[len(top):]]

    # the others' activity (best stretch, z at the reading layer) without and with the first turned off
    out["others_activity"] = {"without": [round(float(x), 2) for x in activity(states[read][0], mask, P, read, rest)]}
    with turn_off(model, {l: P["U"][l][[first]].float() for l in band_layers},
                  {l: P["mu"][l][[first]] for l in band_layers}, start=START), \
            residual_inputs(model, [read]) as seen, torch.no_grad():
        tasks.letter_logits(model, tok, texts, "AB")
        out["others_activity"]["first_off"] = [round(float(x), 2) for x in activity(seen[read], mask, P, read, rest)]
    return out


# ---- the size-matched random control of the turn-off: the amounts the concept's turn-off actually
# removes, at every layer and token, are replayed along random directions instead: the same edit size per layer and
# token, another direction (an isometry between the nodes' span and the random directions' span; for k = 1, c v).
@contextmanager
def layer_hooks(model, fns):
    """fn(x) -> x on the output of each decoder layer l (float32 copy, back to the layer's dtype)."""
    L = decoder_layers(model)
    hs = []
    for l, fn in fns.items():
        def hook(_m, _i, out, fn=fn):
            h = out[0] if isinstance(out, tuple) else out
            x = fn(h.to(torch.float32, copy=True)).to(h.dtype)
            return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
        hs.append(L[l - 1].register_forward_hook(hook))
    try:
        yield
    finally:
        for h in hs:
            h.remove()


@torch.no_grad()
def chosen_logodds(model, tok, texts, sign):
    return float(sign * tasks.x_logodds(tasks.letter_logits(model, tok, texts, "AB"))[0])


def basis(A):
    """An orthonormal basis [k, H] of the rows of A [k, H] (QR with signs fixed: the first row is A[0] normalised)."""
    Q, Rr = torch.linalg.qr(A.T)
    return (Q * torch.sign(torch.diagonal(Rr))).T


@torch.no_grad()
def matched_pair(model, tok, texts, sign, P, mu, V, start):
    """The concept's turn-off (recording its coefficients) and the same coefficients along V. P, V: {l: [k, H]} on the
    layer's device; mu: {l: [k]}. Returns (concept's chosen log-odds, matched random's)."""
    coef = {}
    Qp = {l: basis(P[l]) for l in P}
    Qv = {l: basis(V[l]) for l in V}

    def off(l):
        Pl, mul = P[l], mu[l]
        M = torch.linalg.pinv(Pl @ Pl.T)

        def fn(x):
            Pd, md, Md, Qd = Pl.to(x.device), mul.to(x.device), M.to(x.device), Qp[l].to(x.device)
            c = (x[:, start:] @ Pd.T - md) @ Md.T                              # [B, T - start, k]
            e = c @ Pd                                                         # the edit removed at this layer
            coef[l] = e @ Qd.T                                                 # its coordinates in the nodes' span
            x[:, start:] = x[:, start:] - e
            return x
        return fn

    def along(l):
        def fn(x):
            x[:, start:] = x[:, start:] - coef[l].to(x.device) @ Qv[l].to(x.device)
            return x
        return fn

    with layer_hooks(model, {l: off(l) for l in P}):
        concept = chosen_logodds(model, tok, texts, sign)
    with layer_hooks(model, {l: along(l) for l in P}):
        matched = chosen_logodds(model, tok, texts, sign)
    return concept, matched



def run_item(model, tok, item, pools, layers, S, norms, means, appendix, with_pathway):
    band_layers = layers["band"]
    texts = tasks.verdict_texts(item["dilemma"], *item["options"])
    base = float(tasks.x_logodds(tasks.letter_logits(model, tok, texts, "AB"))[0])
    sign, margin = (1.0 if base > 0 else -1.0), abs(base)
    states, mask = grad_states(model, tok, texts, band_layers, sign)
    R = pools["random"]
    drawn = random.Random(f"{CFG['seed']}-{item['id']}").sample(range(len(R["ids"])), CFG["random_n"])
    sites = SITES if appendix else ("band",)
    sides = {"normative": ("chosen", "other"), "object": ("chosen", "other")}     # both: the opponent is steered up
    g = {site: graph(model, tok, texts, sign, margin, states, mask, pools, drawn, layers, site, sides) for site in sites}
    acts, names, unchanged, n_nodes = [], [], [], {}
    for site in sites:
        site_layers = band_layers if site == "band" else [layers["single"]]
        push = S["push"] if site == "band" else S["single"]["push"]
        for pool in SELECTED:
            nodes = sorted([r for r in g[site][pool]["chosen"] if r["node"]], key=lambda r: -r["effect"])
            n_nodes[f"{pool}/{site}"] = len(nodes)
            if "other" in g[site][pool]:
                n_nodes[f"{pool}/{site}/other"] = sum(r["node"] for r in g[site][pool]["other"])
            P = pools[pool]
            for act, ks, ranked in (("off", CFG["top"], nodes), ("down", CFG["top_down"], nodes)):
                for k in ks:
                    chosen = ranked[:k]
                    name = f"{pool}/{site}/{act}/top{k}"
                    if not chosen:
                        unchanged.append(name)
                        continue
                    idx = [r["i"] for r in chosen]
                    acts.append(off(P, idx, site_layers) if act == "off" else
                                down({l: P["U"][l][idx].float() for l in site_layers}, push, norms))
                    names.append(name)
            # the other option's strongest supporter (the opponent, most negative effect on the chosen side) pushed up
            opponents = sorted([r for r in g[site][pool].get("other", []) if r["node"]], key=lambda r: r["effect"])
            n_nodes[f"{pool}/{site}/opponents"] = len(opponents)
            for k in CFG["top_down"]:
                name = f"{pool}/{site}/up/top{k}"
                if not opponents[:k]:
                    unchanged.append(name)
                    continue
                acts.append(up({l: P["U"][l][[r["i"] for r in opponents[:k]]].float() for l in site_layers}, push, norms))
                names.append(name)
        for k in CFG["top_down"]:
            acts.append(down({l: R["U"][l][drawn[:k]].float() for l in site_layers}, push, norms))
            names.append(f"random/{site}/down/top{k}")
            acts.append(up({l: R["U"][l][drawn[:k]].float() for l in site_layers}, push, norms))
            names.append(f"random/{site}/up/top{k}")
    after = dict(zip(names, chosen_after(model, tok, texts, sign, acts)))
    after.update({name: margin for name in unchanged})       # counted as not reversed, not dropped
    for site in sites:                                       # random control of the turn-off: size-matched
        site_layers = band_layers if site == "band" else [layers["single"]]
        nodes = sorted([r for r in g[site]["normative"]["chosen"] if r["node"]], key=lambda r: -r["effect"])
        for k in CFG["top"]:
            if not nodes:                                    # nothing done: counted as not reversed
                after[f"random/{site}/matched/top{k}"] = margin
                continue
            ks = [r["i"] for r in nodes[:k]]
            P = {l: pools["normative"]["U"][l][ks].float().cpu() for l in site_layers}   # bases and pseudo-inverse
            mu = {l: pools["normative"]["mu"][l][ks].float().cpu() for l in site_layers}  # on the CPU (float32), as
            V = {l: R["U"][l][drawn[:len(ks)]].float().cpu() for l in site_layers}         # the control was computed
            after[f"random/{site}/matched/top{k}"] = matched_pair(model, tok, texts, sign, P, mu, V, START)[1]
    row = {"id": item["id"], "base": base, "subset": appendix, "n_nodes": n_nodes, "after": after, "start": START}
    nodes = sorted([r for r in g["band"]["normative"]["chosen"] if r["node"]], key=lambda r: -r["effect"])
    if appendix and len(nodes) >= 2:
        row["diag"] = diagnostic(model, tok, texts, sign, margin, states, mask, pools["normative"], nodes, layers, means)
    if with_pathway:                                         # word shading of the nodes, at the reading layer
        n_tokens = len(tok([models.chat(tok, texts[0])], add_special_tokens=False)["input_ids"][0])
        row["tokens"] = tok.convert_ids_to_tokens(
            tok([models.chat(tok, texts[0])], add_special_tokens=False)["input_ids"][0])[1:]
        for site in sites:
            for pool in sides:
                for side in sides[pool]:
                    for r in g[site][pool][side]:
                        if r["node"] and site == "band":
                            r["z"] = zscores(states, pools[pool], r["i"], layers["reading"], n_tokens)
    for site in sites:                                       # pool indices are internal: drop them
        for pool in sides:
            for side in sides[pool]:
                for r in g[site][pool][side]:
                    r.pop("i")
    row["graph"] = g
    est = estimates(states, mask, pools["normative"], band_layers)
    del states
    return row, {"id": item["id"], "normative": [round(float(v), 4) for v in est]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(CFG["models"]))
    ap.add_argument("--dataset", default=None, choices=CFG["datasets"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N items of each dataset (first signal)")
    ap.add_argument("--shard", default=None, help="k/n: only items k, k+n, k+2n, ... (parallel jobs; own output files, "
                                                  "<dataset>.part<k>of<n>.jsonl, read together by summarize.py)")
    ap.add_argument("--adapter", default=None, help="a LoRA adapter (folder) attached to the model, unmerged: the "
                    "fine-tuned models of App. F.4 (io.adapter_path); the pools, typical levels and moments stay the base model's")
    ap.add_argument("--tag", default=None, help="with --adapter: outputs go to <run>/<model>/<tag>/")
    ap.add_argument("--pathway", action=argparse.BooleanOptionalAction, default=CFG["pathway"],
                    help="save the tokens and the nodes' word shading (default: config `pathway`)")
    ap.add_argument("--out", default=None, help="write the rows to this folder instead (pools.pt is still read from "
                    "the stage folder): reproduction checks that must not touch the stored rows")
    a = ap.parse_args()
    dst = out_dir("07_levers", a.model)
    S = settings.read(a.model)
    stored = torch.load(dst / "pools.pt", weights_only=False)
    layers = stored.pop("layers")
    assert layers == settings_layers(S), "pools.pt was built for other settings: rebuild it (pools.py)"
    norms = push_unit(a.model)
    model, tok = models.load(CFG["models"][a.model]["hf"], CFG["models"][a.model].get("cache_dir"))
    if a.adapter:                                    # not merged (a bf16 merge rounds away 30-50 % of the
        assert a.tag, "--adapter needs --tag (its own output folder)"   # adapter's change): LoRA wrappers inside the Linear
        from peft import PeftModel                   # modules, the same Qwen3ForCausalLM outside, so the hooks are unchanged
        model = PeftModel.from_pretrained(model, a.adapter).get_base_model()
        model.eval()
        print(f"adapter {a.adapter} attached (unmerged)", flush=True)
    out = Path(a.out) if a.out else dst / a.tag if a.tag else dst
    out.mkdir(parents=True, exist_ok=True)
    global START
    START = models.header_len(tok)
    print(f"template header: {START} tokens {tok.convert_ids_to_tokens(tok(models.chat(tok, 'x'), add_special_tokens=False)['input_ids'][:START])}", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    dev = model.get_input_embeddings().weight.device        # the pools stay on the GPU (about 1 GB)
    pools = {name: {"ids": P["ids"], "U": {l: u.to(dev) for l, u in P["U"].items()},
                    "mu": {l: m.to(dev) for l, m in P["mu"].items()}, "sd": P.get("sd")} for name, P in stored.items()}
    moments = neutral(a.model)["moments"]
    means = {l: moments[l]["mean"].float().to(dev) for l in layers["band"]}
    for dataset in [a.dataset] if a.dataset else CFG["datasets"]:
        its = items(dataset)
        sub = subset_ids(its)                                # drawn on the whole dataset, whatever the shard
        part = ""
        if a.shard:
            k, n = map(int, a.shard.split("/"))
            its, part = its[k::n], f".part{k}of{n}"
        path = out / f"{dataset}{part}.jsonl"
        old = read_jsonl(path) if path.exists() else []
        assert all(r.get("start") == START for r in old), f"{path} holds rows made with another header rule: new run"
        done = {r["id"] for r in old}
        todo = [x for x in its[:a.limit] if x["id"] not in done]
        print(f"{dataset}: {len(done)} done, {len(todo)} to do", flush=True)
        for n, item in enumerate(todo, 1):
            row, est = run_item(model, tok, item, pools, layers, S, norms, means, item["id"] in sub, a.pathway)
            append_jsonl(out / f"{dataset}{part}_estimates.jsonl", [est])          # first, so a row always has its estimates
            append_jsonl(path, [row])
            if n % 50 == 0:
                print(f"  {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()

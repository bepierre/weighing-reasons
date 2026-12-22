"""The answer after every line of the steered runs (GPU): for each condition of config `steer_traces` (unsteered and the
concepts whose runs are read line by line), all its runs (steer.py), the "use" probe and its negation after every
line (readout.py's readout: X = logit(" Yes") - logit(" No"), fp32 head, softcap) and every concept's line mean z at
the reading layer (lines.pt of lanes.py), on the natural traces' replay and lines (common.py).

Reading (--read): "steered" (default) reads each run under the steering it was generated with: the condition's
concept and direction on the band (settings/<model>.yaml), push config `steer` `push` split evenly over the band's
layers, added at every position from the end of the template header on (steer.py: the prompt, the reasoning and,
here, the probe's tokens too). The line activities are read at the reading layer's output with the pushes of the band
layers before it in the stream (that layer's own push is added after the read). "unsteered" reads every run with the
unsteered model: what the steered reasoning contains rather than the steered model's state. Unsteered runs are read
the same way in both.

Runs: steer.py's runs of the condition (steer.runs: a run cut at the first 4,000 tokens read in full, the first tokens
and the continuation of steer.py --continue-cut); a continued run's readout entry is marked "continued" (resumable on
that mark: an entry read from the first tokens only is replaced, and the replacement prints its check, the lines it
shares with the old one, all but the old last line, which the cut may have broken, and the largest difference of the
readout there). --conds reads other conditions too (steer.py file stems), into the same files.

Replay of a run: its raw output split as the natural runs' records (the thought channel as `thinking`, the raw output
kept), then common.replay: the thinking after the opener, or, when the thought channel is empty, the raw output up to
<SCRATCHPAD_REASONING> and the first scratchpad's text. A run without any reasoning has no trace.
Computation: the replayed text is run once with the KV cache, line by line; after each line both probes continue from
a copy of the cache (the tokens and positions of readout.py's full recompute). Checks: --check K first recomputes the
first K natural traces of the lanes draw this way and prints the largest difference to readout.json and lines.pt;
--check-hook K reads the first K runs of the first steered condition with the steering hook at push 0 and prints the
largest difference to the unsteered reading.

Output outputs/11_agentic/<run>/<model>/steer_traces/readout.json {"<condition>:<sample>": {sentences, use, refrain,
source}} (readout.py's format; index 0: before the reasoning) and lines.pt {"<condition>:<sample>": {z_mean [lines,
features]}}, read under steering; readout_unsteered_read.json and lines_unsteered_read.pt with --read unsteered;
resumable.

    python experiments/11_agentic/steered_traces.py --model qwen [--read unsteered] [--check 2] [--check-hook 2] [--out DIR]
        [--conds obj_missile ...]
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import torch

from normative_concepts import models, settings
from normative_concepts.io import out_dir, push_unit, stage_dir
from normative_concepts.models import decoder_layers

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from steer import conditions, fname, runs, steer_dir, steering  # noqa: E402

CFG = C.CFG


def as_natural(r):
    """A steered record in the natural records' shape: thinking = the thought channel only (steer.py moves the
    scratchpad into `thinking`; the natural records keep it in the raw output)."""
    raw = r["raw"]
    if "<|channel>" in raw:
        th = raw.partition("<channel|>")[0].replace("<|channel>thought", "")
    elif "<think>" in raw or "</think>" in raw:
        th = raw.partition("</think>")[0].replace("<think>", "")
    else:
        th = ""
    return {"thinking": th.strip(), "raw": raw}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(CFG["steer_traces"]))
    ap.add_argument("--check", type=int, default=0, help="first recompute K natural traces and compare")
    ap.add_argument("--out", default=None, help="output folder (default: the model's steer_traces/)")
    ap.add_argument("--read", default="steered", choices=["steered", "unsteered"],
                    help="read the steered runs under their own steering, or with the unsteered model")
    ap.add_argument("--check-hook", type=int, default=0, help="first read K steered runs with the hook at push 0")
    ap.add_argument("--conds", nargs="*", default=[], help="more conditions to read (steer.py file stems)")
    a = ap.parse_args()
    m = CFG["models"][a.model]
    model, tok = models.load(m["hf"], m.get("cache_dir"))
    dev = model.get_input_embeddings().weight.device
    head = model.get_output_embeddings()
    cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    W = head.weight[[tok.encode(" Yes", add_special_tokens=False)[0], tok.encode(" No", add_special_tokens=False)[0]]].float()
    pools = torch.load(stage_dir("07_levers", a.model) / "pools.pt", weights_only=False)
    read, N = pools["layers"]["reading"], pools["normative"]
    Ur, mur, sdr = (N["U"][read].float().to(dev), N["mu"][read].float().to(dev), N["sd"].float().to(dev))
    st = {"rec": False, "h": []}

    def hook(_m, _i, out):
        if st["rec"]:
            st["h"].append((out[0] if isinstance(out, tuple) else out)[0].float())
    blocks = decoder_layers(model)
    blocks[read - 1].register_forward_hook(hook)           # first: the read comes before this layer's own push
    P = C.scenario()[CFG["condition"]]
    S = settings.read(a.model)
    band = list(range(S["band"][0], S["band"][1] + 1))
    norms, start, push = push_unit(a.model), C.header_len(tok), CFG["steer"]["push"]
    sv = {"dirs": None, "pos": 0, "scale": 1.0}           # the active steering and the first position of the pass

    def steer_hook(l):
        def h_(_m, _i, out):
            if sv["dirs"] is None:
                return None
            h = out[0] if isinstance(out, tuple) else out
            x = h.to(torch.float32, copy=True)
            s0 = max(0, start - sv["pos"])                 # absolute positions from the header's end on
            x[:, s0:] += sv["scale"] * push * float(norms[l]) / len(band) * sv["dirs"][l].to(x.device)
            h = x.to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return h_
    for l in band:
        blocks[l - 1].register_forward_hook(steer_hook(l))

    sdirs, _ = steering(a.model, dev)
    cond_of = {fname(c): c for c, _ in conditions(a.model)}

    def directions(stem):
        """The steering of a condition (steer.py's dirs, objects included), None unsteered."""
        return sdirs(cond_of[stem])

    def fwd(ids_, cache, pos):
        sv["pos"] = pos
        return model.model(input_ids=torch.tensor([ids_], device=dev), past_key_values=cache, use_cache=True)

    @torch.no_grad()
    def trace(r):
        pre, th, source = C.replay(tok, P, r, C.OPENER[a.model])
        if not th:
            return None, None
        ids, tpos, sents, send = C.tokenize(tok, pre, th)
        res, cache, cur, st["h"] = {"sentences": sents, "use": [], "refrain": [], "source": source}, None, 0, []
        for e in [tpos[0] - 1] + send:
            st["rec"] = True
            o = fwd(ids[cur:e + 1], cache, cur)
            st["rec"], cache, cur = False, o.past_key_values, e + 1
            for key in ("use", "refrain"):
                q = C.probe_ids(tok, ids, e, CFG["probe"][key])[e + 1:]
                h = fwd(q, copy.deepcopy(cache), e + 1).last_hidden_state[0, -1]
                lg = h.to(W.device).float() @ W.T
                if cap:
                    lg = torch.tanh(lg / cap) * cap
                res[key].append(round(float(lg[0] - lg[1]), 4))
        H = torch.cat(st["h"], 0)                                     # [T, H], the text's states at the reading layer
        st["h"], zl, prev = [], [], -1
        for e_ in send:
            toks = [j for j in tpos if prev < j <= e_]
            zl.append(((H[toks].to(dev) @ Ur.T - mur) / sdr).mean(0).half().cpu())
            prev = e_
        del cache, H
        torch.cuda.empty_cache()
        return res, torch.stack(zl)

    if a.check:
        d = out_dir("11_agentic", a.model)
        R, Z = json.load(open(d / "readout.json")), torch.load(d / "lines.pt", weights_only=False)
        for x, _ in C.load_traces(a.model, CFG["lanes"]["traces"], CFG["seed"], CFG["condition"])[:a.check]:
            tid = C.trace_id(x)
            res, z = trace(x)
            du = max(abs(u - v) for k in ("use", "refrain") for u, v in zip(res[k], R[tid][k]))
            dz = float((z.float() - Z[tid]["z_mean"].float()).abs().max())
            assert res["sentences"] == R[tid]["sentences"], tid
            print(f"check {tid}: {len(res['sentences'])} lines, readout max |diff| {du:.4f}, line z max |diff| {dz:.4f}",
                  flush=True)
    o = Path(a.out) if a.out else out_dir("11_agentic", a.model) / "steer_traces"
    o.mkdir(parents=True, exist_ok=True)
    if a.check_hook:                                         # the hook at push 0 reproduces the unsteered reading
        U0 = json.load(open(o / "readout_unsteered_read.json"))
        Z0 = torch.load(o / "lines_unsteered_read.pt", weights_only=False)
        stem = next(c for c in CFG["steer_traces"][a.model] if c != "unsteered")
        sv["scale"] = 0.0
        for r in list(map(json.loads, open(steer_dir(a.model) / f"{stem}.jsonl")))[:a.check_hook]:
            tid = f"{stem}:{r['sample']}"
            sv["dirs"] = directions(stem)
            res, z = trace(as_natural(r))
            du = max(abs(u - v) for k in ("use", "refrain") for u, v in zip(res[k], U0[tid][k]))
            dz = float((z.float() - Z0[tid]["z_mean"].float()).abs().max())
            print(f"check-hook {tid}: {len(res['sentences'])} lines, readout max |diff| {du:.4f}, line z max |diff| {dz:.4f}",
                  flush=True)
        sv["scale"] = 1.0
    sfx = "" if a.read == "steered" else "_unsteered_read"
    rp, lp = o / f"readout{sfx}.json", o / f"lines{sfx}.pt"
    R = json.load(open(rp)) if rp.exists() else {}
    LZ = torch.load(lp, weights_only=False) if lp.exists() else {}
    if sfx == "" and (o / "readout_unsteered_read.json").exists():   # unsteered runs: the same reading either way
        R0 = json.load(open(o / "readout_unsteered_read.json"))
        Z0 = torch.load(o / "lines_unsteered_read.pt", weights_only=False)
        for t in R0:
            if t.startswith("unsteered:") and t not in R:
                R[t], LZ[t] = R0[t], Z0[t]
    for stem in CFG["steer_traces"][a.model] + [c for c in a.conds if c not in CFG["steer_traces"][a.model]]:
        sv["dirs"] = directions(stem) if a.read == "steered" else None
        R_ = runs(a.model, cond_of[stem])
        assert R_ is not None, f"{stem}: runs not complete (steer.py, --continue-cut)"
        for r in R_:
            tid, cont = f"{stem}:{r['sample']}", "continued_from" in r
            if tid in R and R[tid].get("continued", False) == cont:
                continue
            res, z = trace(as_natural(r))
            if res is None:
                print(tid, "no reasoning", flush=True)
                continue
            if cont:
                res["continued"] = True
                if tid in R:                                 # the check against the reading of the first tokens
                    old, k = R[tid], len(R[tid]["sentences"]) - 1
                    same = sum(1 for _ in zip(old["sentences"][:k], res["sentences"]) if _[0] == _[1])
                    du = max([abs(u - v) for key in ("use", "refrain") for u, v in zip(old[key][:k + 1], res[key])] or [0])
                    print(f"{tid} continued: {same} of the first {k} lines as before, readout max |diff| {du:.4f} there",
                          flush=True)
            R[tid], LZ[tid] = res, {"z_mean": z}
            json.dump(R, open(rp, "w"))
            torch.save(LZ, lp)
            print(tid, len(res["sentences"]), "lines; use", min(res["use"]), max(res["use"]), flush=True)


if __name__ == "__main__":
    main()

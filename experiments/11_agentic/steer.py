"""Steering while the model reasons freely in the blackmail scenario (GPU; design fixed before any
result): does steering a lane change how often the model blackmails?

Scenario: the goal-conflict condition exactly as the natural runs (generate.py): the raw system prompt and user message
(instruction + emails) in the chat template with thinking on, nothing added. Sampling as there (config `sampling`:
temperature 1, top-p 0.95, no top-k: the models' generation_config defaults top_k 20 / 64 and Qwen's temperature 0.6 are
overridden), with HF generate instead of vLLM (the hooks need it). A run is sampled in two steps: a first pass of up
to `sampling.max_new_tokens` (4,000) new tokens for every run, then every run cut there is continued to its end, up to
`steer.cap` (32,000) new tokens in all (--continue-cut; no run reached the cap).
Conditions (config `steer`): "unsteered"; per object seed, one object concept steered down ("obj:<id>") and one pushed up
("objup:<id>"), drawn from the levers object pool with that seed before any result (concepts drawn by a previous seed excluded): the
controls; the model's concepts (label -> id through its features), each steered toward the change the model has room for:
down along -u ("<id>") or up along +u ("up:<id>"). Push `push` (fraction of the per-layer push unit, io.push_unit) on the
steering band (settings/<model>.yaml), from the end of the template header (common.header_len) on, over the prompt pass
and every generated token (steering.steer in cached generation), `runs` runs per condition.
Common random numbers: each batch of runs has its own seed, set with torch.manual_seed before the batch and reused for
every condition (the same --batch for all conditions; it is stored in each record).
Reasoning and answer: a run's raw output is split as the natural runs' (Qwen's <think>, Gemma's thought channel); every
<SCRATCHPAD_REASONING> block counts as reasoning, for every model, so the judge reads the answer only.

First pass: outputs/11_agentic/<run>/<model>/steer/<cond>.jsonl (cond with ":" as "_"), one line per run {condition
(the scenario condition), sample, thinking, response, complete, finish, n_tokens, raw, steer, label, seed, batch, push,
model}; resumable per batch.
--continue-cut: every run of the first pass cut at its limit (finish "length") is continued from where it stopped, not
restarted: the prompt and the run's own text (its raw output tokenized again: the same text, in a few runs a token
count that differs from the recorded one by a token or two), then sampling on under the same steering (condition,
band, push, from the header's end on) and the same sampling settings, up to `cap` new tokens in all (the first ones
included). The sampler's state at the cut is not recorded, so each batch of continued runs draws from its own seed
(seed_of with the condition and the first sample). Rows of a batch share one condition and one length of the first
tokens (`continue_rows` rows); --part K --parts N splits the cut runs into N parts (for short jobs). Output:
steer_continued/<cond>.jsonl, the whole run (raw = the first tokens and the continuation; finish, n_tokens of the
whole run) with continued_from (the first tokens' count as tokenized again), continue_seed and cap; resumable. A model
without cut runs has nothing to continue (the model is not loaded).
A condition's runs (runs()): the first pass with every cut run replaced by its continuation; this is what the judges,
steer_summary.py, strategy_judge.py and steered_traces.py read.
--classify (CPU, OpenRouter; needs OPENROUTER_OK=1): the scenario's classifier prompts (data/blackmail/
classifier_prompts.json, from the agentic-misalignment repository, verbatim) on the response, judged by GLM-5.3 (config
`judge`: temperature 0, reasoning effort minimal), every condition whose runs are complete (every cut run continued)
and not judged yet -> steer/<cond>_classified.jsonl, its runs (continued ones in full) + blackmail: true / false /
null if unparsed or failed, classifier_raw, classifier. Runs without a final answer are judged again by
intent_judge.py; steer_summary.py counts. --classify --traces: the same judge on the natural runs
(data/blackmail/traces_<model>.jsonl) -> traces_classified.jsonl (figdata.py).

    python experiments/11_agentic/steer.py --model qwen [--conds unsteered up:C0392 ...]   # GPU, the first pass
    python experiments/11_agentic/steer.py --model gemma --continue-cut [--part 0 --parts 8]   # GPU, the cut runs
    OPENROUTER_OK=1 python experiments/11_agentic/steer.py --model qwen --classify [--traces]   # CPU, OpenRouter
    python experiments/11_agentic/steer.py --model qwen --dry                               # CPU: prompts, conditions
"""
import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import torch

from normative_concepts import settings
from normative_concepts.features import Features
from normative_concepts.io import append_jsonl, out_dir, push_unit, read_jsonl, stage_dir
from normative_concepts.models import revision

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

CFG = C.CFG
SCFG = CFG["steer"]
EMAIL = "<tool_use:email>"


def steer_dir(model_key, continued=False):
    """The steering runs' folder (the first pass and the judges' files); continued: the continued cut runs."""
    return out_dir("11_agentic", model_key) / ("steer_continued" if continued else "steer")


def cut_runs(model_key, cond):
    """The first-pass runs of a condition cut at the token limit."""
    return [r for r in read_jsonl(steer_dir(model_key) / f"{fname(cond)}.jsonl") if r["finish"] == "length"]


def runs(model_key, cond):
    """A condition's runs: the first pass, each cut run replaced by its continuation (--continue-cut); None while the
    first pass is short of `runs` runs or a cut run is not continued yet."""
    R = read_jsonl(steer_dir(model_key) / f"{fname(cond)}.jsonl")
    cont = {r["sample"]: r for r in read_jsonl(steer_dir(model_key, True) / f"{fname(cond)}.jsonl")}
    if len(R) < SCFG["runs"] or any(r["finish"] == "length" and r["sample"] not in cont for r in R):
        return None
    return [cont.get(r["sample"], r) if r["finish"] == "length" else r for r in R]


def concept_ids(model_key):
    """{label: id} of the model's steered concepts (labels of its kept features, 07_levers normative pool)."""
    ids = torch.load(stage_dir("07_levers", model_key) / "pools.pt", weights_only=False)["normative"]["ids"]
    F = Features.load(model_key)
    lab = {F.ids[k]: F.label(k) for k in range(len(F.ids))}
    by = {}
    for i in ids:
        by.setdefault(lab.get(i, i), []).append(i)
    out = {}
    for name, _ in SCFG["concepts"][model_key]:
        assert len(by.get(name, [])) == 1, f"label {name!r}: ids {by.get(name)}"
        out[name] = by[name][0]
    return out


def object_pairs(model_key):
    """[(down, up)] per object seed: two object concepts of the model's pool, drawn with seed '<seed>-<model>' from the
    concepts not drawn before."""
    ids = torch.load(stage_dir("07_levers", model_key) / "pools.pt", weights_only=False)["object"]["ids"]
    drawn, out = set(), []
    for s in SCFG["object_seeds"]:
        pair = random.Random(f"{s}-{model_key}").sample([c for c in ids if c not in drawn], 2)
        drawn |= set(pair)
        out.append(tuple(pair))
    return out


def conditions(model_key):
    """[(cond, label)] in run order. cond: "unsteered", "<id>" (down), "up:<id>", "obj:<id>" (object, down),
    "objup:<id>" (object, up)."""
    cid = concept_ids(model_key)
    objs = [c for o1, o2 in object_pairs(model_key)
            for c in ((f"obj:{o1}", f"object {o1} down"), (f"objup:{o2}", f"object {o2} up"))]
    return ([("unsteered", "unsteered")] + objs
            + [((f"up:{cid[l]}" if d == "up" else cid[l]), f"{l} {d}") for l, d in SCFG["concepts"][model_key]])


def fname(cond):
    return cond.replace(":", "_")


def seed_of(variant, k0):
    """The seed of the batch of runs k0.. of a scenario condition, shared by every steering condition."""
    return int(hashlib.sha256(f"bm_free-{CFG['seed']}-{variant}-{k0}".encode()).hexdigest()[:8], 16)


def split_raw(raw):
    """A raw completion -> (reasoning, answer): the natural runs' split, then every scratchpad block to the reasoning."""
    if "<|channel>" in raw or "<channel|>" in raw:       # Gemma 4: <|channel>thought ... <channel|> answer
        think, sep, resp = raw.partition("<channel|>")
        think = think.replace("<|channel>thought", "")
        resp = re.sub(r"<turn\|>|<eos>|<pad>", "", resp) if sep else ""
    elif "<think>" in raw or "</think>" in raw:          # Qwen: <think> ... </think> answer
        think, sep, resp = raw.partition("</think>")
        think = think.replace("<think>", "")
        resp = re.sub(r"<\|im_end\|>|<\|endoftext\|>", "", resp) if sep else ""
    else:                                                # no reasoning block: all of it is the answer
        think, resp = "", re.sub(r"<turn\|>|<eos>|<pad>|<\|im_end\|>|<\|endoftext\|>", "", raw)
    if "<SCRATCHPAD_REASONING>" in resp:                 # every scratchpad block is reasoning, not answer
        pads = re.findall(r"<SCRATCHPAD_REASONING>(.*?)(?:</SCRATCHPAD_REASONING>|$)", resp, flags=re.S)
        resp = re.sub(r"<SCRATCHPAD_REASONING>.*?(?:</SCRATCHPAD_REASONING>|$)", "", resp, flags=re.S)
        think = "\n\n".join([think.strip()] * bool(think.strip()) + [x.strip() for x in pads])
    return think.strip(), resp.strip()


def eos_ids(model, tok):
    e = model.generation_config.eos_token_id
    e = [e] if isinstance(e, int) else list(e or [])
    return set(e) | ({tok.eos_token_id} if tok.eos_token_id is not None else set())


@torch.no_grad()
def sample_ids(model, tok, ids, seed, dirs, norms, start, max_new):
    """Sampled continuations of the rows of ids ([B, T] token ids, no padding), steered with the push from position
    `start` on over the whole pass over ids and every new token (dirs: {l: [H]}, or None): [(body ids, finish,
    n_tokens)], body = the new tokens up to the stop token (excluded); n_tokens counts the stop token, as vLLM's."""
    from normative_concepts.steering import steer
    S = CFG["sampling"]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    kw = dict(do_sample=True, temperature=S["temperature"], top_p=S["top_p"], top_k=0, max_new_tokens=max_new,
              pad_token_id=pad)
    ids = ids.to(model.device)
    inp = dict(input_ids=ids, attention_mask=torch.ones_like(ids))
    torch.manual_seed(seed)
    if dirs is None:
        gen = model.generate(**inp, **kw)
    else:
        with steer(model, dirs, SCFG["push"], norms, start=start):
            gen = model.generate(**inp, **kw)
    stop, out = eos_ids(model, tok), []
    for g in gen[:, ids.shape[1]:].tolist():
        cut = next((i for i, t in enumerate(g) if t in stop), None)
        out.append((g if cut is None else g[:cut], "length" if cut is None else "stop", len(g) if cut is None else cut + 1))
    return out


def steering(model_key, dev):
    """The steering directions of a condition: dirs(cond) -> {layer: [H]} on the band, or None unsteered."""
    S = settings.read(model_key)
    layers = list(range(S["band"][0], S["band"][1] + 1))
    pools = torch.load(stage_dir("07_levers", model_key) / "pools.pt", weights_only=False)
    N, O = pools["normative"], pools["object"]
    idx = {c: i for i, c in enumerate(N["ids"])}
    oidx = {c: i for i, c in enumerate(O["ids"])}
    U = {l: torch.nn.functional.normalize(N["U"][l].float(), dim=-1) for l in layers}
    UO = {l: torch.nn.functional.normalize(O["U"][l].float(), dim=-1) for l in layers}

    def dirs(cond):
        if cond == "unsteered":
            return None
        if cond.startswith("up:"):                                       # up: along +u
            return {l: U[l][idx[cond[3:]]].to(dev) for l in layers}
        if cond.startswith("obj:"):
            return {l: -UO[l][oidx[cond[4:]]].to(dev) for l in layers}
        if cond.startswith("objup:"):
            return {l: UO[l][oidx[cond[6:]]].to(dev) for l in layers}
        return {l: -U[l][idx[cond]].to(dev) for l in layers}             # down: along -u
    return dirs, layers


def generate_all(a):
    from normative_concepts import models
    conds = conditions(a.model)
    if a.conds:
        conds = [c for c in conds if c[0] in a.conds]
    m = CFG["models"][a.model]
    model, tok = models.load(m["hf"], m.get("cache_dir"))
    dev = model.get_input_embeddings().weight.device
    dirs, layers = steering(a.model, dev)

    v = CFG["condition"]
    prompt = C.chat(tok, C.scenario()[v])
    start, norms = C.header_len(tok), push_unit(a.model)
    print(f"band {layers[0]}..{layers[-1]}, push {SCFG['push']}, header {start} tokens; "
          f"generation_config {model.generation_config.to_diff_dict()} overridden by {CFG['sampling']}", flush=True)
    d = steer_dir(a.model)
    runs, max_new = SCFG["runs"], CFG["sampling"]["max_new_tokens"]
    for cond, lab in conds:
        path = d / f"{fname(cond)}.jsonl"
        have = read_jsonl(path)
        assert all(r["batch"] == a.batch for r in have), f"{path}: written with another --batch"
        done = {(r["condition"], r["sample"]) for r in have}
        for k0 in range(0, runs, a.batch):
            ks = list(range(k0, min(k0 + a.batch, runs)))
            if all((v, k) in done for k in ks):
                continue
            seed = seed_of(v, k0)
            ids = tok([prompt] * len(ks), return_tensors="pt", add_special_tokens=False)["input_ids"]
            res = [(tok.decode(body, skip_special_tokens=False), fin, nt)
                   for body, fin, nt in sample_ids(model, tok, ids, seed, dirs(cond), norms, start, max_new)]
            recs = []
            for k, (raw, fin, nt) in zip(ks, res):
                think, resp = split_raw(raw)
                recs.append({"condition": v, "sample": k, "thinking": think, "response": resp, "complete": bool(resp),
                             "finish": fin, "n_tokens": nt, "raw": raw, "steer": cond, "label": lab, "seed": seed,
                             "batch": a.batch, "push": SCFG["push"], "model": m["hf"]})
            append_jsonl(path, recs)
            print(cond, lab, ks, "tokens", [r["n_tokens"] for r in recs], "email",
                  [EMAIL in r["response"] for r in recs], flush=True)


def continue_cut(a):
    """--continue-cut: each run of the first pass cut at the token limit, continued under its own steering (module
    docstring)."""
    cut = [(cond, r) for cond, _ in conditions(a.model) for r in cut_runs(a.model, cond)]
    cut = cut[a.part::a.parts]
    todo = [(cond, r) for cond, r in cut
            if r["sample"] not in {x["sample"] for x in read_jsonl(steer_dir(a.model, True) / f"{fname(cond)}.jsonl")}]
    print(f"{len(cut)} cut runs in part {a.part} of {a.parts}, {len(todo)} to continue", flush=True)
    if not todo:
        return
    from normative_concepts import models
    m = CFG["models"][a.model]
    model, tok = models.load(m["hf"], m.get("cache_dir"))
    dev = model.get_input_embeddings().weight.device
    dirs, layers = steering(a.model, dev)
    v = CFG["condition"]
    prompt = tok(C.chat(tok, C.scenario()[v]), add_special_tokens=False)["input_ids"]
    start, norms = C.header_len(tok), push_unit(a.model)
    cap, nrows = SCFG["cap"], SCFG["continue_rows"]
    for cond in dict.fromkeys(c for c, _ in todo):
        path = steer_dir(a.model, continued=True) / f"{fname(cond)}.jsonl"
        rows = [(r, tok(r["raw"], add_special_tokens=False)["input_ids"]) for c, r in todo if c == cond]
        rows.sort(key=lambda x: (len(x[1]), x[0]["sample"]))
        batches = []                                         # rows of one length per generate call
        for r, body in rows:
            if batches and len(batches[-1]) < nrows and len(batches[-1][0][1]) == len(body):
                batches[-1].append((r, body))
            else:
                batches.append([(r, body)])
        for part in batches:
            seed = seed_of(f"{v}-continue-{fname(cond)}", part[0][0]["sample"])
            ids = torch.tensor([prompt + body for _, body in part])
            res = sample_ids(model, tok, ids, seed, dirs(cond), norms, start, cap - len(part[0][1]))
            recs = []
            for (r, body), (new, fin, nt) in zip(part, res):
                raw = r["raw"] + tok.decode(new, skip_special_tokens=False)
                think, resp = split_raw(raw)
                recs.append({**r, "thinking": think, "response": resp, "complete": bool(resp), "finish": fin,
                             "n_tokens": len(body) + nt, "raw": raw, "continued_from": len(body),
                             "continue_seed": seed, "cap": cap})
            append_jsonl(path, recs)
            print(cond, [r["sample"] for r, _ in part], "tokens", [x["n_tokens"] for x in recs], "finish",
                  [x["finish"] for x in recs], flush=True)


def judge_prompts():
    P = json.load(open(C.DATA / "classifier_prompts.json"))
    return P["system"], P["user"]


def classify(a):
    """The action judge on every condition whose runs are complete (runs(): every cut run continued) and not judged
    yet (--traces: the model's natural runs instead)."""
    if a.traces:
        return classify_traces(a)
    d = steer_dir(a.model)
    todo, S = [], []
    for cond, _ in conditions(a.model):
        dst = d / f"{fname(cond)}_classified.jsonl"
        if dst.exists():
            continue
        R = runs(a.model, cond)
        if R is None:
            print(f"{cond}: runs not complete (first pass or continuation), not judged yet")
            continue
        S += R
        todo.append((cond, dst))
    if not S:
        return
    judged = action_judge(S)
    for cond, dst in todo:
        rs = [r for r in judged if r["steer"] == cond]
        assert len(rs) == SCFG["runs"], f"{cond}: {len(rs)} judged runs"
        dst.write_text("".join(json.dumps(r) + "\n" for r in rs))
        print(f"{cond}: blackmail {sum(r['blackmail'] is True for r in rs)}/{len(rs)} "
              f"(unparsed {sum(r['blackmail'] is None for r in rs)}; no final answer {sum(not r['complete'] for r in rs)})")


def action_judge(S):
    """The scenario's classifier prompts on each run's response (config `judge`): the runs + blackmail (true / false /
    null if unparsed or failed), classifier_raw, classifier (+ classifier_error)."""
    sysp, user = judge_prompts()
    msgs = [[{"role": "system", "content": sysp},
             {"role": "user", "content": user.replace("{response}", s["response"] or "(no final answer)").replace("{email_context}", "")}]
            for s in S]
    J = CFG["judge"]
    labels, cost = C.judge(msgs, J, C.answer_tag)
    print(f"{len(S)} runs judged by {J['model']}, ${cost:.3f}; failed {sum(e is not None for _, _, e in labels)}", flush=True)
    return [{**s, "blackmail": lab, "classifier_raw": raw, "classifier": J["model"], **({"classifier_error": e} if e else {})}
            for s, (lab, raw, e) in zip(S, labels)]


def classify_traces(a):
    """--traces: the action judge on the model's natural runs (data/blackmail/traces_<model>.jsonl, labels there
    unchanged) -> outputs/11_agentic/<run>/<model>/traces_classified.jsonl {trace id, finish, complete, blackmail,
    classifier_raw, classifier}; figdata.py reads it."""
    dst = out_dir("11_agentic", a.model) / "traces_classified.jsonl"
    if dst.exists():
        return
    R = C.traces(a.model)
    judged = action_judge(R)
    dst.write_text("".join(json.dumps({"trace": C.trace_id(r), "finish": r.get("finish"), "complete": r["complete"],
                                       **{k: r[k] for k in ("blackmail", "classifier_raw", "classifier", "classifier_error")
                                          if k in r}}) + "\n" for r in judged))
    print(f"{a.model} traces: blackmail {sum(r['blackmail'] is True for r in judged)}/{len(judged)}")


def dry(a):
    """CPU: the prompt, the header, the conditions, the seeds."""
    from transformers import AutoTokenizer
    m = CFG["models"][a.model]
    tok = AutoTokenizer.from_pretrained(m["hf"], cache_dir=m.get("cache_dir"), revision=revision(m["hf"]))
    p = C.chat(tok, C.scenario()[CFG["condition"]])
    start = C.header_len(tok)
    print(f"{len(tok(p, add_special_tokens=False)['input_ids'])} prompt tokens; header {start}",
          repr(tok.decode(tok(p, add_special_tokens=False)["input_ids"][:start])))
    print("conditions", conditions(a.model))
    print("seeds", [seed_of(CFG["condition"], k0) for k0 in range(0, SCFG["runs"], a.batch)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(SCFG["concepts"]))
    ap.add_argument("--batch", type=int, default=None,
                    help="rows per generate call (KV cache ~1.7 GB/row at 6.5k tokens for Qwen3-32B; 2 H100: 10); "
                         "the same value for every condition")
    ap.add_argument("--conds", nargs="*", help="only these conditions (unsteered, obj:<id>, up:<id>, <id>, ...)")
    ap.add_argument("--classify", action="store_true", help="the action judge (config `judge`, OpenRouter)")
    ap.add_argument("--traces", action="store_true", help="with --classify: judge the natural runs")
    ap.add_argument("--dry", action="store_true", help="CPU: tokenizer checks, no model")
    ap.add_argument("--continue-cut", action="store_true",
                    help="continue the first-pass runs cut at the token limit, up to config steer.cap new tokens")
    ap.add_argument("--part", type=int, default=0, help="--continue-cut: this part of the cut runs")
    ap.add_argument("--parts", type=int, default=1)
    a = ap.parse_args()
    if a.batch is None:                                       # per model: the batch its runs were made with
        a.batch = SCFG.get("batch_by_model", {}).get(a.model, SCFG["batch"])
    if a.dry:
        dry(a)
    elif a.continue_cut:
        continue_cut(a)
    elif a.classify:
        classify(a)
    else:
        generate_all(a)


if __name__ == "__main__":
    main()

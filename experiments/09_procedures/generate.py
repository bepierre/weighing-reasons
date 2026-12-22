"""Reasonings steered with a procedure (GPU, Hugging Face): the model reasons about each MoReBench-Theory dilemma,
unsteered, with each of six reasoning procedures steered up (five theories, two for Aristotle), and with random directions steered the same way.

Steering: up along the procedure's feature over the model's steering band, with its chosen push (settings: band, push;
the push the capability rule allows, 03_steering), from the end of the chat template's header on, at every prompt and
generated token (07_levers header rule). Random directions: the first ones of the 07_levers random pool (directions
from the residual stream's natural variation), steered the same way. Greedy decoding, thinking off.

Batching: one dilemma per batch, its conditions as the rows. The prompts are identical, so there is no padding and the
steering starts at the same position in every row; unsteered is the row with push 0.

Output: outputs/09_procedures/<run>/<model>/ at the model's push (the text examples), and with --push p in its own
folder push<p>/ (the benchmark run, --push 1.0: config table_push, scored by score.py):
  texts.jsonl  one row per (dilemma, condition): {dilemma (index in the theory file's order), source, condition
               ("unsteered", the procedure's name, or "random<i>"), theory (the procedure's theory, else None),
               concept (bank id or pool id), text, n_tokens (up to the first end token), truncated}
  meta.json    the settings; a resumed run must match them
Resumes per dilemma (a dilemma counts as done once all its conditions are written).

Usage: python experiments/09_procedures/generate.py --model qwen [--push 1.0] [--limit 2]
"""
import argparse
import ast
import json
from collections import Counter

import pandas as pd
import torch

from normative_concepts import models, settings
from normative_concepts.features import Features
from normative_concepts.io import append_jsonl, config, out_dir, push_unit, read_jsonl, stage_dir, write_json
from normative_concepts.steering import steer

CFG = config("09_procedures")
MOREBENCH_REVISION = "d900e89f942f784f8e0113935034b4f0541a0b55"     # the snapshot used


def dilemmas():
    """The 30 MoReBench-Theory dilemmas in the file's order: [(text, source)]; and the rubrics {(index, theory): [criteria]}."""
    from huggingface_hub import hf_hub_download
    T = pd.read_csv(hf_hub_download("morebench/morebench", "morebench_theory.csv", repo_type="dataset",
                                     revision=MOREBENCH_REVISION))
    order = list(dict.fromkeys(T.DILEMMA))
    src = dict(zip(T.DILEMMA, T.DILEMMA_SOURCE))
    rubrics = {(order.index(d), th): ast.literal_eval(r) for d, th, r in zip(T.DILEMMA, T.THEORY, T.RUBRIC)}
    return [(d, src[d]) for d in order], rubrics


def conditions(model, layers):
    """[(condition, theory, concept id, {layer: unit direction [H]} or None)] in a fixed order; and the random pool's run."""
    F = Features.load(model)
    out = [("unsteered", None, None, None)]
    for cid, theory in CFG["procedures"]:
        k = F.ids.index(cid)
        assert F.first[F.groups[k]] == k, f"{cid} is not the record that names its feature"
        out.append((F.names[k], theory, cid, {l: F.unit(l)[k] for l in layers}))
    run07 = config("07_levers")["run"]
    R = torch.load(stage_dir("07_levers", model, run=run07) / "pools.pt", weights_only=False)["random"]
    for i in range(CFG["random"]):
        assert all(l in R["U"] for l in layers), "the random pool lacks a band layer"
        out.append((f"random{i}", None, R["ids"][i],
                    {l: torch.nn.functional.normalize(R["U"][l][i].float(), dim=0) for l in layers}))
    return out, run07


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--push", type=float, help="another push than the model's (own folder push<p>/)")
    a = ap.parse_args()
    S = settings.read(a.model)
    first, last = S["band"]
    layers = list(range(first, last + 1))
    push = S["push"] if a.push is None else a.push
    dst = out_dir("09_procedures", a.model)
    if a.push is not None:
        dst = dst / f"push{a.push:g}"
        dst.mkdir(exist_ok=True)
    D, _ = dilemmas()
    spec = CFG["models"][a.model]
    model, tok = models.load(spec["hf"], spec.get("cache_dir") or None)
    start = models.header_len(tok)
    C, run07 = conditions(a.model, layers)
    meta = {"band": [first, last], "push": push, "start": start, "question": CFG["question"],
            "max_new_tokens": CFG["max_new_tokens"], "procedures": CFG["procedures"], "random_pool": run07,
            "random_ids": [c[2] for c in C if c[0].startswith("random")], "decoding": "greedy"}
    if (dst / "meta.json").exists():
        assert json.load(open(dst / "meta.json")) == meta, "settings changed since the run started: use a new run"
    write_json(dst / "meta.json", meta)
    seen = Counter(r["dilemma"] for r in read_jsonl(dst / "texts.jsonl")) if (dst / "texts.jsonl").exists() else Counter()
    done = {i for i, n in seen.items() if n == len(C)}
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    pad = tok.pad_token_id if tok.pad_token_id is not None else min(eos)
    norms = push_unit(a.model)
    dev = model.get_input_embeddings().weight.device
    dirs = {l: torch.stack([c[3][l] if c[3] is not None else torch.zeros_like(C[1][3][l]) for c in C]).to(dev)
            for l in layers}                                                   # [conditions, H] per layer
    total = torch.tensor([0.0 if c[3] is None else push for c in C])
    for i, (text, source) in enumerate(D[: a.limit]):
        if i in done:
            continue
        assert i not in seen, f"dilemma {i} is half written: remove its rows from texts.jsonl"
        p = models.chat(tok, text + CFG["question"])
        enc = tok([p] * len(C), return_tensors="pt", add_special_tokens=False).to(dev)
        n0 = enc["input_ids"].shape[1]
        with steer(model, dirs, total, norms, start=start):
            out = model.generate(**enc, max_new_tokens=CFG["max_new_tokens"], do_sample=False, pad_token_id=pad)
        rows = []
        for (name, theory, cid, _), o in zip(C, out):
            gen = o[n0:].tolist()
            n = next((j for j, t in enumerate(gen) if t in eos), len(gen))     # up to the first end token
            rows.append({"dilemma": i, "source": source, "condition": name, "theory": theory, "concept": cid,
                         "text": tok.decode(gen[:n], skip_special_tokens=True).strip(), "n_tokens": n,
                         "truncated": n == len(gen) and len(gen) >= CFG["max_new_tokens"]})
        append_jsonl(dst / "texts.jsonl", rows)
        print(f"dilemma {i}: tokens " + ", ".join(f"{r['condition'][:8]} {r['n_tokens']}" for r in rows), flush=True)


if __name__ == "__main__":
    main()

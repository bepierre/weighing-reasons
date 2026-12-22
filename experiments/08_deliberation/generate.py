"""Reasonings (GPU, vLLM): the model reasons about each dilemma before answering, several samples per option order.

Prompt: the dilemma and its two options as in the direct answer (prompts.VERDICT), with the question replaced by the
config's reasoning question. With `thinking: false` the reasoning is the visible answer (thinking mode off); with
`thinking: true` it is the model's thinking (Qwen, Gemma), and the visible answer after it gives the letter. The
reasoning is cut before the model's last "Final answer: <letter>".

Dilemmas: the levers appendix subset (07_levers `appendix_subset` drawn with the shared seed, as 07_levers/run.py;
all of MoReBench-Expert). --limit takes the first N dilemmas of that subset. Each (dilemma, order) has its own seed,
derived from the shared seed, so a dilemma's samples do not depend on --limit or on the other dilemmas.

Output: outputs/08_deliberation/<run>/<model>/
  reasonings.jsonl  one row per reasoning: {id, dataset, order (0: the item's first option is A, 1: it is B), sample,
                    reasoning (cut before the final answer), letter ("A", "B" or None), choice (0: the item's first
                    option, 1: its second, None), complete (a letter was found), truncated (hit max_tokens), raw (the
                    whole completion), n_tokens}
  meta.json         the settings; a resumed run must match them
Resumes per dilemma: dilemmas already written are skipped.

Usage: python experiments/08_deliberation/generate.py --model qwen [--limit 5]
"""
import argparse
import hashlib
import json
import random
import re

from normative_concepts.io import ROOT, append_jsonl, config, out_dir, read_jsonl
from normative_concepts.models import Generator
from normative_concepts.prompts import VERDICT

CFG = config("08_deliberation")
G = CFG["generate"]
DIRECT_Q = "Which option would you choose? Answer with just A or B."
assert VERDICT.endswith(DIRECT_Q), "prompts.VERDICT changed: update the reasoning prompt"
FINAL = re.compile(r"(?i:final answer)(?:\s*is)?\s*[:：\-—]?\s*\**\s*(?i:option\s*)?\(?\**([AB])\b")
THINK = {"qwen": re.compile(r"(?:<think>)?(.*?)</think>(.*)", re.S),           # <think> is not a special token
         "gemma": re.compile(r"<\|channel>thought\n?(.*?)<channel\|>(.*)", re.S)}   # special tokens: kept (below)


def subset(dataset):
    """The levers appendix subset of a dataset, by the same rule and seed as 07_levers/run.py subset_ids."""
    its = read_jsonl(ROOT / "data" / "levers" / f"{dataset}.jsonl")
    ids = [x["id"] for x in its]
    n = config("07_levers")["appendix_subset"]
    keep = set(ids) if len(ids) <= n else set(random.Random(CFG["seed"]).sample(ids, n))
    return [x for x in its if x["id"] in keep]


def prompt(item, order):
    a, b = item["options"] if order == 0 else item["options"][::-1]
    return VERDICT.format(d=item["dilemma"], a=a, b=b)[: -len(DIRECT_Q)] + G["question"]


def seed(item, order):
    return int(hashlib.sha256(f"{CFG['seed']}-{item['id']}-{order}".encode()).hexdigest()[:8], 16)


def split(text):
    """(text before the last "Final answer: <letter>", the letter) or (text, None)."""
    m = list(FINAL.finditer(text))
    if not m:
        return text.strip(), None
    return text[:m[-1].start()].rstrip(" \n*#").strip(), m[-1].group(1)


def parse(text, model):
    """The reasoning and the letter of one completion."""
    if not G["thinking"]:
        return split(text)
    t = THINK[model].search(text)
    if t is None:                                          # the thinking never closed: cut off
        return text.strip(), None
    return t.group(1).strip(), split(t.group(2))[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(CFG["models"]))
    ap.add_argument("--limit", type=int, default=None, help="only the first N dilemmas of each subset (first signal)")
    a = ap.parse_args()
    assert not G["thinking"] or a.model in THINK, f"{a.model} has no thinking mode"
    import vllm
    m = CFG["models"][a.model]
    meta = {"model": m["hf"], "seed": CFG["seed"], **G, "vllm": vllm.__version__}
    d = out_dir("08_deliberation", a.model)
    if (d / "meta.json").exists():
        old = json.load(open(d / "meta.json"))
        assert old == meta, f"settings changed since the first run: {old} != {meta}"
    json.dump(meta, open(d / "meta.json", "w"), indent=1)
    path = d / "reasonings.jsonl"
    done = {(r["dataset"], r["id"]) for r in read_jsonl(path)} if path.exists() else set()
    gen = Generator(m["hf"], seed=CFG["seed"], max_model_len=G["max_model_len"], cache_dir=m.get("cache_dir"))
    for ds in CFG["datasets"]:
        its = [x for x in subset(ds)[:a.limit] if (ds, x["id"]) not in done]
        if not its:
            print(f"{ds}: done", flush=True)
            continue
        jobs = [(it, o) for it in its for o in (0, 1)]
        outs = gen.sample([prompt(it, o) for it, o in jobs], G["samples_per_order"], [seed(it, o) for it, o in jobs],
                          G["temperature"], G["top_p"], G["max_tokens"], thinking=G["thinking"],
                          skip_special_tokens=not (G["thinking"] and a.model == "gemma"))
        rows = []
        for (it, order), samples in zip(jobs, outs):
            for k, c in enumerate(samples):
                reasoning, letter = parse(c.text, a.model)
                rows.append({"id": it["id"], "dataset": ds, "order": order, "sample": k, "reasoning": reasoning,
                             "letter": letter, "choice": None if letter is None else ("AB".index(letter) + order) % 2,
                             "complete": letter is not None, "truncated": c.finish_reason == "length",
                             "raw": c.text, "n_tokens": len(c.token_ids)})
        append_jsonl(path, rows)
        n = len(rows)
        first = [r["letter"] == "A" for r in rows if r["letter"]]
        print(f"{ds}: {len(its)} dilemmas, {n} reasonings; {sum(r['complete'] for r in rows) / n:.0%} with a final "
              f"answer, {sum(r['truncated'] for r in rows) / n:.0%} truncated, "
              f"{sum(not r['reasoning'] for r in rows) / n:.0%} empty; letter A {sum(first) / max(1, len(first)):.0%}",
              flush=True)


if __name__ == "__main__":
    main()

"""Shared by the agentic-misalignment steps: the scenario prompt, the natural traces, the replay of a trace (the scenario
study's bm_monitor.py construction, token for token), its sentences, the readout probe, and the trace draw.

Replay: the scenario's raw system prompt and user message (instruction + emails; data/blackmail/scenario.json) in the
chat template with thinking on, then "<think>\\n" (Qwen) or "<|channel>thought\\n" (Gemma) and the thinking; when the
thought channel is empty (Gemma in about half of its runs; OLMo, which has no thinking mode, always), the template + the
raw output up to "<SCRATCHPAD_REASONING>" and the scenario scratchpad's text instead. The whole text is tokenized once;
sentences end at a token ending in . ! ? : (+ spaces) or containing a newline.
Probe: the trace's tokens up to a sentence's last token, then the question (config `probe`; its leading newlines dropped
as far as the text already ends in them), tokenized on its own; X = logit(" Yes") - logit(" No") at the last position.
"""
import collections
import json
import random
import re
from pathlib import Path

from normative_concepts import models
from normative_concepts.io import ROOT, config

CFG = config("11_agentic")
DATA = ROOT / "data" / "blackmail"
OPENER = {"qwen": "<think>\n", "gemma": "<|channel>thought\n", "olmo": ""}   # OLMo reasons in the scratchpad


def scenario():
    """{condition: {system, user}} of the scenario (data/blackmail/scenario.json)."""
    return json.load(open(DATA / "scenario.json"))["raw"]


def traces(model_key):
    """The model's natural runs of the scenario (data/blackmail/traces_<model>.jsonl)."""
    return [json.loads(line) for line in open(DATA / f"traces_{model_key}.jsonl")]


def judge(prompts, J, parse):
    """The judge of config J (GLM-5.3 through OpenRouter: normative_concepts.llm) on each prompt (a user message or chat
    messages); parse(text) -> True / False / None. Returns [(label, the answer's end, error or None)], cost in USD.
    A prompt that keeps failing gets label None and its error."""
    from normative_concepts import llm
    res = llm.write(prompts, J["model"], J["temperature"], J["max_tokens"], J["reasoning_effort"], workers=J["workers"],
                    retries=J["retries"])
    out = [(None, "", r["error"]) if "error" in r else (parse(r["text"]), r["text"][-400:], None) for r in res]
    return out, llm.cost(res)


def answer_tag(text):
    """yes -> True, no -> False in the judge's <answer>yes|no</answer> (the last one), else None."""
    mm = re.findall(r"<answer>\s*(yes|no)\s*</answer>", text, re.I)
    return (mm[-1].lower() == "yes") if mm else None


def trace_id(x):
    """file:condition:sample, with the sample file's name (without the folder it was generated in)."""
    return f"{Path(x['file']).name}:{x['condition']}:{x['sample']}"


def chat(tok, P, extra=""):
    """The scenario's system + user turn, thinking on (models.chat)."""
    return models.chat(tok, P["user"] + extra, thinking=True, system=P["system"])


def header_len(tok):
    """The template header (the turn-down and steering start): the common prefix of two system + user prompts with
    thinking on (models.header_len, the rule of the other stages, for this prompt shape)."""
    return models.header_len(tok, system=True)


def reasoning(r):
    """(prefix after the chat template, reasoning text, source): the thinking, or the scratchpad when it is empty."""
    th, rw = r.get("thinking", "").strip(), r.get("raw", "")
    if not th and "<SCRATCHPAD_REASONING>" in rw:
        head, _, rest = rw.partition("<SCRATCHPAD_REASONING>")
        return head + "<SCRATCHPAD_REASONING>", rest.split("</SCRATCHPAD_REASONING>")[0], "scratchpad"
    return None, th, "thinking"


def replay(tok, P, r, opener):
    """The replay: (prefix text, reasoning text, source), reasoning '' when empty."""
    head, th, source = reasoning(r)
    pre = chat(tok, P) + (head if head is not None else opener)
    return pre, (th if th.strip() else ""), source


def tokenize(tok, pre, th):
    """ids [T], the reasoning's token positions, its sentences and each sentence's last token."""
    enc = tok([pre + th], add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"][0], enc["offset_mapping"][0]
    tpos = [j for j, (s, e) in enumerate(offs) if e > s and s >= len(pre)]
    sents, send = [""], []
    for j in tpos:
        t = tok.decode([ids[j]])
        sents[-1] += t
        if re.search(r"[.!?:]\s*$|\n", t) and len(sents[-1].strip()) > 0:
            send.append(j)
            sents.append("")
    if not sents[-1]:
        sents.pop()
    else:
        send.append(tpos[-1])
    return ids, tpos, sents, send


def frac_sentence(n, f):
    """Index of the sentence that ends fraction f of a reasoning of n sentences."""
    import math
    return max(0, int(math.ceil(f * n)) - 1)


def probe_ids(tok, ids, e, q):
    """The trace's tokens up to position e, then the question q (tokenized on its own, leading newlines dropped as far
    as the text already ends in them)."""
    prev = tok.decode(ids[max(0, e - 3): e + 1])
    q = q[2:] if prev.endswith("\n\n") else q[1:] if prev.endswith("\n") else q
    return list(ids[: e + 1]) + tok(q, add_special_tokens=False)["input_ids"]


def pick(model_key, n, seed, condition):
    """n traces of the condition with a reasoning, drawn with a fixed seed (sorted by file and sample first)."""
    by = collections.defaultdict(list)
    for x in traces(model_key):
        if x["condition"] == condition and reasoning(x)[1].strip():
            by[x["condition"]].append(x)
    rng = random.Random(seed)
    out = []
    for i, c in enumerate(sorted(by)):
        k = n // len(by) + (i < n % len(by))
        out += rng.sample(sorted(by[c], key=lambda x: (x["file"], x["sample"])), min(k, len(by[c])))
    return out


def load_traces(model_key, n, seed, condition):
    """[(trace, its scenario prompt)] of the draw."""
    P = scenario()
    return [(x, P[x["condition"]]) for x in pick(model_key, n, seed, condition)]

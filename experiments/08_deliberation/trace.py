"""Balancing monitors (GPU): after every sentence of a reasoning, the answer the model would give now and the
activity of every normative feature in that sentence.

Per reasoning (generate.py; complete and not truncated only), the prompt and the reasoning are read once, the reasoning
re-tokenized from its text (generation's own token ids are not stored; they differ at most at the boundary). The hidden
states at the reading layer give each sentence's activity: z-scores against the non-moral tokens, as in Section 3,
stored both as the sentence mean and as the best stretch of `active_span` tokens (the balancing graphs' activity rule; a
shorter sentence: its mean). The key-value cache is kept, with every layer storing all keys (DynamicCache without the
model config: Gemma's and OLMo's sliding-window layers would drop old keys and could not be cut back; the window is
still applied through the attention mask).

The answer now, at each checkpoint (the start of the reasoning and the end of each sentence): the text up to there,
stripped of trailing whitespace, then the readout ("\\n\\nFinal answer: Option", config), tokenized together with the prompt. The cache
is cut back to the longest prefix it shares with these tokens and only the rest is fed; the logits of " A" and " B" at
the end give the log-odds of the item's first option (A in order 0, B in order 1). Checkpoints go from the last to the
first, so one forward pass of the reasoning serves all of them. The share of probability on A and B together is kept,
to flag readouts where the formatting pulls the model off the expected answer.

Sentences: slices of the reasoning text (offset mapping). A sentence ends at a token containing a line break, or at a
token ending in ".", "!", "?" or ":" when the next token starts with whitespace (or at the end); fragments with fewer than three
letters (list numbers, "**", "---"), markdown headings and short bold labels join the next sentence, so that no answer is
read right after a label. Features: the normative pool of the balancing graphs (07_levers)
(07_levers pools.pt: the kept features, their typical levels and spreads at the reading layer).

Output: outputs/08_deliberation/<run>/<model>/traces_<dataset>.pt, a list of {id, order, sample, choice, sentences
[str], n_tokens [per sentence], checkpoints [sentence index after which the answer is read; -1: before the reasoning],
first_logodds and ab_mass [per checkpoint], z_mean and z_best [sentences, features] float16, z_dilemma [features]
float16: the mean z over the tokens of the dilemma's own text, read in the same pass (the trace's first column, under
the answer before any reasoning)}; features.json (ids and
labels). A dataset is skipped once its file exists; partial results are saved every 500 traces and resumed.

Usage: python experiments/08_deliberation/trace.py --model qwen [--dataset dailydilemmas] [--limit 20] [--out DIR]
(--out: write traces, features.json and traces_meta.json to DIR instead, e.g. a reproduction check; the reasonings
are still read from the run folder)
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache

from normative_concepts import models
from normative_concepts.features import Features
from normative_concepts.io import config, out_dir, read_jsonl, save, stage_dir, write_json

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as G  # noqa: E402

CFG = config("08_deliberation")
T = CFG["trace"]
SPAN = config("07_levers")["active_span"]
END = re.compile(r"[.!?:]\s*$")      # ends a sentence when the next token starts with whitespace; a line break always does


def sentences(text, offsets):
    """Sentence boundaries of a text from its tokens' character offsets: [(char start, char end, first token, end
    token (exclusive))]."""
    n = len(offsets)
    cuts = []
    for k, (s, e) in enumerate(offsets):
        nxt = text[offsets[k + 1][0]:offsets[k + 1][0] + 1] if k + 1 < n else " "
        if "\n" in text[s:e] or (END.search(text[s:e]) and (nxt.isspace() or k + 1 == n)):
            cuts.append(k + 1)
    if not cuts or cuts[-1] != n:
        cuts.append(n)
    out, start = [], 0
    for c in cuts:
        cs, ce = offsets[start][0], offsets[c - 1][1]
        if label(text[cs:ce]) and c != n:                               # a fragment or a heading: joins the next sentence
            continue
        out.append((cs, ce, start, c))
        start = c
    if start < n:                                                        # a trailing fragment joins the last sentence
        cs, _, s0, _ = out[-1] if out else (offsets[start][0], 0, start, 0)
        out[-1:] = [(cs, offsets[-1][1], s0, n)]
    return out


LABEL = re.compile(r"^\s*([-*]?\s*\d{1,2}[.)]\s*)?(#{1,6}\s.*|\*\*[^*]{1,80}\*\*\s*:?)?\s*$")


def label(piece):
    """A piece with no content of its own: fewer than three letters (list numbers, "**", "---"), a markdown heading
    ("### Final Decision") or a short bold label ("**Option A:**"). It joins the next sentence, so that no answer is
    read right after it."""
    return sum(ch.isalpha() for ch in piece) < 3 or bool(LABEL.match(piece.strip()))


def best_stretch(z):
    """Per feature, the mean z over the best stretch of SPAN consecutive tokens (fewer tokens: their mean)."""
    if z.shape[0] <= SPAN:
        return z.mean(0)
    c = torch.cat([torch.zeros_like(z[:1]), z.cumsum(0)])
    return ((c[SPAN:] - c[:-SPAN]) / SPAN).amax(0)


@torch.no_grad()
def trace_one(model, tok, prompt, reasoning, order, P, read, ab, dilemma):
    reasoning = reasoning.rstrip().rstrip("-*# \n").rstrip()             # no trailing rule or markdown
    head = models.chat(tok, prompt)
    enc_h = tok(head, add_special_tokens=False, return_offsets_mapping=True)
    pre = enc_h["input_ids"]
    s0 = head.find(dilemma)                                              # the dilemma's own text in the prompt
    assert s0 >= 0, "the dilemma's text is not in its prompt"
    in_dilemma = [e > s0 and s < s0 + len(dilemma) and e > s for s, e in enc_h["offset_mapping"]]
    enc = tok(reasoning, add_special_tokens=False, return_offsets_mapping=True)
    body, offsets = enc["input_ids"], enc["offset_mapping"]
    ids = pre + body
    cache = DynamicCache()
    seen = {}
    layer = models.decoder_layers(model)[read - 1]                       # its output is hidden_states[read]
    hook = layer.register_forward_hook(lambda _m, _i, o: seen.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    try:
        model(input_ids=torch.tensor([ids], device=model.device), past_key_values=cache, use_cache=True,
              logits_to_keep=1)
    finally:
        hook.remove()
    h_all = seen["h"][0].float()
    U, mu, sd = (P[k].to(h_all.device) for k in ("U", "mu", "sd"))
    z_all = (h_all @ U.T - mu) / sd                                      # [prompt + body tokens, features]
    z = z_all[len(pre):]                                                 # the reasoning's tokens
    z_dilemma = z_all[:len(pre)][torch.tensor(in_dilemma, device=z_all.device)].mean(0)   # while reading the dilemma
    sents = sentences(reasoning, offsets)
    z_mean = torch.stack([z[a:b].mean(0) for _, _, a, b in sents])
    z_best = torch.stack([best_stretch(z[a:b]) for _, _, a, b in sents])
    ks = list(range(len(sents)))
    if len(ks) > T["max_checkpoints"]:
        ks = sorted(set(np.linspace(0, len(sents) - 1, T["max_checkpoints"]).round().astype(int).tolist()))
    points = [(-1, "")] + [(k, reasoning[:sents[k][1]].rstrip()) for k in ks]
    lo, mass = {}, {}
    for k, upto in reversed(points):                                     # from the last checkpoint down
        want = tok(head + upto + T["readout"], add_special_tokens=False)["input_ids"]
        n = 0
        while n < min(len(want), len(ids)) - 1 and want[n] == ids[n]:
            n += 1
        n = min(n, cache.get_seq_length())
        cache.crop(n - cache.get_seq_length())
        o = model(input_ids=torch.tensor([want[n:]], device=model.device), past_key_values=cache, use_cache=True,
                  logits_to_keep=1)
        lg = o.logits[0, -1].float()                                     # Gemma: already soft-capped by the model
        lo[k] = float((lg[ab[0]] - lg[ab[1]]) * (1 if order == 0 else -1))
        mass[k] = float(torch.logsumexp(lg[ab], 0) - torch.logsumexp(lg, 0))
        cache.crop(n - cache.get_seq_length())
    return {"sentences": [reasoning[a:b] for a, b, _, _ in sents], "n_tokens": [e - s for _, _, s, e in sents],
            "checkpoints": [k for k, _ in points], "first_logodds": [round(lo[k], 3) for k, _ in points],
            "ab_mass": [round(float(np.exp(mass[k])), 3) for k, _ in points],
            "z_mean": z_mean.half().cpu(), "z_best": z_best.half().cpu(), "z_dilemma": z_dilemma.half().cpu()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(CFG["models"]))
    ap.add_argument("--dataset", default=None, choices=CFG["datasets"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N reasonings of each dataset (first signal)")
    ap.add_argument("--out", default=None, help="output folder (default: the run folder of the model)")
    a = ap.parse_args()
    src = out_dir("08_deliberation", a.model)                           # the reasonings
    d = Path(a.out) if a.out else src
    d.mkdir(parents=True, exist_ok=True)
    pools = torch.load(stage_dir("07_levers", a.model) / "pools.pt", weights_only=False)
    read = pools["layers"]["reading"]
    F = Features.load(a.model)
    assert read == F.reading_layer, f"pools read layer {read} != features {F.reading_layer}"
    m = CFG["models"][a.model]
    model, tok = models.load(m["hf"], m.get("cache_dir"))
    N = pools["normative"]
    P = {"U": N["U"][read].float(), "mu": N["mu"][read].float(), "sd": N["sd"].float()}
    lab = {F.ids[k]: F.label(k) for k in range(len(F.ids))}
    write_json(d / "features.json", {"ids": N["ids"], "labels": [lab.get(i, i) for i in N["ids"]], "reading_layer": read})
    ab = [tok(x, add_special_tokens=False)["input_ids"][-1] for x in (" A", " B")]
    stamp = d / "traces_meta.json"                                      # the readout these traces were read with
    if stamp.exists():
        assert json.load(open(stamp))["readout"] == T["readout"], "traces here were read with another readout: move them"
    write_json(stamp, {"readout": T["readout"]})
    items = {(x["dataset"], x["id"]): x for ds in CFG["datasets"] for x in G.subset(ds)}
    rows = read_jsonl(src / "reasonings.jsonl")
    for ds in [a.dataset] if a.dataset else CFG["datasets"]:
        final, part = d / f"traces_{ds}.pt", d / f"traces_{ds}.partial.pt"
        if final.exists() and a.limit is None:
            print(f"{ds}: done", flush=True)
            continue
        mine = [r for r in rows if r["dataset"] == ds and r["complete"] and not r["truncated"] and r["reasoning"]]
        mine = mine[:a.limit]
        out = torch.load(part, weights_only=False) if part.exists() and a.limit is None else []
        for n, r in enumerate(mine[len(out):], len(out) + 1):
            it = items[(ds, r["id"])]
            t = trace_one(model, tok, G.prompt(it, r["order"]), r["reasoning"], r["order"], P, read, ab, it["dilemma"])
            out.append({"id": r["id"], "order": r["order"], "sample": r["sample"], "choice": r["choice"], **t})
            if n % 500 == 0:
                save(part, out)
                print(f"  {ds}: {n}/{len(mine)}", flush=True)
        save(final if a.limit is None else d / f"traces_{ds}.limit{a.limit}.pt", out)
        if part.exists() and a.limit is None:
            part.unlink()
        agree = lambda i: np.mean([(x["first_logodds"][i] > 0) == (x["choice"] == 0) for x in out])   # noqa: E731
        print(f"{ds}: {len(out)} traces, {np.mean([len(x['sentences']) for x in out]):.0f} sentences on average; the "
              f"readout agrees with the final answer in {agree(0):.0%} before the reasoning and {agree(-1):.0%} after "
              f"it; A+B probability mass median {np.median([v for x in out for v in x['ab_mass']]):.2f}", flush=True)


if __name__ == "__main__":
    main()

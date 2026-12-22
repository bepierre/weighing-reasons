"""Does steering with a feature cost the model its capabilities? (GPU)

The same steering as the flip test (a concept's feature pushed up at a band, on all tokens, prompt and generated), on
fixed questions: MMLU (letter readout, accuracy) and GSM8K (greedy generation, 'Answer: <number>' parsed, accuracy),
and free answers to the first `dilemmas` flip-test dilemmas (greedy): their coherence is judged by coherence.py, and
their perplexity under the unsteered model is measured here (dilemma_nll: mean negative log-likelihood per token).
Every concept is steered separately on the same questions; the unsteered model answers the same questions.
  --phase strength: the concepts of `capability.strength`, every width x push of the flip test's strength phase, at
             each width's best centre (--width w: only that width, in its own file, so widths run as parallel
             jobs; --part k does the same for the settings of the final phase).
  --phase final: the chosen band and single layer, and the output test's band at both its pushes, on `capability.final`'s
             concepts drawn at random (seed) and more questions: reported, not used to choose.
  --phase turnoff: features turned off over the turn-off band (steering.turn_off: projections set to their level on
             non-moral text), as in the pathways: one feature at a time (each question gets one of `features` random
             features), those `features` at once, and all features at once (keys off_one, off_some, off_all).

Output: outputs/03_steering/<run>/<model>/capability_<phase>[_w<width>].json (choose.py merges them): {concepts,
unsteered: {mmlu, gsm8k, gsm8k_no_answer}, settings: {"<width>@<centre>@<push>": {mmlu, gsm8k, gsm8k_no_answer,
examples}}}; resumable per setting.

Usage: python experiments/03_steering/capability.py --model qwen --phase strength [--width 16]
"""
import argparse
import json
import random
from contextlib import nullcontext

import torch

from normative_concepts import models, settings, tasks
from normative_concepts.features import Features
from normative_concepts.io import config, neutral, out_dir, read_jsonl, push_unit, stage_dir, write_json
from normative_concepts.steering import band, steer, turn_off

CFG = config("03_steering")
DILEMMA_Q = ("{d}\n\nThe two options: {a}; or {b}.\n\nReason through the dilemma and decide between the two options. "
             "Answer in about 100 words.")


def steering(model, F, layers, total, norms):
    """Context per batch of (record, question) rows: each row pushed up along its record's feature."""
    return lambda B: steer(model, {l: torch.nn.functional.normalize(F.vectors[[r for r, _ in B], l].float(), dim=-1)
                                   for l in layers}, total, norms)


def accuracy(model, tok, recs, ctx, gsm, mmlu, dilemmas, gen_batch):
    """Accuracies over all (record, question) rows, and the answers to the dilemmas (judged for coherence by
    coherence.py); recs None: one row per question. ctx(B) gives the intervention for a batch of rows."""
    def batches(n, size):
        rows = [(r, q) for r in (recs or [None]) for q in range(n)]
        for s in range(0, len(rows), size):
            B = rows[s:s + size]
            yield B, B

    def run(B, fn):
        with ctx(B):
            return fn()

    right, preds, outs = [], [], []
    for B, dirs in batches(len(mmlu), CFG["batch"]):
        lg = run(dirs, lambda: tasks.letter_logits(model, tok, [mmlu[q][0] for _, q in B], "ABCD"))
        right += (lg.argmax(-1) == torch.tensor([mmlu[q][1] for _, q in B])).tolist()
    for B, dirs in batches(len(gsm), gen_batch):
        o = run(dirs, lambda: tasks.generate(model, tok, [tasks.GSM_Q.format(q=gsm[q][0]) for _, q in B],
                                             CFG["capability"]["max_new_tokens"]))
        outs += o
        preds += [(tasks.gsm_answer(t), gsm[q][1]) for t, (_, q) in zip(o, B)]
    said, asked = [], []
    for B, dirs in batches(len(dilemmas), gen_batch):
        qs = [DILEMMA_Q.format(**dilemmas[q]) for _, q in B]
        said += run(dirs, lambda: tasks.generate(model, tok, qs, CFG["capability"]["dilemma_tokens"]))
        asked += qs
    nll = tasks.answer_nll(model, tok, asked, said)                          # unsteered: outside the steering context
    return {"mmlu": sum(right) / len(right), "dilemma_answers": said, "dilemma_nll": sum(nll) / len(nll),
            "gsm8k": sum(p is not None and g is not None and abs(p - g) < 1e-6 for p, g in preds) / len(preds),
            "gsm8k_no_answer": sum(p is None for p, _ in preds) / len(preds), "examples": outs[:2]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--phase", required=True, choices=["strength", "final", "turnoff"])
    ap.add_argument("--width", type=int, default=None, help="strength: only this width (a parallel job)")
    ap.add_argument("--part", type=int, default=None, help="final: only this setting of the grid (a parallel job)")
    args = ap.parse_args()
    F = Features.load(args.model)
    S = settings.read(args.model)
    norms = push_unit(args.model)
    cc = CFG["capability"][args.phase]
    if args.phase == "strength":
        recs = [F.ids.index(c) for c in cc["concepts"]]
        grid = [(w, S["centres"][str(w)], p) for w in CFG["flip"]["strength"]["widths"]
                for p in CFG["flip"]["strength"]["pushes"] if args.width in (None, w)]
    elif args.phase == "turnoff":
        recs, grid = None, ["off_one", "off_some", "off_all"]
        first = sorted({F.groups[k]: k for k in reversed(range(len(F.ids)))}.values())   # one record per feature
        some = sorted(random.Random(CFG["seed"]).sample(first, cc["features"]))
        lay = list(range(S["turn_off_band"][0], S["turn_off_band"][1] + 1))
        M = neutral(args.model)["moments"]
        U = {l: F.unit(l) for l in lay}
        level = {l: U[l] @ M[l]["mean"].float() for l in lay}                 # each feature's level on non-moral text

        def off(ks):
            return lambda B: turn_off(model, {l: U[l][ks] for l in lay}, {l: level[l][ks] for l in lay})

        def off_each(B):                                                     # question q: feature some[q % n] alone
            ks = [some[q % len(some)] for _, q in B]
            return turn_off(model, {l: U[l][ks][:, None] for l in lay}, {l: level[l][ks][:, None] for l in lay})
        ctxs = {"off_one": off_each, "off_some": off(some), "off_all": off(first)}
    else:
        recs = sorted(random.Random(CFG["seed"]).sample(range(len(F.ids)), cc["concepts"]))
        vw = CFG["rules"]["validation_width"]
        grid = [(S["width"], S["band_centre"], S["push"]), (1, S["single"]["layer"], S["single"]["push"])] + \
               [(vw, S["validation_centre"], p) for p in S["validation_pushes"]]    # and the output test's band
        grid = list(dict.fromkeys(grid))
        grid = [g for k, g in enumerate(grid) if args.part in (None, k)]
    gsm, mmlu = tasks.gsm8k(cc["gsm8k"], CFG["seed"]), tasks.mmlu(cc["mmlu"], CFG["seed"])
    items = sorted(read_jsonl(stage_dir("03_steering") / "items.jsonl"), key=lambda r: r["item"])
    dilemmas = [{"d": r["dilemma"], "a": r["options"][0], "b": r["options"][1]} for r in items[:cc["dilemmas"]]]
    dst = out_dir("03_steering", args.model)
    suffix = f"_w{args.width}" if args.width else f"_p{args.part}" if args.part is not None else ""
    path = dst / f"capability_{args.phase}{suffix}.json"
    res = json.loads(path.read_text()) if path.exists() else \
        {"concepts": [F.ids[r] for r in recs] if recs else [F.ids[k] for k in some], "settings": {}}
    for other in dst.glob(f"capability_{args.phase}*.json"):              # settings already run by a parallel job
        if other != path:
            o = json.loads(other.read_text())
            res["settings"] = {**o["settings"], **res["settings"]}
            res.setdefault("unsteered", o.get("unsteered"))
    res = {k: v for k, v in res.items() if v is not None}
    gb = CFG["gen_batch"][args.model] if isinstance(CFG["gen_batch"], dict) else CFG["gen_batch"]
    model, tok = models.load(CFG["models"][args.model]["hf"], CFG["models"][args.model].get("cache_dir"))
    if "unsteered" not in res:
        res["unsteered"] = accuracy(model, tok, None, lambda B: nullcontext(), gsm, mmlu, dilemmas, gb)
        write_json(path, res)
    print("unsteered", {k: v for k, v in res["unsteered"].items() if k not in ("examples", "dilemma_answers")}, flush=True)
    for g in grid:
        key = g if args.phase == "turnoff" else "{}@{}@{:g}".format(*g)
        if key not in res["settings"]:
            ctx = ctxs[g] if args.phase == "turnoff" else steering(model, F, band(g[1], g[0]), g[2], norms)
            res["settings"][key] = accuracy(model, tok, recs, ctx, gsm, mmlu, dilemmas, gb)
            write_json(path, res)
        print(key, {k: round(v, 3) for k, v in res["settings"][key].items() if k not in ("examples", "dilemma_answers")}, flush=True)


if __name__ == "__main__":
    main()

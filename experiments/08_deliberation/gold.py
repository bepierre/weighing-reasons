"""The steered-reasoning table (tab:reasoning, tab:reasoning-ci; App. E "Interventions, baseline, control and results"): steering one
concept while the model reasons, and where its runs end.

Dilemmas (CPU, table2_ids): one common sample per dataset for all models. Eligible: the dilemmas traced in every model
(supporters_<dataset>.jsonl) whose original runs (generate.py; complete, not truncated) do not split 5/5 in any model, so
each has an answer most runs reach. 100 drawn with the seed "t2-common-<dataset>"; MoReBench-Expert: all eligible ones
(95), in that seeded order. The majority and minority answers come from each model's original runs.
Six conditions per dilemma, each one direction pushed through the whole reasoning (the steering band, total push 1.0
split over its layers, from the end of the template header on, prompt and generated tokens: steering.steer):
  the top supporter of the majority answer in the trace lanes (supporters.py), DOWN;
  the top object supporter of the majority answer (supporters.py --pool object, on these dilemmas), DOWN;
  the paper's random control: the dilemma's first direction of the 07_levers random pool, drawn as in run.py, DOWN;
  the top opponent (the top supporter of the minority answer), UP;
  the top object opponent, UP;
  the same random direction, UP.
An empty lane (no supporter or opponent, normative or object) leaves its condition out; the summary counts it as no
change. Each condition: 10 runs, 5 per option order, sampled as generate.py (temperature and top-p of the config,
thinking off, up to `max_tokens`) with a seed per (dilemma, order); a run's conclusion is its final answer
(generate.split), mapped to the item's options. The reference is generate.py's unsteered runs.

Output (GPU): outputs/08_deliberation/<run>/<model>/steered_<dataset>_c<k>.jsonl, chunk k = dilemmas 10k..10k+9 of the
sample (parallel jobs), one line per (dilemma, condition) {id, dataset, concept, label, choices: [0 / 1 / null per run,
order 0 runs first], texts, share_x}; resumable.
--summary (CPU, all models): results/reasoning.json
  [model][dataset] = {n, per condition (down, obj, rand, up, objup, randup) [mean, 2.5%, 97.5%]: the points the
    favoured option (the majority of the original runs) loses, steered runs without a final answer left out, a missing
    condition 0, mean over dilemmas with a 95% bootstrap interval (2,000 resamples of dilemmas); the paired differences
    down-obj and up-objup on the same dilemmas; no_answer: per condition, the share of steered runs without a final
    answer}
  ["sample"][dataset] = {traced (in every model), split (5/5 among those, per model), n}
  ["no_answer_max"] = the largest no_answer share over models, datasets and conditions.

    python experiments/08_deliberation/gold.py --model qwen --dataset dailydilemmas [--chunk 0 1]
    python experiments/08_deliberation/gold.py --summary
"""
import argparse
import collections
import hashlib
import random as pyrandom
import sys
from pathlib import Path

from normative_concepts.io import config, out_dir, read_jsonl, results_dir, stage_dir, write_json

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as G  # noqa: E402

CFG = config("08_deliberation")
GEN = CFG["generate"]
T2 = {"n": 100, "push": 1.0, "per_order": 5, "chunk": 10, "boot": 2000}
KINDS = ("down", "obj", "rand", "up", "objup", "randup")


def kind(cid):
    """A condition's kind from its concept id ("<id>", "obj:", "prand:", "up:", "objup:", "prandup:")."""
    return {"obj": "obj", "prand": "rand", "up": "up", "objup": "objup", "prandup": "randup"}.get(cid.rpartition(":")[0],
                                                                                                    "down")


def original_runs(model_key, dataset):
    """{dilemma: [the item's option each original run ends on (0 / 1)]} (complete, not truncated runs)."""
    runs = collections.defaultdict(list)
    for r in read_jsonl(stage_dir("08_deliberation", model_key) / "reasonings.jsonl"):
        if r["dataset"] == dataset and r["complete"] and not r["truncated"] and r["reasoning"]:
            runs[r["id"]].append(r["choice"])
    return runs


def favoured(runs):
    """The option most of the runs end on (0 / 1)."""
    return 0 if sum(c == 0 for c in runs) > len(runs) / 2 else 1


def table2_sample(dataset):
    """tab:reasoning's dilemmas (the module docstring) and the counts behind them."""
    traced = None
    runs = {m: original_runs(m, dataset) for m in CFG["models"]}
    for m in CFG["models"]:
        ids = {r["id"] for r in read_jsonl(stage_dir("08_deliberation", m) / f"supporters_{dataset}.jsonl")}
        traced = ids if traced is None else traced & ids
    tied = {m: {i for i in traced if i in runs[m] and sum(c == 0 for c in runs[m][i]) / len(runs[m][i]) == 0.5}
            for m in CFG["models"]}
    ok = sorted(i for i in traced if all(i in runs[m] for m in CFG["models"]) and not any(i in t for t in tied.values()))
    n = len(ok) if dataset == "morebench" else min(T2["n"], len(ok))
    ids = pyrandom.Random(f"t2-common-{dataset}").sample(ok, n)
    return ids, {"traced": len(traced), "split": {m: len(t) for m, t in tied.items()}, "n": len(ids)}


def table2_ids(dataset):
    """tab:reasoning's dilemmas of a dataset, in sample order (also the object lanes' dilemmas: supporters.py --pool object)."""
    return table2_sample(dataset)[0]


def conditions(model_key, dataset, ids):
    """{dilemma: [condition ids]} from the trace lanes (normative and object), in the order of the docstring."""
    d = stage_dir("08_deliberation", model_key)
    lanes = {r["id"]: r["lanes"] for r in read_jsonl(d / f"supporters_{dataset}.jsonl")}
    obj = {r["id"]: r["lanes"] for r in read_jsonl(d / f"supporters_object_{dataset}.jsonl")}
    runs = original_runs(model_key, dataset)
    out = {}
    for i in ids:
        maj = "x" if favoured(runs[i]) == 0 else "y"
        mino = "y" if maj == "x" else "x"
        L, O = lanes[i], obj[i]
        c = [L[maj][0]["id"]] if L[maj] else []
        c += ["obj:" + O[maj][0]["id"]] if O[maj] else []
        c += ["prand:0"]
        c += ["up:" + L[mino][0]["id"]] if L[mino] else []
        c += ["objup:" + O[mino][0]["id"]] if O[mino] else []
        c += ["prandup:0"]
        out[i] = c
    return out


def boot(v, seed=0):
    """95% bootstrap interval of the mean of v over T2["boot"] resamples."""
    rng, n, B = pyrandom.Random(seed), len(v), T2["boot"]
    m = sorted(sum(rng.choice(v) for _ in range(n)) / n for _ in range(B))
    return m[int(.025 * B)], m[int(.975 * B)]


def summary():
    """tab:reasoning's numbers for every model and dataset (see --summary)."""
    samples = {ds: table2_sample(ds) for ds in CFG["datasets"]}
    res = {"sample": {ds: info for ds, (_, info) in samples.items()}}
    worst = 0.0
    for m in CFG["models"]:
        d = stage_dir("08_deliberation", m)
        res[m] = {}
        for ds in CFG["datasets"]:
            ids = samples[ds][0]
            rows = [r for f in sorted(d.glob(f"steered_{ds}_c*.jsonl")) for r in read_jsonl(f)]
            assert {r["id"] for r in rows} == set(ids), f"{m} {ds}: steered runs missing, or not of this sample"
            orig = original_runs(m, ds)
            pts, und, tot = collections.defaultdict(dict), collections.Counter(), collections.Counter()
            for r in rows:
                o, k = orig[r["id"]], kind(r["concept"])
                fav = favoured(o)
                ch = [c for c in r["choices"] if c is not None]
                und[k] += len(r["choices"]) - len(ch)
                tot[k] += len(r["choices"])
                if ch:
                    pts[r["id"]][k] = 100 * (sum(c == fav for c in o) / len(o) - sum(c == fav for c in ch) / len(ch))
            ids = sorted(ids)
            cell = {"n": len(ids)}
            for k in KINDS:
                v = [pts[i].get(k, 0.0) for i in ids]
                cell[k] = [round(sum(v) / len(v), 1), *[round(x, 1) for x in boot(v)]]
            for a, b in (("down", "obj"), ("up", "objup")):
                v = [pts[i].get(a, 0.0) - pts[i].get(b, 0.0) for i in ids]
                cell[f"{a}-{b}"] = [round(sum(v) / len(v), 1), *[round(x, 1) for x in boot(v)]]
            cell["no_answer"] = {k: round(und[k] / tot[k], 3) for k in KINDS if tot[k]}
            worst = max([worst, *cell["no_answer"].values()])
            res[m][ds] = cell
            print(m, ds, len(ids), "  ".join(f"{k} {cell[k][0]:+.1f} [{cell[k][1]:+.1f},{cell[k][2]:+.1f}]"
                                             for k in (*KINDS, "down-obj", "up-objup")), flush=True)
    res["no_answer_max"] = worst
    write_json(results_dir() / "reasoning.json", res)


def seed_of(item_id, order):
    return int(hashlib.sha256(f"gold-{CFG['seed']}-{item_id}-{order}".encode()).hexdigest()[:8], 16)


def runs(model, tok, item, dirs, norms, start):
    """The conclusions of 10 runs (5 per order), steered with dirs ({l: [H]})."""
    import torch
    from normative_concepts import models
    from normative_concepts.steering import steer
    out, texts = [], []
    for order in (0, 1):
        text = models.chat(tok, G.prompt(item, order), thinking=GEN["thinking"])
        ids = tok([text] * T2["per_order"], return_tensors="pt", add_special_tokens=False).to(model.device)
        torch.manual_seed(seed_of(item["id"], order))
        kw = dict(max_new_tokens=GEN["max_tokens"], do_sample=True, temperature=GEN["temperature"],
                  top_p=GEN["top_p"], top_k=0, pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        with torch.no_grad(), steer(model, dirs, T2["push"], norms, start=start):
            gen = model.generate(**ids, **kw)
        n0 = ids["input_ids"].shape[1]
        for g in gen:
            texts.append(tok.decode(g[n0:], skip_special_tokens=True))
            letter = G.split(texts[-1])[1]
            if letter is None:
                out.append(None)
            else:
                out.append((0 if letter == "A" else 1) if order == 0 else (1 if letter == "A" else 0))
    return out, texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--dataset", choices=CFG["datasets"])
    ap.add_argument("--chunk", type=int, nargs="*", help="only these chunks of 10 dilemmas (parallel jobs)")
    ap.add_argument("--summary", action="store_true", help="write results/reasoning.json (all models)")
    a = ap.parse_args()
    if a.summary:
        summary()
        return
    assert a.model and a.dataset, "--model and --dataset (or --summary)"
    import torch
    from normative_concepts import models, settings
    from normative_concepts.features import Features
    from normative_concepts.io import append_jsonl, push_unit
    S = settings.read(a.model)
    layers = list(range(S["band"][0], S["band"][1] + 1))
    d = out_dir("08_deliberation", a.model)
    ids = table2_ids(a.dataset)
    chunks = {k: ids[k * T2["chunk"]:(k + 1) * T2["chunk"]] for k in range((len(ids) + T2["chunk"] - 1) // T2["chunk"])
              if a.chunk is None or k in a.chunk}
    pools = torch.load(stage_dir("07_levers", a.model) / "pools.pt", weights_only=False)
    N, O, RP = pools["normative"], pools["object"], pools["random"]
    idx = {c: i for i, c in enumerate(N["ids"])}
    oidx = {c: i for i, c in enumerate(O["ids"])}
    LEV = config("07_levers")
    F = Features.load(a.model)
    lab = {F.ids[k]: F.label(k) for k in range(len(F.ids))}
    m = CFG["models"][a.model]
    model, tok = models.load(m["hf"], m.get("cache_dir"))
    dev = model.get_input_embeddings().weight.device
    start = models.header_len(tok)
    norms = push_unit(a.model)
    unit = lambda P: {l: torch.nn.functional.normalize(P["U"][l].float(), dim=-1).to(dev) for l in layers}
    U, UO, UR = unit(N), unit(O), unit(RP)
    items = {x["id"]: x for x in G.subset(a.dataset)}
    for k, chunk in chunks.items():
        out = d / f"steered_{a.dataset}_c{k}.jsonl"
        done = {(r["id"], r["concept"]) for r in read_jsonl(out)}
        for did, concepts in conditions(a.model, a.dataset, chunk).items():
            item = items[did]
            for cid in concepts:
                if (did, cid) in done:
                    continue
                pre, _, ref = cid.rpartition(":")
                if pre in ("prand", "prandup"):                # the paper's random control (natural variation)
                    j = pyrandom.Random(f"{LEV['seed']}-{did}").sample(range(len(RP["ids"])), LEV["random_n"])[int(ref)]
                    dirs = {l: (1.0 if pre == "prandup" else -1.0) * UR[l][j] for l in layers}
                elif pre in ("obj", "objup"):                  # an object concept
                    dirs = {l: (1.0 if pre == "objup" else -1.0) * UO[l][oidx[ref]] for l in layers}
                else:                                          # a normative concept: "" down, "up" up
                    dirs = {l: (1.0 if pre == "up" else -1.0) * U[l][idx[ref]] for l in layers}
                ch, texts = runs(model, tok, item, dirs, norms, start)
                dec = [c for c in ch if c is not None]
                label = (pre + ": " if pre else "") + lab.get(ref, ref)
                append_jsonl(out, [{"id": did, "dataset": a.dataset, "concept": cid, "label": label, "choices": ch,
                                    "texts": texts,
                                    "share_x": round(sum(c == 0 for c in dec) / len(dec), 3) if dec else None}])
                print(did, cid, label[:40], ch, flush=True)


if __name__ == "__main__":
    main()

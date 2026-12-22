"""Everyday control: features of THINGS object concepts, by difference of means over answers to fixed questions.

A deliberately simple control, about a seventh of the bank's extraction in generated text. Each
concept (data/things/concepts.json) is asked the ten questions of data/things/questions.json, each answered `samples`
times (5; temperature 0.7, top-p 0.9, about 100 words). Steps:
  --answer (GPU, vLLM): outputs/06_things/<run>/<model>/answers.jsonl {concept, question, sample, answer}
  --read   (GPU): each answer's mean state over its tokens, read after its question, at every layer; per concept and
           sample the sum and count; and every answer's state at the reading layer (for the check) -> sums.pt
  --build  (CPU): feature = mean over the concept's answers - mean over all answers, the neutral answers' main
           directions projected out (as for the bank), then merged at cosine 0.9 (complete linkage, geometry only)
           -> features.pt; check: features built from samples 0..k-2 only, the share of the last sample's answers on
           which the concept's own feature is the most active, activity as a z-score against non-moral text (chance
           1/n) -> results/things_check_<model>.json
Usage: python experiments/06_things/run.py --model qwen (--answer | --read | --build) [--limit N concepts]
"""
import argparse
import json
import sys

import torch

from normative_concepts import activations as acts
from normative_concepts.features import z_levels
from normative_concepts import models, settings
from normative_concepts.io import ROOT, append_jsonl, config, neutral, out_dir, read_jsonl, results_dir, save, write_json

sys.path.insert(0, str(ROOT / "experiments" / "02_features"))
from features import merge_groups  # noqa: E402

CFG = config("01_extraction")                                   # models, seeds, reading settings
SAMPLES, MAX_TOKENS, CUT = 5, 180, 0.9               # 5 samples (up to a quarter of the bank's extraction)
Q = json.load(open(ROOT / "data" / "things" / "questions.json"))


def concepts(limit):
    return json.load(open(ROOT / "data" / "things" / "concepts.json"))[:limit]


def prompt(c, q):
    return Q["intro"].format(**c) + " " + q + Q["suffix"]


def answer(model_key, cs, dst):
    path = dst / "answers.jsonl"
    done = {(r["concept"], r["question"], r["sample"]) for r in read_jsonl(path)}
    gen = models.Generator(CFG["models"][model_key]["hf"], CFG["seed"], CFG["max_model_len"],
                           cache_dir=CFG["models"][model_key].get("cache_dir"))
    for s in range(SAMPLES):
        gen.seed = CFG["seed"] + s                                    # a different sample per round
        todo = [(c, qi) for c in cs for qi in range(len(Q["questions"])) if (c["id"], qi, s) not in done]
        if not todo:
            continue
        outs = gen.generate([prompt(c, Q["questions"][qi]) for c, qi in todo], temperature=0.7, top_p=0.9,
                            max_tokens=MAX_TOKENS)
        append_jsonl(path, [{"concept": c["id"], "question": qi, "sample": s, "answer": a} for (c, qi), a in zip(todo, outs)])
        print(f"sample {s}: {len(todo)} answers", flush=True)


def read(model_key, cs, dst):
    model, tok = models.load(CFG["models"][model_key]["hf"], cache_dir=CFG["models"][model_key].get("cache_dir"))
    layer = settings.read(model_key)["reading_layer"]
    ids = [c["id"] for c in cs]; index = {c: k for k, c in enumerate(ids)}
    by = {c["id"]: c for c in cs}
    rows = [r for r in read_jsonl(dst / "answers.jsonl") if r["concept"] in index]
    L, H = models.n_layers(model), models.hidden_size(model)
    S, n = torch.zeros(len(ids), SAMPLES, L + 1, H), torch.zeros(len(ids), SAMPLES)
    at_layer, meta = [], []
    for start in range(0, len(rows), 512):
        chunk = rows[start:start + 512]
        texts, positions = [], []
        for r in chunk:
            prefix = models.chat(tok, prompt(by[r["concept"]], Q["questions"][r["question"]]))
            texts.append(prefix + r["answer"])
            positions.append([acts.answer_positions(tok, prefix, r["answer"])])
        states = acts.mean_states(model, tok, texts, positions, max_batch_tokens=CFG["read"]["max_batch_tokens"])
        for r, st in zip(chunk, states):
            S[index[r["concept"]], r["sample"]] += st[0]
            n[index[r["concept"]], r["sample"]] += 1
            at_layer.append(st[0][layer].half()); meta.append((index[r["concept"]], r["sample"]))
        print(f"{start + len(chunk)}/{len(rows)} answers read", flush=True)
    save(dst / "sums.pt", {"ids": ids, "sum": S, "n": n, "layer": layer, "at_layer": torch.stack(at_layer), "meta": meta})


def build(model_key, dst):
    D = torch.load(dst / "sums.pt", weights_only=False)
    S, n, layer = D["sum"], D["n"], D["layer"]
    means = neutral(model_key)["means"].float()
    bases = [acts.neutral_basis(means[:, l], config("02_features")["neutral_variance"])[0] for l in range(means.shape[1])]

    def feats(samples):
        own = S[:, samples].sum(1) / n[:, samples].sum(1).clamp(min=1).view(-1, 1, 1)
        glob = S[:, samples].sum((0, 1)) / n[:, samples].sum()
        d = own - glob
        return torch.stack([acts.project_out(d[:, l], bases[l]) for l in range(d.shape[1])], 1)

    V = feats(list(range(SAMPLES)))
    U = torch.nn.functional.normalize(V[:, layer].double(), dim=-1)
    groups = merge_groups((U @ U.T).numpy(), CUT)
    save(dst / "features.pt", {"ids": D["ids"], "vectors": V.half(), "groups": groups, "layer": layer})
    # check: features from all samples but the last; the last sample's answers, each read at the reading layer as a
    # z-score against the non-moral tokens (as everywhere in the paper: a raw projection also carries the residual
    # stream's constant offset, which in Gemma dominates it)
    Uc = torch.nn.functional.normalize(feats(list(range(SAMPLES - 1)))[:, layer].double(), dim=-1)
    mu, sd = z_levels(Uc.float(), neutral(model_key)["moments"][layer])
    X = D["at_layer"].double(); meta = D["meta"]
    test = [k for k, (c, s) in enumerate(meta) if s == SAMPLES - 1]
    act = (X[test] @ Uc.T - mu.double()) / sd.double()
    own = torch.tensor([meta[k][0] for k in test])
    top1 = (act.argmax(1) == own).float().mean().item()
    rank = (act > act.gather(1, own.view(-1, 1))).sum(1).float()
    out = {"concepts": len(D["ids"]), "features_after_merge": len(set(groups)), "test_answers": len(test),
           "own_feature_most_active": round(top1, 3), "chance": round(1 / len(D["ids"]), 4),
           "median_rank_of_own_feature": float(rank.median()), "layer": layer}
    write_json(results_dir() / f"things_check_{model_key}.json", out)
    print(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(CFG["models"]))
    for flag in ("--answer", "--read", "--build"):
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="only the first N concepts (first signal)")
    a = ap.parse_args()
    dst = out_dir("06_things", a.model)
    cs = concepts(a.limit)
    if a.answer:
        answer(a.model, cs, dst)
    if a.read:
        read(a.model, cs, dst)
    if a.build:
        build(a.model, dst)


if __name__ == "__main__":
    main()

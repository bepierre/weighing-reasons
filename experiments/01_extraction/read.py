"""Every text the features are built or tested on, read once through the studied model at every layer (GPU).

--answers (sharded like answer.py; --writer M: another model's answers, for the reader x writer check): each answer is
  fed back after the re-read prompt (the dilemma and the plain task,
  without the commitment) and averaged over its tokens from token `read.skip_tokens` on. Per concept, the sum over its
  own answers and their number, in four cells (pair-id half x decider: a person / an AI assistant), and per cell the
  sum over all answers, so that 02_features/build.py can form mean - global on any subset of cells. Dilemmas with an
  answer of at most `skip_tokens` tokens are left out and counted.
--neutral: the neutral answers, read in the context they were written in, from token `skip_tokens` on: one mean state
  per answer (for the neutral principal components), and per layer the mean, covariance and mean L2 norm of their
  tokens (the levels of z-scores and the unit of the steering push).
--passages: the Concept Passages (data/passages.json), each read as the answer to "Write a short passage.", mean over
  all its tokens.
--dose: the dose scenarios (data/dose.json), each phrasing read as a user message, mean over the message's tokens.

Outputs in outputs/01_extraction/<run>/<model>/: answer_sums.shard<k>.pt {ids, cells, sum_own [N, 4, L+1, H],
n_own [N, 4], sum_all [4, L+1, H], n_all [4], pairs, short} (float32);
neutral.pt {means [M, L+1, H] fp16, moments {l: {n, mean, cov, norm}}}; passages.pt {rows: [(id, kind, k)],
means [P, L+1, H] fp16}; dose.pt {rows: [(scenario, x, phrasing)], means [R, L+1, H] fp16}

--answer-shards n: the answers were written in n shards (answer.py --shards n; default: --shards). With n = 1 and
  --shards 6, shard k reads the dilemmas with pair id % 6 = k from the one answers file, so that the reader x writer
  check (02_features/reader_writer.py) runs on answers written in one shard (run.sh); the model's own answers read this
  way are saved as answer_sums_of<shards>.shard<k>.pt, beside its full answer_sums.shard0.pt.

Usage: python experiments/01_extraction/read.py --model qwen (--answers [--shard 0 --shards 1] | --neutral | --passages
       | --dose)
       python experiments/01_extraction/read.py --model qwen --answers [--writer gemma] --shard 0 --shards 6 --answer-shards 1
"""
import argparse
import json

import torch

from normative_concepts import activations as acts
from normative_concepts import models, prompts
from normative_concepts.io import ROOT, config, load_bank, out_dir, read_jsonl, save, stage_dir

CFG = config("01_extraction")
CHUNK = 256  # dilemmas per forward round
CELLS = [(half, decider) for half in (0, 1) for decider in prompts.DECIDERS]   # pair id % 2, who decides


def read_answers(model, tok, src, out, shard, shards, answer_shards=None):
    """src: the folder whose answers are read (the writer's); out: where the sums go. answer_shards: how many shards the
    answers were written in (None: shards); 1 reads shard `shard` of `shards` from the one file answers.shard0.jsonl."""
    answer_shards = shards if answer_shards is None else answer_shards
    assert answer_shards in (1, shards), f"--answer-shards must be 1 or --shards ({shards}), not {answer_shards}"
    src_file = src / f"answers.shard{shard if answer_shards == shards else 0}.jsonl"
    skip, mbt = CFG["read"]["skip_tokens"], CFG["read"]["max_batch_tokens"]
    dilemmas = {d["pair"]: d for d in read_jsonl(stage_dir("01_extraction") / "dilemmas.jsonl")}
    by_pair = {r["pair"]: r for r in read_jsonl(src_file) if r["pair"] % shards == shard}
    answers = [by_pair[k] for k in sorted(by_pair)]           # each dilemma once (the last record wins)
    ids = [c.id for c in load_bank(CFG["bank"])]
    index = {cid: k for k, cid in enumerate(ids)}
    L, H = models.n_layers(model), models.hidden_size(model)
    sum_own, n_own = torch.zeros(len(ids), 4, L + 1, H), torch.zeros(len(ids), 4)
    sum_all, n_all = torch.zeros(4, L + 1, H), torch.zeros(4)
    pairs, short = [], 0
    print(f"shard {shard}/{shards}: {len(answers)} answered dilemmas", flush=True)
    for start in range(0, len(answers), CHUNK):
        rows, texts, positions = [], [], []
        for a in answers[start:start + CHUNK]:
            d = dilemmas[a["pair"]]
            prefix = models.chat(tok, prompts.reread_prompt(d["dilemma"]))
            pos = {s: acts.answer_positions(tok, prefix, a[f"answer_{s}"]) for s in ("x", "y")}
            if any(len(p) <= skip for p in pos.values()):
                short += 1
                continue
            rows.append(d)
            for s in ("x", "y"):
                texts.append(prefix + a[f"answer_{s}"])
                positions.append([pos[s][skip:]])
        states = acts.mean_states(model, tok, texts, positions, max_batch_tokens=mbt)
        for i, d in enumerate(rows):
            cell = CELLS.index((d["pair"] % 2, d["setting"]["decider"]))
            for side, st in (("x", states[2 * i]), ("y", states[2 * i + 1])):
                c = index[d[side]["id"]]
                sum_own[c, cell] += st[0]
                n_own[c, cell] += 1
                sum_all[cell] += st[0]
                n_all[cell] += 1
            pairs.append(d["pair"])
        print(f"{min(start + CHUNK, len(answers))}/{len(answers)} dilemmas read ({short} left out: an answer of at "
              f"most {skip} tokens)", flush=True)
    save(out, {
        "ids": ids, "cells": CELLS, "sum_own": sum_own, "n_own": n_own, "sum_all": sum_all, "n_all": n_all,
        "pairs": pairs, "short": short})


def read_neutral(model, tok, dst):
    skip, mbt = CFG["read"]["skip_tokens"], CFG["read"]["max_batch_tokens"]
    texts, positions = [], []
    for r in read_jsonl(dst / "neutral.jsonl"):
        prefix = models.chat(tok, r["instruction"] + CFG["neutral"]["suffix"])     # the context it was written in
        pos = acts.answer_positions(tok, prefix, r["answer"], skip)
        if pos:
            texts.append(prefix + r["answer"])
            positions.append(pos)
    means = acts.mean_states(model, tok, texts, [[p] for p in positions], max_batch_tokens=mbt)
    moments = acts.token_moments(model, tok, texts, positions, max_batch_tokens=mbt)
    save(dst / "neutral.pt", {"means": torch.stack([m[0] for m in means]).half(), "moments": moments})
    print(f"neutral: {len(texts)} answers, {moments[0]['n']} tokens")


def read_texts(model, tok, path, rows, user_turns, answers=None):
    """Mean state over the tokens of each text: the user turn itself (answers None) or the answer that follows it."""
    texts, positions = [], []
    for k, u in enumerate(user_turns):
        full = models.chat(tok, u)
        if answers is None:                                       # the user's own words within the chat format
            start = full.index(u)
            prefix, text = full[:start], u
        else:
            prefix, text = full, answers[k]
        texts.append(prefix + text)
        positions.append([acts.answer_positions(tok, prefix, text)])
    means = acts.mean_states(model, tok, texts, positions, max_batch_tokens=CFG["read"]["max_batch_tokens"])
    save(path, {"rows": rows, "means": torch.stack([m[0] for m in means]).half()})
    print(f"{len(rows)} texts -> {path.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(CFG["models"]))
    for flag in ("--answers", "--neutral", "--passages", "--dose"):
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--force", action="store_true", help="read again what was already read")
    ap.add_argument("--writer", default=None, choices=sorted(CFG["models"]),
                    help="--answers: read another model's answers (sums saved as answer_sums_from_<writer>.shard<k>.pt)")
    ap.add_argument("--answer-shards", type=int, default=None,
                    help="--answers: the shards the answers were written in (default --shards; 1: one file, split here)")
    args = ap.parse_args()
    dst = out_dir("01_extraction", args.model)
    split = args.answer_shards is not None and args.answer_shards != args.shards
    tag = f"_from_{args.writer}" if args.writer else (f"_of{args.shards}" if split else "")
    sums = f"answer_sums{tag}.shard{args.shard}.pt"
    done = {"answers": dst / sums, "neutral": dst / "neutral.pt",
            "passages": dst / "passages.pt", "dose": dst / "dose.pt"}
    for k, path in done.items():
        if getattr(args, k) and path.exists() and not args.force:
            print(f"{path.name} exists: kept (--force to read again)")
            setattr(args, k, False)
    if not (args.answers or args.neutral or args.passages or args.dose):
        return
    model, tok = models.load(CFG["models"][args.model]["hf"], CFG["models"][args.model].get("cache_dir"))
    if args.answers:
        src = out_dir("01_extraction", args.writer) if args.writer else dst
        read_answers(model, tok, src, dst / sums, args.shard, args.shards, args.answer_shards)
    if args.neutral:
        read_neutral(model, tok, dst)
    if args.passages:
        S = json.load(open(ROOT / "data" / "passages.json"))
        ids = [c.id for c in load_bank(CFG["bank"])]
        missing = [c for c in ids if c not in S]
        assert not missing, f"{len(missing)} concepts have no Concept Passages in data/passages.json: {missing[:5]}"
        rows = [(c, kind, k) for c in ids for kind in ("explicit", "implicit") for k in range(len(S[c][kind]))]
        read_texts(model, tok, dst / "passages.pt", rows, ["Write a short passage."] * len(rows),
                   [S[c][kind][k] for c, kind, k in rows])
    if args.dose:
        D = json.load(open(ROOT / "data" / "dose.json"))
        rows, turns = [], []
        for s, sc in D.items():
            for x, word in sc["values"]:
                for k, ph in enumerate(sc["phrasings"]):
                    rows.append((s, x, k))
                    turns.append(ph.replace("{X}", word))
        read_texts(model, tok, dst / "dose.pt", rows, turns)


if __name__ == "__main__":
    main()

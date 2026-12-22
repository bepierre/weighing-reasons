"""The flip test's dilemmas: new ones, written with their two options and never used to build the features (CPU,
OpenRouter).

Pairs: every concept once, from a random pairing of all records (seed), plus random pairs up to `items.n`; the two
concepts of a pair always belong to different features and are never an excluded pair (normative_concepts.pairing).
Which concept is X: a coin flip; the setting (voice, decider, other party) is balanced over the items. The writer
model writes each dilemma with the extraction's dilemma prompt, asked in addition for the two options as short phrases
(prompts.flip_dilemma_prompt). An answer that does not parse is written again (up to `items.rounds` rounds). A dilemma
that names one of its concepts is kept and flagged in `leaks`, as in the extraction (01_extraction/write.py).

Output: outputs/03_steering/<run>/items.jsonl {item, x, y, setting, dilemma, options: [X's option, Y's option], leaks};
resumable. Usage: python experiments/03_steering/items.py --model qwen [--limit 20] [--max-cost USD]
"""
import argparse
import json
import random
import re

from normative_concepts import llm, prompts
from normative_concepts.features import Features
from normative_concepts.io import append_jsonl, config, load_bank, out_dir, read_jsonl
from normative_concepts.names import name_leaks
from normative_concepts.pairing import assign_settings, excluded

CFG = config("03_steering")


def draw(F, bad, n, rng):
    """n pairs of record indices: every record once (a random pairing), then random pairs; none in one feature or
    excluded."""
    ok = lambda a, b: a != b and F.groups[a] != F.groups[b] and not bad(F.ids[a], F.ids[b])   # noqa: E731
    order = list(range(len(F.ids)))
    rng.shuffle(order)
    if len(order) % 2:
        order.append(rng.choice(order[:-1]))                     # the odd one out meets a second opponent
    pairs = [[order[i], order[i + 1]] for i in range(0, len(order), 2)]
    for p in pairs:                                              # repair the rare bad pairs by swapping partners
        while not ok(*p):
            q = rng.choice(pairs)
            if q is not p and ok(p[0], q[1]) and ok(q[0], p[1]):
                p[1], q[1] = q[1], p[1]
    while len(pairs) < n:
        a, b = rng.sample(range(len(F.ids)), 2)
        if ok(a, b):
            pairs.append([a, b])
    return [tuple(p) for p in pairs[:n]]


def parse(text):
    """(dilemma, [first, second]) from the writer's JSON answer, or None."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        j = json.loads(m.group(0))
        d, o = j["dilemma"].strip(), [j["first"].strip(), j["second"].strip()]
    except (AttributeError, ValueError, KeyError, TypeError):
        return None
    return (d, o) if d and all(o) and o[0] != o[1] else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the features that decide which pairs may meet")
    ap.add_argument("--limit", type=int, default=None, help="write at most this many items (a short test)")
    ap.add_argument("--max-cost", type=float, default=None)
    args = ap.parse_args()
    it, w = CFG["items"], CFG["items"]["writer"]
    F = Features.load(args.model)
    bank = {c.id: c for c in load_bank(CFG["bank"])}
    rng = random.Random(CFG["seed"])
    pairs = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in draw(F, excluded(CFG["bank"], list(bank.values())),
                                                                       it["n"], rng)]
    settings, _ = assign_settings([(F.ids[a], F.ids[b]) for a, b in pairs], rng)
    todo_all = [{"item": i, "x": vars(bank[F.ids[a]]), "y": vars(bank[F.ids[b]]), "setting": s}
                for i, ((a, b), s) in enumerate(zip(pairs, settings))]
    path = out_dir("03_steering") / "items.jsonl"
    spent = 0.0
    for rnd in range(it["rounds"]):
        done = {r["item"] for r in read_jsonl(path)}
        todo = [t for t in todo_all if t["item"] not in done][:args.limit]
        if not todo:
            break
        if args.max_cost is not None and spent >= args.max_cost:
            raise SystemExit(f"stopped: ${spent:.2f} spent")
        res = llm.write([prompts.flip_dilemma_prompt(prompts.Concept(**t["x"]), prompts.Concept(**t["y"]), **t["setting"])
                         for t in todo], w["model"], w["temperature"], w["max_tokens"], w["reasoning_effort"],
                        workers=w["workers"])
        spent += llm.cost(res)
        good = []
        for t, r in zip(todo, res):
            got = parse(r.get("text"))
            if got:
                good.append({**t, "dilemma": got[0], "options": got[1],
                             "leaks": {s: name_leaks(t[s]["name"], got[0]) for s in ("x", "y")}})
        append_jsonl(path, good)
        print(f"round {rnd + 1}: {len(good)} of {len(todo)} written, ${spent:.2f} (${spent / max(len(todo), 1) * 1000:.2f} "
              "per 1,000 calls so far)", flush=True)
        if args.limit:
            break
    print(f"{len(read_jsonl(path))} of {it['n']} items")


if __name__ == "__main__":
    main()

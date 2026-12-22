"""The paper's pair schedule: the first pass's schedule (1,105 concepts) extended to all 1,159 concepts (CPU).

The paper's run did not draw its schedule with pairs.py over all 1,159 concepts: it extended the schedule of a first
pass over the 1,105 concepts of the audited three-pass bank (the ids before C1721; pairs.py, run `first_pass`), so that the first
pass's dilemmas could be reused. The 54 new concepts join it as if all had been drawn together: they meet each other in
a random 4-regular graph (about the 4.7% of opponents a joint draw would give), and each of their other 96 opponents
comes from swaps: a random old pair (a, b) is replaced by (new, a) and (new, b), so every old concept keeps exactly 100
opponents and gains new ones at random. Excluded pairs (pairing.excluded) are excluded as in pairs.py. Which concept is
X: a coin flip; the settings of the new pairs are balanced per concept as in pairing.assign_settings, counting the
kept pairs' settings first. Old pairs keep their id, setting and dilemma; new pairs get ids from 55,250 on.

Inputs (recorded outputs of the first pass, experiments/README.md "Recorded inputs"):
outputs/01_extraction/first_pass/{pairs.jsonl, dilemmas.jsonl}.
Output: outputs/01_extraction/<run>/pairs.jsonl and dilemmas.jsonl (the kept first-pass dilemmas; write.py writes the
rest). An existing pairs.jsonl is kept.

The paper's schedule was drawn by this code with one difference: the two pairs a swap makes, (new, a) and (new, b),
were taken in Python's iteration order of the set {a, b}, which follows the process's unseeded string hashing; this
code takes them in sorted order, so a new draw is reproducible. `--check` replays the draw with the order of each
swap's two pairs taken from the stored schedule and asserts that the result is byte-identical to the stored
pairs.jsonl (and its kept dilemmas to the stored dilemmas.jsonl).

Usage: python experiments/01_extraction/extend.py [--check]
"""
import argparse
import json
import random
from collections import Counter, defaultdict

import networkx as nx

from normative_concepts import prompts
from normative_concepts.io import config, load_bank, read_jsonl, stage_dir
from normative_concepts.pairing import excluded

CFG = config("01_extraction")
OUT = stage_dir("01_extraction")
SRC = stage_dir("01_extraction", run="first_pass")
FIRST_NEW = 1721                                # the first id the first pass did not have
SEED = 20261124
N_OLD_PAIRS = 55_250


def draw(order=None):
    """The extended schedule: (rows, kept first-pass pair ids). `order(new, (a, b))` orders a swap's two pairs."""
    rng = random.Random(SEED)
    bank = load_bank(CFG["bank"])
    by_id = {c.id: c for c in bank}
    bad = excluded(CFG["bank"], bank)
    degree = CFG["pairs"]["opponents"]
    old_pairs = read_jsonl(SRC / "pairs.jsonl")
    new = [c.id for c in bank if int(c.id[1:]) >= FIRST_NEW]
    assert len(new) == 54 and len(old_pairs) == N_OLD_PAIRS
    edges = {frozenset((p["x"]["id"], p["y"]["id"])): p for p in old_pairs}
    G = nx.Graph()
    G.add_edges_from(tuple(sorted(e)) for e in edges)
    for _ in range(1000):                       # new-new: a random 4-regular graph without excluded pairs
        H = nx.random_regular_graph(4, len(new), seed=rng.randrange(2 ** 31))
        nn = [(new[a], new[b]) for a, b in H.edges]
        if not any(bad(a, b) for a, b in nn):
            break
    else:
        raise SystemExit("no 4-regular graph among the new concepts without excluded pairs")
    G.add_edges_from(nn)
    removed, added = [], list(nn)
    old_list = list(edges)
    for n in new:                               # swaps: (a, b) -> (n, a), (n, b)
        while G.degree(n) < degree:
            e = old_list[rng.randrange(len(old_list))]
            a, b = order(n, e) if order else sorted(e)
            if not G.has_edge(a, b) or a in new or b in new or G.has_edge(n, a) or G.has_edge(n, b) \
                    or bad(n, a) or bad(n, b):
                continue
            G.remove_edge(a, b)
            removed.append(e)
            G.add_edges_from([(n, a), (n, b)])
            added += [(n, a), (n, b)]
    assert all(d == degree for _, d in G.degree) and G.number_of_nodes() == len(bank)
    assert not any(bad(a, b) for a, b in G.edges)
    added = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in added]          # which is X
    gone = set(removed)
    kept = [p for e, p in edges.items() if e not in gone]
    # settings of the new pairs: the greedy balance of pairing.assign_settings, counting the kept pairs first, so the
    # new pairs also fill the gaps the set-aside pairs left in the old concepts' balance
    cells = [(v, d) for v in prompts.VOICES for d in prompts.DECIDERS]
    count = {"cell": defaultdict(Counter), "other": defaultdict(Counter)}
    for p in kept:
        for side in ("x", "y"):
            count["cell"][p[side]["id"]][(p["setting"]["voice"], p["setting"]["decider"])] += 1
            count["other"][p[side]["id"]][p["setting"]["other"]] += 1
    settings = []
    for a, b in added:
        chosen = {}
        for slot, values in (("cell", cells), ("other", prompts.OTHERS)):
            vals = list(values)
            rng.shuffle(vals)
            v = min(vals, key=lambda v: count[slot][a][v] + count[slot][b][v])
            count[slot][a][v] += 1
            count[slot][b][v] += 1
            chosen[slot] = v
        settings.append({"voice": chosen["cell"][0], "decider": chosen["cell"][1], "other": chosen["other"]})
    for p in kept:                                                    # the prompt is unchanged since the first pass
        assert p["prompt"] == prompts.dilemma_prompt(prompts.Concept(**p["x"]), prompts.Concept(**p["y"]), **p["setting"])
    rows = kept + [{"pair": N_OLD_PAIRS + i, "x": vars(by_id[a]), "y": vars(by_id[b]), "setting": s,
                    "prompt": prompts.dilemma_prompt(by_id[a], by_id[b], **s)}
                   for i, ((a, b), s) in enumerate(zip(added, settings))]
    rows.sort(key=lambda p: p["pair"])
    print(f"{len(rows)} pairs ({len(kept)} kept, {len(removed)} old set aside, {len(added)} new: {len(nn)} new-new)")
    return rows, {p["pair"] for p in kept}


def lines(rows):
    return [json.dumps(p) + "\n" for p in rows]


def kept_dilemmas(keep_ids):
    return [line for line in open(SRC / "dilemmas.jsonl") if json.loads(line)["pair"] in keep_ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="replay the paper's draw (swap order from the stored schedule) and compare with it")
    args = ap.parse_args()
    if args.check:
        stored = (OUT / "pairs.jsonl").read_text()
        pid = {frozenset((p["x"]["id"], p["y"]["id"])): p["pair"] for p in map(json.loads, stored.splitlines())}
        rows, keep = draw(order=lambda n, e: sorted(e, key=lambda c: pid.get(frozenset((n, c)), float("inf"))))
        assert "".join(lines(rows)) == stored, "pairs.jsonl differs from the replayed draw"
        stored_dil = {json.loads(line)["pair"]: line for line in open(OUT / "dilemmas.jsonl")}
        kd = kept_dilemmas(keep)
        assert all(stored_dil[json.loads(line)["pair"]] == line for line in kd), "kept dilemmas differ"
        print(f"check passed: pairs.jsonl byte-identical; {len(kd)} kept first-pass dilemmas identical, "
              f"{len(stored_dil) - len(kd)} written by write.py")
        return
    if (OUT / "pairs.jsonl").exists():
        print(f"{OUT / 'pairs.jsonl'} exists: kept (the dilemmas are written for it; delete it to draw a new schedule)")
        return
    rows, keep = draw()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "pairs.jsonl", "w") as f:
        f.writelines(lines(rows))
    kd = kept_dilemmas(keep)
    with open(OUT / "dilemmas.jsonl", "w") as f:
        f.writelines(kd)
    print(f"{len(kd)} first-pass dilemmas kept, {len(rows) - len(kd)} to write (write.py)")


if __name__ == "__main__":
    main()

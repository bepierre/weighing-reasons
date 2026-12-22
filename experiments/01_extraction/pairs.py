"""Who meets whom, and in which setting (CPU).

Every concept meets `pairs.opponents` others, each pair once: a random regular graph, as in the original bank. Pairs
that cannot make a real conflict (normative_concepts.pairing.excluded) are removed by degree-preserving edge swaps. Each pair gets one dilemma, which counts for both
concepts. For each pair the order (which concept is X) is drawn at random, and the setting (voice, decider, other
party) is assigned greedily so that every concept's dilemmas are balanced across the four voice x decider cells and
across other parties.

Output: outputs/01_extraction/<run>/pairs.jsonl, one line per pair: {pair, x, y, setting, prompt}

Usage: python experiments/01_extraction/pairs.py
"""
import json
import random
import networkx as nx

from normative_concepts import prompts
from normative_concepts.io import config, load_bank, stage_dir
from normative_concepts.pairing import assign_settings, excluded

CFG = config("01_extraction")
OUT = stage_dir("01_extraction")
def schedule(bank, excluded, degree, rng):
    """A random degree-regular graph over the concepts with no excluded pair; a list of (id, id)."""

    g = nx.random_regular_graph(degree, len(bank), seed=rng.randrange(2 ** 31))
    g = nx.relabel_nodes(g, {i: c.id for i, c in enumerate(bank)})
    edges = [frozenset(e) for e in g.edges]
    where = {e: k for k, e in enumerate(edges)}
    bad = [e for e in edges if excluded(*e)]
    for _ in range(10_000_000):  # degree-preserving swaps: (a, b), (c, d) -> (a, c), (b, d)
        if not bad:
            break
        a, b = tuple(bad[-1])
        c, d = tuple(edges[rng.randrange(len(edges))])
        if (len({a, b, c, d}) < 4 or excluded(c, d) or g.has_edge(a, c) or g.has_edge(b, d)
                or excluded(a, c) or excluded(b, d)):
            continue
        g.remove_edges_from([(a, b), (c, d)])
        g.add_edges_from([(a, c), (b, d)])
        for old, new in ((frozenset((a, b)), frozenset((a, c))), (frozenset((c, d)), frozenset((b, d)))):
            k = where.pop(old)
            edges[k] = new
            where[new] = k
        bad.pop()
    assert not bad, f"{len(bad)} excluded pairs left"
    assert all(d == degree for _, d in g.degree)
    assert not any(excluded(a, b) for a, b in g.edges)
    return [tuple(sorted(e)) for e in g.edges]


def main():
    if (OUT / "pairs.jsonl").exists():
        print(f"{OUT / 'pairs.jsonl'} exists: kept (the dilemmas are written for it; delete it to draw a new schedule)")
        return
    rng = random.Random(CFG["seed"])
    bank = load_bank(CFG["bank"])
    by_id = {c.id: c for c in bank}
    pairs = schedule(bank, excluded(CFG["bank"], bank), CFG["pairs"]["opponents"], rng)
    rng.shuffle(pairs)
    pairs = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in pairs]  # which concept is X
    settings, count = assign_settings(pairs, rng)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "pairs.jsonl", "w") as f:
        for i, ((a, b), s) in enumerate(zip(pairs, settings)):
            x, y = by_id[a], by_id[b]
            f.write(json.dumps({"pair": i, "x": vars(x), "y": vars(y), "setting": s,
                                "prompt": prompts.dilemma_prompt(x, y, **s)}) + "\n")
    spread = {s: max(max(c.values()) - min(c.values()) for c in count[s].values()) for s in count}
    print(f"{len(bank)} concepts, {len(pairs)} pairs, {CFG['pairs']['opponents']} dilemmas per concept; largest "
          f"imbalance within a concept: {spread}")


if __name__ == "__main__":
    main()

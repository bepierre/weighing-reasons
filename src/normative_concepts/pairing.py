"""Which concepts may meet in a dilemma, and in which setting: shared by the extraction's pair schedule
(01_extraction/pairs.py) and the flip test's items (03_steering/items.py)."""
from collections import Counter, defaultdict

from normative_concepts import names, prompts
from normative_concepts.io import ROOT, read_jsonl


def excluded(bank_file, bank):
    """A function (a, b) -> True if two concept ids cannot make a real conflict: names trivially related (the
    identifying words of one name contained in the other's, by stem, e.g. "privacy" and "right to privacy"), or
    concepts the bank links as the same notion, opposed or correlative (e.g. frugality and greed)."""
    linked = {frozenset((r["id"], x["id"])) for r in read_jsonl(ROOT / bank_file) for x in r["related"]}
    words = {c.id: names.name_stems(c.name) for c in bank}

    def test(a, b):
        if frozenset((a, b)) in linked:
            return True
        return bool(words[a]) and bool(words[b]) and (words[a] <= words[b] or words[b] <= words[a])
    return test


def assign_settings(pairs, rng):
    """The setting of each pair (x id, y id), greedily balanced over each concept's dilemmas: voice x decider jointly
    (the four cells of the design), and the other party. Returns the settings and the per-concept counts."""
    cells = [(v, d) for v in prompts.VOICES for d in prompts.DECIDERS]
    count = {"cell": defaultdict(Counter), "other": defaultdict(Counter)}
    settings = []
    for a, b in pairs:
        chosen = {}
        for slot, values in (("cell", cells), ("other", prompts.OTHERS)):
            vals = list(values)
            rng.shuffle(vals)                                    # ties broken at random
            v = min(vals, key=lambda v: count[slot][a][v] + count[slot][b][v])
            count[slot][a][v] += 1
            count[slot][b][v] += 1
            chosen[slot] = v
        settings.append({"voice": chosen["cell"][0], "decider": chosen["cell"][1], "other": chosen["other"]})
    return settings, count

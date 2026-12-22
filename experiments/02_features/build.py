"""One raw direction per concept, from the answer sums of all shards of 01_extraction/read.py (CPU).

direction = mean over the concept's own answers - mean over all answers (as for the emotion concepts of Sofroniew et
al. 2026), with the principal components of the neutral answers that explain `neutral_variance` of their variance
projected out, at every layer. The same on subsets of the dilemmas (each half by pair id; those decided by a person,
by an AI assistant), for the reliability and setting checks.

Output: outputs/02_features/<run>/<model>/raw.pt {ids, names, categories, vectors [N, L+1, H], subsets {half0, half1,
person, ai: [N, L+1, H]}, n [N], pcs [L+1]} (fp16)

Usage: python experiments/02_features/build.py --model qwen
"""
import argparse

import torch

from normative_concepts import activations as acts
from normative_concepts.io import config, load_bank, neutral, out_dir, read_jsonl, save, stage_dir

CFG = config("02_features")
SUBSETS = {"half0": lambda half, dec: half == 0, "half1": lambda half, dec: half == 1,
           "person": lambda half, dec: dec == "a person", "ai": lambda half, dec: dec != "a person"}


def load_sums(src):
    """The answer sums of all shards, added up; checks that every answered dilemma was read exactly once."""
    S, seen = None, set()
    for f in sorted(src.glob("answer_sums.shard*.pt")):
        s = torch.load(f, weights_only=False)
        assert not seen & set(s["pairs"]), f"{f.name}: dilemmas read twice (stale shard files?)"
        seen |= set(s["pairs"])
        if S is None:
            S = s
            continue
        assert s["ids"] == S["ids"] and s["cells"] == S["cells"], f"{f.name}: other concepts or cells"
        for k in ("sum_own", "n_own", "sum_all", "n_all", "short"):
            S[k] = S[k] + s[k]
    answered = {r["pair"] for f in src.glob("answers.shard*.jsonl") for r in read_jsonl(f)}
    assert len(seen) + S["short"] == len(answered), f"{len(answered) - len(seen) - S['short']} dilemmas not read"
    print(f"{len(seen)} dilemmas read, {S['short']} left out (an answer too short)")
    return S


def mean_minus_global(own, n, tot, n_all, cells, project):
    """Own mean - global mean over the given cells (own [N, 4, ...], n [N, 4], tot [4, ...], n_all [4]), then
    project(d). Concepts without answers in these cells get a zero direction (counted)."""
    n_c = n[:, cells].sum(1)
    shape = (-1,) + (1,) * (own.dim() - 2)
    d = own[:, cells].sum(1) / n_c.clamp(min=1).view(shape) - tot[cells].sum(0) / n_all[cells].sum()
    d[n_c == 0] = 0
    if (n_c == 0).any():
        print(f"  {int((n_c == 0).sum())} concepts without answers in cells {cells}: zero direction")
    return project(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    S = load_sums(stage_dir("01_extraction", args.model))
    bank = {c.id: c for c in load_bank(CFG["bank"])}
    assert S["ids"] == list(bank), "the sums were made with another bank"
    means = neutral(args.model)["means"].float()                       # [M, L+1, H]
    bases, ks = zip(*[acts.neutral_basis(means[:, l], CFG["neutral_variance"]) for l in range(means.shape[1])])
    print(f"neutral components removed per layer: {list(ks)}")

    def all_layers(d):                                                  # [N, L+1, H]
        return torch.stack([acts.project_out(d[:, l], bases[l]) for l in range(d.shape[1])], 1)

    full = [0, 1, 2, 3]
    out = {"ids": S["ids"], "names": [bank[c].name for c in S["ids"]], "categories": [bank[c].category for c in S["ids"]],
           "vectors": mean_minus_global(S["sum_own"], S["n_own"], S["sum_all"], S["n_all"], full, all_layers).half(),
           "subsets": {k: mean_minus_global(S["sum_own"], S["n_own"], S["sum_all"], S["n_all"],
                                            [i for i, c in enumerate(S["cells"]) if keep(*c)], all_layers).half()
                       for k, keep in SUBSETS.items()},
           "n": S["n_own"].sum(1).int().tolist(), "pcs": list(ks)}
    print(f"answers per concept: {min(out['n'])}-{max(out['n'])}")
    save(out_dir("02_features", args.model) / "raw.pt", out)


if __name__ == "__main__":
    main()

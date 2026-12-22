"""The final features (CPU). Near-duplicates are merged, and groups whose members are all labelled specific are
sharpened against the rest of the bank.

Merge: records with the same name, or with cosine >= `merge` to every other member of their group at the reading layer
(complete linkage), share one direction at every layer: the normalised mean of their unit directions.
Sharpen: a difference of means is a pattern that also carries what neighbouring concepts share (Haufe et al. 2014).
With U the unit group directions at a layer, the ridge-regularised dual basis
    R = (U U^T + lam * ev * I)^-1 U,   ev the mean eigenvalue of U U^T, rows renormalised,
shrinks every axis the concepts share. Groups with no member labelled general (bank/specificity.json) take their row
of R; the others keep their merged direction.

Output: outputs/02_features/<run>/<model>/features.pt {ids, names, categories, groups, specific, vectors [N, L+1, H]
(final), plain [N, L+1, H] (merged, unsharpened), lams {lam: [N, H] at the reading layer} (fig:sharpening), reading_layer,
merge, lam} (fp16); merge_report.json (every group of several records; pairs that lower cut-offs would fuse)

Usage: python experiments/02_features/features.py --model qwen
"""
import argparse
import json

import torch

from normative_concepts import settings
from normative_concepts.io import ROOT, config, out_dir, save, write_json

CFG = config("02_features")


def merge_groups(C, cut):
    """Group index per record: complete linkage at `cut` on the cosine matrix C (every pair in a group >= cut), on
    geometry only (never by name). Pairs are joined from the most similar down."""
    n = len(C)
    g = list(range(n))
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if C[i, j] >= cut]
    for i, j in sorted(pairs, key=lambda p: -float(C[p])):
        a, b = g[i], g[j]
        if a == b:
            continue
        A_, B_ = [k for k in range(n) if g[k] == a], [k for k in range(n) if g[k] == b]
        if all(C[x, y] >= cut for x in A_ for y in B_):
            for k in B_:
                g[k] = a
    order = sorted(set(g))
    return [order.index(x) for x in g]


def sharpen(U, lam):
    """The ridge-regularised dual basis of the unit rows of U, rows renormalised (lam = 0: U itself)."""
    if lam == 0:
        return U
    G = U @ U.T
    ev = torch.linalg.eigvalsh(G).mean()
    return torch.nn.functional.normalize(torch.linalg.solve(G + lam * ev * torch.eye(len(U), dtype=G.dtype), U), dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    dst = out_dir("02_features", args.model)
    R = torch.load(dst / "raw.pt", weights_only=False, mmap=True)
    read = settings.read(args.model)["reading_layer"]
    labels = json.load(open(ROOT / "bank" / "specificity.json"))["labels"]
    missing = [c for c in R["ids"] if c not in labels]
    assert not missing, f"{len(missing)} concepts without a specificity label (label them with bank/specificity_prompt.md): {missing[:5]}"

    U = torch.nn.functional.normalize(R["vectors"][:, read].double(), dim=-1)
    C = (U @ U.T).numpy()                                               # numpy: fast scalar indexing in the loops
    g = merge_groups(C, CFG["merge"])
    M = torch.zeros(max(g) + 1, len(g), dtype=torch.float64)
    M[g, range(len(g))] = 1
    # the main record of a group: its broadest member (a general concept before a specific one), among equals the one
    # closest to the group's mean direction; a group is sharpened only if it has no general member
    mean = torch.nn.functional.normalize(M @ U, dim=-1)
    first = []
    for j in range(len(M)):
        members = [k for k in range(len(g)) if g[k] == j]
        first.append(max(members, key=lambda k: (labels[R["ids"][k]] == "general", float(U[k] @ mean[j]))))
    sharp = torch.tensor([labels[R["ids"][k]] == "specific" for k in first])
    print(f"{len(g)} records in {len(M)} features; {int(sharp.sum())} features sharpened ({int(sharp[g].sum())} records)")

    def group_dirs(X):                                                  # [N, H] -> [groups, H]
        return torch.nn.functional.normalize(M @ torch.nn.functional.normalize(X.double(), dim=-1), dim=-1)

    vectors = torch.zeros(R["vectors"].shape, dtype=torch.float16)
    plain = torch.zeros_like(vectors)
    for l in range(R["vectors"].shape[1]):
        Ug = group_dirs(R["vectors"][:, l])
        plain[:, l] = Ug[g].half()
        vectors[:, l] = torch.where(sharp[:, None], sharpen(Ug, CFG["lam"]), Ug)[g].half()
    Ug = group_dirs(R["vectors"][:, read])
    lams = {lam: torch.where(sharp[:, None], sharpen(Ug, lam), Ug)[g].half() for lam in CFG["lams"]}
    save(dst / "features.pt", {"ids": R["ids"], "names": R["names"], "categories": R["categories"], "groups": g,
                "first": first,
                "specific": sharp[g].tolist(), "vectors": vectors, "plain": plain, "lams": lams,
                "reading_layer": read, "merge": CFG["merge"], "lam": CFG["lam"]})

    clusters = [[R["names"][k] for k in range(len(g)) if g[k] == j] for j in range(len(M))]
    report = {"groups": [c for c in clusters if len(c) > 1]}
    for cut in (0.85, 0.8):                                             # what lower cut-offs would fuse in addition
        fused = [(R["names"][i], R["names"][j], round(float(C[i, j]), 3)) for i in range(len(g))
                 for j in range(i + 1, len(g)) if C[i, j] >= cut and g[i] != g[j]]
        report[f"pairs_{cut}"] = sorted(fused, key=lambda t: -t[2])
    write_json(dst / "merge_report.json", report)
    print(f"{len(report['groups'])} groups of several records; {len(report['pairs_0.85'])} more pairs at 0.85")


if __name__ == "__main__":
    main()

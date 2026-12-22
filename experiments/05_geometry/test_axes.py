"""Testing the interpretation of the components (CPU), Appendix C, step 2.

Each axis has two ends, each defined by 40 example concepts that an agent picked from the bank given only the
interpretation's definitions (the paper's axes: axis_definitions.json, built by build_chosen_axes.py from the picks of
pick_by_final_prompt.md and pick_axis2_relates_prompt.md). In every model, the axis is the
mean feature of the high end's examples minus that of the low end's, over the features kept by the filter at the
reading layer (members of one merged feature count once; examples whose feature was dropped are left out). The space
is that of principal_axes.py. Per axis and model:
- cosine with PC1..PC5 (components oriented as in principal_axes.py);
- variance along the axis, as a share of the variance along PC1, against random axes (as many examples drawn at
  random from the space; mean and 95th percentile);
- held out: the axis built from a random half of each end; share of the other half on its end's side of the midpoint
  (mean over splits);
- together: the share of the variance of the model's top-k components (k = number of axes) that the span of the k
  axes captures, against k axes built from random concepts (robust to rotations among the components).
Output: results/<name>_axes.json (default results/chosen_axes.json). Usage: python experiments/05_geometry/test_axes.py
[--axes axis_definitions.json] [--name chosen]

"""
import argparse
import json

import numpy as np

from normative_concepts import settings
from normative_concepts.features import Features
from normative_concepts.io import ROOT, results_dir, stage_dir, write_json

MODELS = ("qwen", "gemma", "olmo")
NULL, SPLITS = 1000, 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axes", default="axis_definitions.json", help="path relative to experiments/05_geometry/")
    ap.add_argument("--name", default="chosen", help="output results/<name>_axes.json")
    args = ap.parse_args()
    name = args.axes
    AXES = json.load(open(ROOT / "experiments" / "05_geometry" / name))["axes"]
    rng = np.random.default_rng(0)
    out = {}
    for m in MODELS:
        F = Features.load(m)
        U = F.unit(settings.read(m)["reading_layer"]).numpy().astype(np.float64)
        kept = set(json.load(open(stage_dir("04_validation", m) / "kept.json"))["kept"])
        rows = [k for k in F.first if F.ids[k] in kept]
        X = U[rows]
        _, s, Vt = np.linalg.svd(X, full_matrices=False)
        var = s ** 2 / (s ** 2).sum()
        idx = {r: k for k, r in enumerate(F.ids)}
        kept_rows = set(rows)
        ends = {}
        for a in AXES:
            for side in ("low", "high"):
                feats = []
                for x in a["poles"][side]["examples"]:
                    k = F.first[F.groups[idx[x["id"]]]]
                    if k in kept_rows and k not in feats:
                        feats.append(k)
                ends[a["key"], side] = feats
        for k, a in enumerate(AXES[:3]):                       # orientation as in principal_axes.py
            if (U[ends[a["key"], "high"]].mean(0) - U[ends[a["key"], "low"]].mean(0)) @ Vt[k] < 0:
                Vt[k] = -Vt[k]
        tot = (X ** 2).sum()
        share = lambda d: float(((X @ (d / np.linalg.norm(d))) ** 2).sum() / tot)
        res = {"var_pc": var[:5].tolist()}
        for a in AXES:
            lo, hi = U[ends[a["key"], "low"]], U[ends[a["key"], "high"]]
            d = hi.mean(0) - lo.mean(0)
            nl, nh = len(lo), len(hi)
            null = []
            for _ in range(NULL):
                c = rng.choice(len(rows), nl + nh, replace=False)
                null.append(share(X[c[nl:]].mean(0) - X[c[:nl]].mean(0)))
            acc = []
            for _ in range(SPLITS):
                pl, ph = rng.permutation(nl), rng.permutation(nh)
                bl, tl, bh, th = lo[pl[:nl // 2]], lo[pl[nl // 2:]], hi[ph[:nh // 2]], hi[ph[nh // 2:]]
                dd = bh.mean(0) - bl.mean(0)
                mid = (bh.mean(0) + bl.mean(0)) / 2 @ dd
                acc.append(((th @ dd > mid).sum() + (tl @ dd < mid).sum()) / (len(th) + len(tl)))
            res[a["key"]] = {"n": [nl, nh], "cos_pc": (Vt[:5] @ d / np.linalg.norm(d)).tolist(),
                             "share_over_pc1": share(d) / var[0],
                             "null_over_pc1": [float(np.mean(null) / var[0]), float(np.percentile(null, 95) / var[0])],
                             "held_out": float(np.mean(acc))}
            r = res[a["key"]]
            print(f"{m} {a['key']}: n {nl}/{nh}, cos PC1-5 {[round(c, 2) for c in r['cos_pc']]}, variance/PC1 "
                  f"{r['share_over_pc1']:.2f} (random {r['null_over_pc1'][0]:.2f}, 95th {r['null_over_pc1'][1]:.2f}), "
                  f"held out {r['held_out']:.2f}")
        # the axes together: share of the variance of the top-k components that their span captures (k = number of
        # axes), so that a rotation of the components does not count against them, against k random axes
        k = len(AXES)
        def span_share(dirs):
            Q, _ = np.linalg.qr(np.array(dirs).T)              # orthonormal basis of the span [H, k]
            return float(((X @ Q) ** 2).sum() / tot) / float(var[:k].sum())
        dirs = [U[ends[a["key"], "high"]].mean(0) - U[ends[a["key"], "low"]].mean(0) for a in AXES]
        sizes = [(len(ends[a["key"], "low"]), len(ends[a["key"], "high"])) for a in AXES]
        null = []
        for _ in range(200):
            rd = []
            for nl, nh in sizes:
                c = rng.choice(len(rows), nl + nh, replace=False)
                rd.append(X[c[nl:]].mean(0) - X[c[:nl]].mean(0))
            null.append(span_share(rd))
        res["together"] = {"share_of_top_k": span_share(dirs), "k": k,
                           "null": [float(np.mean(null)), float(np.percentile(null, 95))]}
        print(f"{m} together: {k} axes capture {res['together']['share_of_top_k']:.2f} of the variance of the top {k} "
              f"components (random {np.mean(null):.2f}, 95th {np.percentile(null, 95):.2f})")
        out[m] = res
    write_json(results_dir() / f"{args.name}_axes.json", out)


if __name__ == "__main__":
    main()

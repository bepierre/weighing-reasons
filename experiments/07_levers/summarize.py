"""The levers tables (CPU): per model, dataset and configuration, the share of decisions reversed and the share of the
margin removed, with bootstrap intervals over items; the paired gaps of normative concepts to object concepts and to
random directions; and what the graphs look like (nodes per side, negatively active nodes, the diagnostic).

Main (every item): the band configurations. Appendix: the single-layer configurations (on the subset they ran on), and
every configuration on the uncertain items (the model's answer has p below `uncertain_p`).
The margin is the chosen side's log-odds; removed share of the margin: (margin - margin after) / margin, capped at
-1 and 1 per item.
Output: results/levers.json[model] = {dataset: {n, n_subset, n_uncertain, header_tokens (the chat template's tokens
  before the user's text, left out of every intervention: models.header_len),
  configs: {name: {reversed, removed: [mean, low, high], n}}, uncertain: {name: {...} or null},
  gaps: {to_object / to_random: {config without the pool: {reversed, removed}}} (normative minus the other, paired),
  nodes: {pool/site[/other]: {mean, none, at_least_3}},
  inactive: {pool: share of chosen-side band candidates with their effect on their side but not active},
  diagnostic: {n, joint_over_sum, conditional_over_single, orthogonal_over_single, first_off_activity_ratio, cos12:
  [mean, low, high]},
  overlap: {same, opposite: [mean, low, high], n_same, n_opposite}}}: how far an item's supporters (the band graph's
  normative nodes) point the same way, by the cosine of their directions at the reading layer (pools.pt): same, per
  item the mean over the two options of the mean cosine among that option's nodes (items with two or more nodes on
  each side); opposite, per item the mean cosine between nodes of different options.
Usage: python experiments/07_levers/summarize.py [--model qwen]
"""
import argparse

import itertools

import numpy as np
import torch

from normative_concepts.io import config, read_jsonl, stage_dir, update_results
from normative_concepts.stats import bootstrap_ci

CFG = config("07_levers")


def ci(v):
    """Mean and 95% bootstrap interval over items (a generator seeded for each interval, so that one number does not
    depend on how many others were computed before it)."""
    v = [x for x in v if np.isfinite(x)]
    return bootstrap_ci(v, CFG["bootstrap"], CFG["seed"]) if v else None


def measures(rows, name):
    """Per item: reversed (0/1) and the removed share of the margin, capped at -1 and 1 (1 already
    means the decision is reversed; uncapped, a few items with a tiny margin would dominate the mean)."""
    margin = np.array([abs(r["base"]) for r in rows])
    after = np.array([r["after"][name] for r in rows])
    return (after < 0).astype(float), np.clip((margin - after) / margin, -1.0, 1.0)


def overlap(rows, P, read):
    """Cosines between the supporters of the same option and of opposite options (see the module docstring)."""
    idx = {c: k for k, c in enumerate(P["ids"])}
    U = torch.nn.functional.normalize(P["U"][read].float(), dim=-1)
    same, opposite = [], []
    for r in rows:
        g = r["graph"]["band"]["normative"]
        sides = [[idx[x["id"]] for x in g[side] if x["node"]] for side in ("chosen", "other")]
        C = [(U[s] @ U[s].T).numpy() for s in sides]
        if all(len(s) >= 2 for s in sides):
            same.append(np.mean([np.mean([c[i, j] for i, j in itertools.combinations(range(len(c)), 2)]) for c in C]))
        if all(sides):
            opposite.append(float((U[sides[0]] @ U[sides[1]].T).mean()))
    return {"same": ci(same), "opposite": ci(opposite), "n_same": len(same), "n_opposite": len(opposite)}


def summarize(rows, pools=None):
    uncertain = lambda r: 1 / (1 + np.exp(-abs(r["base"]))) < CFG["uncertain_p"]     # noqa: E731
    assert len({r["start"] for r in rows}) == 1, "rows made with different template headers"
    out = {"n": len(rows), "n_subset": int(sum(r["subset"] for r in rows)), "n_uncertain": int(sum(map(uncertain, rows))),
           "header_tokens": rows[0]["start"], "configs": {}, "uncertain": {}, "gaps": {"to_object": {}, "to_random": {}}}
    names = sorted({n for r in rows for n in r["after"]})
    for name in names:
        have = [r for r in rows if name in r["after"]]
        rev, rem = measures(have, name)
        out["configs"][name] = {"reversed": ci(rev), "removed": ci(rem), "n": len(have)}
        unc = [r for r in have if uncertain(r)]
        out["uncertain"][name] = None
        if unc:
            rev, rem = measures(unc, name)
            out["uncertain"][name] = {"reversed": ci(rev), "removed": ci(rem), "n": len(unc)}
    for name in names:
        if not name.startswith("normative/"):
            continue
        rest = name.split("/", 1)[1]
        for other, key in (("object", "to_object"), ("random", "to_random")):
            o = f"random/{rest.replace('/off/', '/matched/')}" if other == "random" and "/off/" in rest else f"{other}/{rest}"
            have = [r for r in rows if name in r["after"] and o in r["after"]]
            if have:
                n_rev, n_rem = measures(have, name)
                o_rev, o_rem = measures(have, o)
                out["gaps"][key][rest] = {"reversed": ci(n_rev - o_rev), "removed": ci(n_rem - o_rem)}
    out["nodes"] = {}
    for key in sorted({k for r in rows for k in r["n_nodes"]}):
        v = np.array([r["n_nodes"][key] for r in rows if key in r["n_nodes"]])
        out["nodes"][key] = {"mean": float(v.mean()), "none": float((v == 0).mean()), "at_least_3": float((v >= 3).mean())}
    out["inactive"] = {}                                     # chosen-side candidates whose effect is on their side
    for pool in ("normative", "object"):                     # but that are not active on the prompt
        right = [x for r in rows for x in r["graph"]["band"][pool]["chosen"] if x["effect"] > 0]
        out["inactive"][pool] = float(np.mean([x["activity"] < CFG["active_z"] for x in right])) if right else None
    diag = [r["diag"] for r in rows if "diag" in r]
    if diag:
        joint = [d["joint"] / sum(d["singles"]) for d in diag if len(d["singles"]) == 3 and sum(d["singles"]) > 0]
        first_off = [a / b for d in diag for a, b in zip(d["others_activity"]["first_off"],
                                                         d["others_activity"]["without"]) if b > 0]
        orth = [o / s for d in diag for o, s in zip(d["orthogonal"], d["singles"][1:]) if s > 0]
        cond = [c / s for d in diag for c, s in zip(d["conditional"], d["singles"][1:]) if s > 0]
        out["diagnostic"] = {"n": len(diag), "joint_over_sum": ci(joint), "conditional_over_single": ci(cond),
                             "orthogonal_over_single": ci(orth), "first_off_activity_ratio": ci(first_off),
                             "cos12": ci([d["cos"][0][1] for d in diag])}
    if pools is not None:
        out["overlap"] = overlap(rows, pools["normative"], pools["layers"]["reading"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="only this model (default: every model with outputs)")
    a = ap.parse_args()
    for model in [a.model] if a.model else CFG["models"]:
        d = stage_dir("07_levers", model)
        pools = torch.load(d / "pools.pt", weights_only=False) if (d / "pools.pt").exists() else None
        res = {}
        for dataset in CFG["datasets"]:
            paths = sorted(d.glob(f"{dataset}.jsonl")) + sorted(d.glob(f"{dataset}.part*of*.jsonl"))
            paths = [q for q in paths if not q.name.endswith("_estimates.jsonl")]
            if not paths:
                continue
            rows = [r for q in paths for r in read_jsonl(q)]
            assert len({r["id"] for r in rows}) == len(rows), f"{model} {dataset}: an item appears twice"
            assert all("random/band/matched/top1" in r["after"] for r in rows), \
                f"{model} {dataset}: rows without the size-matched random control (written by run.py)"
            res[dataset] = s = summarize(rows, pools)
            c = s["configs"]
            line = ", ".join(f"{name.split('/')[0]} {100 * c[name]['reversed'][0]:.0f}%"
                             for name in c if name.endswith("/band/off/top1") or name.endswith("/band/matched/top1"))
            print(f"{model} {dataset} (n {len(rows)}): top-1 turned off, reversed: {line}; nodes per item "
                  f"{ {k: round(v['mean'], 1) for k, v in s['nodes'].items()} }", flush=True)
        if res:
            update_results("levers", model, res)


if __name__ == "__main__":
    main()

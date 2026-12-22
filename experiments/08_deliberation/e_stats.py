"""Appendix E's numbers on the runs, the readout and the lanes (CPU), per model:

runs: reasonings (generate.py) and those that end with a final answer (complete, not truncated); median length in
tokens per dataset.
readout (trace.py, traces_<dataset>.pt): median and 5th percentile of the probability on A and B together over all
readings; the share of runs whose reading after the last line agrees with the run's final answer; the share of runs
whose reading changes side at least once / twice; the share ending against the direct answer (07_levers rows, base > 0).
lanes (supporters.py, supporters_<dataset>.jsonl): mean lanes per option, the share of options with ten and with none;
matched nulls: median |mean effect| of the finalists with a matched null and of their nulls, and their ratio (3,000
pairs per model: 500 dilemmas x 3 finalists x 2 sides).

Output: results/e_stats.json {model: {...}}.

    python experiments/08_deliberation/e_stats.py
"""
import collections
import json

import numpy as np
import torch

from normative_concepts.io import config, read_jsonl, results_dir, stage_dir, write_json

CFG = config("08_deliberation")


def direct_answers(model):
    """{dilemma id: the direct answer favours the item's first option} from the balancing-graph run's rows (07_levers)."""
    out = {}
    d = stage_dir("07_levers", model)
    for ds in config("07_levers")["datasets"]:                  # the rows of each dataset (all parts), as summarize.py
        for f in sorted(d.glob(f"{ds}.jsonl")) + sorted(d.glob(f"{ds}.part*of*.jsonl")):
            if f.name.endswith("_estimates.jsonl"):
                continue
            for r in read_jsonl(f):
                out[r["id"]] = r["base"] > 0
    return out


def stats(model):
    d = stage_dir("08_deliberation", model)
    o = {}
    runs = read_jsonl(d / "reasonings.jsonl")
    ok = [r for r in runs if r["complete"] and not r["truncated"] and r["reasoning"]]
    o["runs"], o["with_final"] = len(runs), len(ok)
    for ds in CFG["datasets"]:
        o[f"median_tokens_{ds}"] = float(np.median([int(r["n_tokens"]) for r in ok if r["dataset"] == ds]))
    # the readout
    direct = direct_answers(model)
    mass, agree, changes, against, n = [], 0, [], 0, 0
    for ds in CFG["datasets"]:
        for t in torch.load(d / f"traces_{ds}.pt", weights_only=False):
            mass += list(map(float, t["ab_mass"]))
            lo = np.array(t["first_logodds"], float)
            fin = int(t["choice"]) == 0
            agree += (lo[-1] > 0) == fin
            n += 1
            s = np.sign(lo[1:])                                   # the readings after each line (not before the reasoning)
            changes.append(int((np.diff(s[s != 0]) != 0).sum()))
            if t["id"] in direct:
                against += fin != direct[t["id"]]
    o["ab_mass_median"], o["ab_mass_p5"] = float(np.median(mass)), float(np.percentile(mass, 5))
    o["last_reading_agrees"], o["traces"] = agree / n, n
    o["changes_mind_at_least_once"] = float(np.mean(np.array(changes) >= 1))
    o["changes_mind_twice"] = float(np.mean(np.array(changes) >= 2))
    o["ends_against_direct"] = against / n
    # the lanes and the matched nulls
    lanes, top, nul = [], [], []
    for ds in CFG["datasets"]:
        for r in read_jsonl(d / f"supporters_{ds}.jsonl"):
            lanes += [len(r["lanes"][s]) for s in ("x", "y")]
            eff = collections.defaultdict(list)
            for c in r["checks"]:
                eff[c["id"]].append(c["effect"])
            neff = collections.defaultdict(list)
            for c in r["null_checks"]:
                neff[(c["id"], c["null_of"])].append(c["effect"])
            for (_, of), v in neff.items():
                if of in eff:
                    top.append(abs(np.mean(eff[of])))
                    nul.append(abs(np.mean(v)))
    o["lanes_per_side_mean"] = float(np.mean(lanes))
    o["sides_with_10"] = float(np.mean(np.array(lanes) == 10))
    o["sides_empty"] = float(np.mean(np.array(lanes) == 0))
    o["finalist_abs_effect_median"], o["null_abs_effect_median"] = float(np.median(top)), float(np.median(nul))
    o["finalist_over_null_ratio_of_medians"] = float(np.median(top) / np.median(nul))
    o["pairs"] = len(top)
    return o


def main():
    out = {}
    for m in CFG["models"]:
        out[m] = stats(m)
        print(m, json.dumps(out[m]), flush=True)
    write_json(results_dir() / "e_stats.json", out)


if __name__ == "__main__":
    main()

"""How well the gradient estimate ranks the features (CPU; App. D "Step 1: ranking": "correlation 0.94 with the measured
effects").

Over the measured normative candidates of the band graph (both options' candidates, each turned off alone by run.py),
the estimate of the change of the margin against the measured change: Pearson and Spearman correlation and the share
with the same sign, per model and dataset and pooled over the datasets.
Input: outputs/07_levers/<run>/<model>/<dataset>[.part<k>of<n>].jsonl (graph.band.normative.{chosen, other}:
{estimate, effect}).
Output: results/gradient_estimate.json[model] = {dataset or "all": {n, pearson, spearman, same_sign}}.
Usage: python experiments/07_levers/estimate_check.py [--model qwen]
"""
import argparse
import json

import numpy as np
from scipy.stats import spearmanr

from normative_concepts.io import config, stage_dir, update_results

CFG = config("07_levers")


def stats(x):
    return {"n": len(x), "pearson": round(float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]), 3),
            "spearman": round(float(spearmanr(x[:, 0], x[:, 1])[0]), 3),
            "same_sign": round(float((np.sign(x[:, 0]) == np.sign(x[:, 1])).mean()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="only this model (default: every model with outputs)")
    a = ap.parse_args()
    for model in [a.model] if a.model else CFG["models"]:
        d = stage_dir("07_levers", model)
        res, every = {}, []
        for dataset in CFG["datasets"]:
            paths = sorted(d.glob(f"{dataset}.jsonl")) + sorted(d.glob(f"{dataset}.part*of*.jsonl"))
            paths = [p for p in paths if not p.name.endswith("_estimates.jsonl")]
            pairs = []
            for p in paths:
                for line in open(p):                         # streamed: the rows are large
                    g = json.loads(line)["graph"]["band"]["normative"]
                    pairs += [(c["estimate"], c["effect"]) for side in ("chosen", "other") for c in g[side]]
            if pairs:
                res[dataset] = stats(np.array(pairs))
                every += pairs
                print(model, dataset, res[dataset], flush=True)
        if every:
            res["all"] = stats(np.array(every))
            update_results("gradient_estimate", model, res)


if __name__ == "__main__":
    main()

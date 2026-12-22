"""Positions of every kept concept on the three axes built from the interpretation (CPU).

The axes are those of experiments/05_geometry/axis_definitions.json (two blind 40-concept ends per axis), built in each
model as in test_axes.py: the mean feature of the high end's examples minus that of the low end's, over the
features kept by the filter at the reading layer. A concept's position is the cosine between its feature and the
axis. Also: cosines between the three axes, and which concepts were examples (so that a figure can name concepts
that were not used to build the axis).
Output: results/<name>_axis_positions.json (default results/chosen_axis_positions.json) {model: {axes: [key], axis_cos: [[...]], ids, labels, categories,
pos: {id: [3 cosines]}, examples: {key: {low: [ids], high: [ids]}}}}.
Usage: python experiments/05_geometry/axis_positions.py [--axes axis_definitions.json] [--name chosen]
"""
import argparse
import json

import numpy as np

from normative_concepts import settings
from normative_concepts.features import Features
from normative_concepts.io import ROOT, results_dir, stage_dir, write_json

MODELS = ("qwen", "gemma", "olmo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axes", default="axis_definitions.json", help="path relative to experiments/05_geometry/")
    ap.add_argument("--name", default="chosen", help="output results/<name>_axis_positions.json")
    args = ap.parse_args()
    name = args.axes
    AXES = json.load(open(ROOT / "experiments" / "05_geometry" / name))["axes"]
    out = {}
    for m in MODELS:
        F = Features.load(m)
        U = F.unit(settings.read(m)["reading_layer"]).numpy().astype(np.float64)
        kept = set(json.load(open(stage_dir("04_validation", m) / "kept.json"))["kept"])
        rows = [k for k in F.first if F.ids[k] in kept]
        idx = {r: k for k, r in enumerate(F.ids)}
        dirs, examples = [], {}
        for a in AXES:
            ends = {}
            for side in ("low", "high"):
                feats = []
                for x in a["poles"][side]["examples"]:
                    k = F.first[F.groups[idx[x["id"]]]]
                    if k in set(rows) and k not in feats:
                        feats.append(k)
                ends[side] = feats
            d = U[ends["high"]].mean(0) - U[ends["low"]].mean(0)
            dirs.append(d / np.linalg.norm(d))
            examples[a["key"]] = {s: [F.ids[k] for k in v] for s, v in ends.items()}
        D = np.array(dirs)
        P = U[rows] @ D.T
        out[m] = {"axes": [a["key"] for a in AXES], "axis_cos": (D @ D.T).round(3).tolist(),
                  "ids": [F.ids[k] for k in rows], "labels": {F.ids[k]: F.label(k) for k in rows},
                  "categories": {F.ids[k]: F.categories[k] for k in rows},
                  "pos": {F.ids[k]: [round(float(v), 4) for v in P[i]] for i, k in enumerate(rows)},
                  "examples": examples}
        print(m, "axis cosines", (D @ D.T).round(2).tolist())
    write_json(results_dir() / f"{args.name}_axis_positions.json", out)


if __name__ == "__main__":
    main()

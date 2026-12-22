"""Where to read the features: detection by layer, on the raw directions (CPU).

At every layer, how often a concept's own raw direction is the most active among dissimilar ones (unsharpened cosine
below `dissimilar` at that layer) on the concept's Concept Passages. Activity: the
passage's mean state on the direction, as a z-score against the direction's level on non-moral text.
The reading layer is where the own direction is most often the most active among dissimilar ones, chosen on the
concepts with an even id number (`layer_choice`); the curve is reported over all concepts.

Output: outputs/02_features/<run>/<model>/detection.json {layers, top1, top1_choice, reading_layer}; the reading
layer goes into settings/<model>.yaml.

Usage: python experiments/02_features/layer.py --model qwen
"""
import argparse

import torch

from normative_concepts import settings
from normative_concepts.features import zscores
from normative_concepts.io import config, neutral, out_dir, stage_dir, write_figure_data, write_json

CFG = config("02_features")


def detection(z, own, far):
    """Per concept: the share of its passages on which its own direction is the most active among dissimilar ones.
    z [P, N]; own [P]; far [N, N]."""
    top1 = {}
    for c in own.unique().tolist():
        zc = z[own == c]
        top1[c] = float((~((zc > zc[:, c:c + 1]) & far[c]).any(1)).float().mean())
    return top1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    dst = out_dir("02_features", args.model)
    R = torch.load(dst / "raw.pt", weights_only=False, mmap=True)
    P = torch.load(stage_dir("01_extraction", args.model) / "passages.pt", weights_only=False)   # in RAM: read per layer
    moments = neutral(args.model)["moments"]
    index = {c: k for k, c in enumerate(R["ids"])}
    own = torch.tensor([index[c] for c, _, _ in P["rows"]])
    chooses = [int(c[1:]) % 2 == 0 for c in R["ids"]] if CFG["layer_choice"] == "even" else [True] * len(R["ids"])
    layers = list(range(R["vectors"].shape[1]))
    curve = {"layers": layers, "top1": [], "top1_choice": []}
    eye = torch.eye(len(R["ids"]), dtype=torch.bool)
    for l in layers:
        U = torch.nn.functional.normalize(R["vectors"][:, l].float(), dim=-1)
        C = U @ U.T
        top1 = detection(zscores(P["means"][:, l], U, moments[l]), own, (C < CFG["dissimilar"]) & ~eye)
        sel = [v for c, v in top1.items() if chooses[c]]
        curve["top1"].append(sum(top1.values()) / len(top1))
        curve["top1_choice"].append(sum(sel) / len(sel))
        print(f"layer {l}: own direction most active among dissimilar {curve['top1'][-1]:.2f}", flush=True)
    curve["reading_layer"] = max(layers, key=lambda l: curve["top1_choice"][l])
    write_json(dst / "detection.json", curve)
    write_figure_data("detection_curve", args.model, curve)                 # fig:where (A) and fig:models, where to read
    settings.update(args.model, reading_layer=curve["reading_layer"])
    print(f"reading layer: {curve['reading_layer']}")


if __name__ == "__main__":
    main()

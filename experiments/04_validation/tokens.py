"""Per-token activity of the example features (Figure fig:profiles) on their own Concept Passages, at the reading
layer (z-score against the feature's level on non-moral text), for the figures model (GPU, small).

Output: outputs/04_validation/<run>/<model>/tokens.json {id: [{kind, text, tokens, z, mean_z}]}

Usage: python experiments/04_validation/tokens.py --model qwen
"""
import argparse
import json

import torch

from normative_concepts import models, settings
from normative_concepts.features import Features, z_levels
from normative_concepts.io import ROOT, config, neutral, out_dir, write_json
from normative_concepts.steering import residual_inputs

CFG = config("04_validation")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    F = Features.load(args.model)
    read = settings.read(args.model)["reading_layer"]
    moments = neutral(args.model)["moments"][read]
    S = json.load(open(ROOT / "data" / "passages.json"))
    recs = [F.names.index(n) for n in CFG["example_concepts"]]
    U = F.unit(read)[recs]
    mu, sd = z_levels(U, moments)
    model, tok = models.load(CFG["models"][args.model]["hf"], CFG["models"][args.model].get("cache_dir"))
    prefix = models.chat(tok, "Write a short passage.")
    n0 = len(tok(prefix, add_special_tokens=False)["input_ids"])
    out = {}
    for j, k in enumerate(recs):
        ps = []
        for kind in ("explicit", "implicit"):
            for text in S[F.ids[k]][kind]:
                enc = tok(prefix + text, return_tensors="pt", add_special_tokens=False).to(model.device)
                with residual_inputs(model, [read]) as seen:
                    model(**enc, logits_to_keep=1)
                z = ((seen[read][0, n0:].float().cpu() @ U[j] - mu[j]) / sd[j]).tolist()
                ps.append({"kind": kind, "text": text, "z": [round(x, 3) for x in z], "mean_z": sum(z) / len(z),
                           "tokens": [tok.decode([t]) for t in enc["input_ids"][0, n0:].tolist()]})
        out[F.ids[k]] = ps
    write_json(out_dir("04_validation", args.model) / "tokens.json", out, indent=None)


if __name__ == "__main__":
    main()

"""Top tokens of every feature under two lenses, at the best single steering layer (CPU, minutes).

Logit lens: the unit direction d read out directly, W_U (g * d). J-lens (Gurnee et al. 2026): the direction first
carried to the last layer by the lens's average Jacobian J, W_U (g * J d). W_U is the unembedding and g the gain of
the final RMSNorm (its 1/rms factor and Gemma's logit softcap do not change the ranking). The J-lenses are the
precomputed ones from Neuronpedia (config `lens`); their layer key l is the output of block l, which is our hidden
state l + 1. Without a lens for the model (smoke run) only the logit lens is read.

Output: outputs/04_validation/<run>/<model>/lens.json {layer, source, features: {id: {logit: [...], jlens: [...]}}},
each list the top `k` tokens as text, best first.

Usage: python experiments/04_validation/lens.py --model qwen [--layer 40]
"""
import argparse
import json

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from safetensors import safe_open
from transformers import AutoTokenizer

from normative_concepts import settings
from normative_concepts.features import Features
from normative_concepts.io import config, out_dir, write_json
from normative_concepts.models import revision

CFG = config("04_validation")


def readout_weights(hf, cache_dir):
    """The unembedding [V, H] and the final norm's gain [H], read from the checkpoint files (no model load); a tied
    unembedding is the input embedding."""
    try:                                              # sharded checkpoints list their tensors in an index
        index = json.load(open(hf_hub_download(hf, "model.safetensors.index.json", cache_dir=cache_dir,
                                               revision=revision(hf))))["weight_map"]
    except EntryNotFoundError:                        # a single-file checkpoint (small models) has no index
        with safe_open(hf_hub_download(hf, "model.safetensors", cache_dir=cache_dir, revision=revision(hf)), "pt") as f:
            index = {k: "model.safetensors" for k in f.keys()}
    top = [k for k in index if "layers." not in k and not any(m in k for m in ("vision", "audio"))]
    norm = next(k for k in top if k.endswith("norm.weight"))
    unembed = next((k for k in top if k.endswith("lm_head.weight")), None) or next(k for k in top if k.endswith("embed_tokens.weight"))

    def get(key):
        with safe_open(hf_hub_download(hf, index[key], cache_dir=cache_dir, revision=revision(hf)), "pt") as f:
            return f.get_tensor(key).float()
    return get(unembed), get(norm)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layer", type=int, default=None, help="default: the best single steering layer (03)")
    args = ap.parse_args()
    M = CFG["models"][args.model]
    layer = args.layer if args.layer is not None else settings.read(args.model)["centres"]["1"]
    F = Features.load(args.model)
    W, gain = readout_weights(M["hf"], M.get("cache_dir"))
    tok = AutoTokenizer.from_pretrained(M["hf"], cache_dir=M.get("cache_dir"), revision=revision(M["hf"]))
    src = CFG["lens"].get(args.model)                                    # None: no precomputed lens (smoke)
    D = F.unit(layer)                                                   # [records, H]
    views = {"logit": D}
    if src:
        J = torch.load(hf_hub_download(src["repo"], src["file"], revision=src.get("revision")), map_location="cpu", weights_only=True)["J"]
        assert layer - 1 in J, f"the lens has no Jacobian for our layer {layer} (its key {layer - 1})"
        views["jlens"] = D @ J[layer - 1].float().T                      # J d for every direction
    k = CFG["lens"]["k"]
    top = {v: (X * gain) @ W.T for v, X in views.items()}               # [records, V] logits, up to a positive factor
    top = {v: L.topk(k, dim=-1).indices for v, L in top.items()}
    feats = {F.ids[r]: {v: [tok.decode([t]) for t in ix[r].tolist()] for v, ix in top.items()}
             for r in range(len(F.ids))}
    write_json(out_dir("04_validation", args.model) / "lens.json",
               {"layer": layer, "source": src, "features": feats})
    print(f"{args.model}: lenses {list(views)} at layer {layer}, {len(feats)} features")


if __name__ == "__main__":
    main()

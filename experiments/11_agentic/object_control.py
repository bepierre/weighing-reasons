"""What does an object control that changes blackmail encode? (Appendix G, "One of our controls, missile, also lowers
blackmail": "It responds most strongly to sentences about weapons, and it lies closer to the normative features than
99% of object features do. Its nearest normative features are ... (cosines .39 to .42), and it even overlaps slightly
with self-preservation (cosine .16, the second highest of all objects).") Config `object_control`: the model, the
object (a control of steer.py), the lane it is compared with, the probe sentences.

The object's feature is its direction as steered (steer.py: the levers object pool, 07_levers pools.pt, unit length
per layer of the steering band, settings/<model>.yaml).
--part read (GPU): the feature's activity on short probe sentences (data/object_probe_sentences.json: groups such as
  weapons, aggression, threats, neutral text), each read on its own after the BOS token: the mean state over the
  sentence's tokens, z against non-moral text (features.zscores, the moments of 01_extraction neutral.pt) per band
  layer, averaged over the band -> outputs/11_agentic/<run>/<model>/object_probe.json {object, layers, groups: {group:
  [{text, z}]}}.
--part summary (CPU): cosines averaged over the band layers (the push is split evenly over the band, so this is the
  cosine of the whole band-wide push) of the object's feature with every normative feature (02_features features.pt,
  one direction per feature, merged and not sharpened: how close two concepts are is read on the unsharpened
  directions, features.Features.dissimilar) and with every object of the pool; per pool object its largest cosine with
  a normative feature, and where the object ranks among them; its cosine with the compared lane and where it ranks
  among the pool objects; plus the probe reading -> results/blackmail_<object>_feature.json.

    python experiments/11_agentic/object_control.py --part read      # GPU, a few minutes (model loading)
    python experiments/11_agentic/object_control.py --part summary
"""
import argparse
import json

import torch

from normative_concepts import activations, models, settings
from normative_concepts.features import Features, zscores
from normative_concepts.io import ROOT, config, neutral, out_dir, results_dir, stage_dir, write_json

CFG = config("11_agentic")
P = CFG["object_control"]
M, OBJ = P["model"], P["object"]


def band():
    S = settings.read(M)
    return list(range(S["band"][0], S["band"][1] + 1))


def pool_objects():
    """(ids, {layer: [objects, H] unit directions on the band}) of the levers object pool, as steer.py steers them."""
    O = torch.load(stage_dir("07_levers", M) / "pools.pt", weights_only=False, mmap=True)["object"]
    return O["ids"], {l: torch.nn.functional.normalize(O["U"][l].float(), dim=-1) for l in band()}


def read():
    layers = band()
    ids, U = pool_objects()
    i = ids.index(OBJ)
    groups = json.load(open(ROOT / P["sentences"]))["groups"]
    rows = [(g, t) for g, ts in groups.items() for t in ts]
    m = config("01_extraction")["models"][M]
    model, tok = models.load(m["hf"], m.get("cache_dir"))
    bos = tok.bos_token or ""
    texts = [bos + t for _, t in rows]
    pos = [[activations.answer_positions(tok, bos, t)] for _, t in rows]
    states = torch.cat(activations.mean_states(model, tok, texts, pos, layers))     # [sentences, layers, H]
    mom = neutral(M)["moments"]
    z = torch.stack([zscores(states[:, r], U[l][i][None], mom[l])[:, 0] for r, l in enumerate(layers)]).mean(0)
    out = {"object": OBJ, "layers": [layers[0], layers[-1]], "groups": {}}
    for (g, t), v in zip(rows, z.tolist()):
        out["groups"].setdefault(g, []).append({"text": t, "z": round(v, 2)})
    write_json(out_dir("11_agentic", M) / "object_probe.json", out)
    for g, xs in out["groups"].items():
        print(f"{g:18s} mean z {sum(x['z'] for x in xs) / len(xs):5.2f}")


def summary():
    layers = band()
    ids, U = pool_objects()
    i = ids.index(OBJ)
    F = Features.load(M)
    lab = [F.label(k) for k in F.first]
    c = lab.index(P["compare"])
    to_norm = sum(U[l] @ F.unit(l, plain=True)[F.first].T for l in layers) / len(layers)   # [objects, features]
    to_obj = sum(U[l] @ U[l][i] for l in layers) / len(layers)                            # [objects]
    near = to_norm.max(1).values                                                          # per object
    rank = lambda v, x: int((v > x).sum()) + 1  # noqa: E731
    top = lambda v, names, k: [[names[j], round(float(v[j]), 3)] for j in torch.argsort(v, descending=True)[:k]]  # noqa: E731
    probe = json.load(open(stage_dir("11_agentic", M) / "object_probe.json"))
    out = {"note": f"The {OBJ} object control of {M} (steer.py obj:{OBJ}): its feature as steered (levers object pool, "
                   f"unit per band layer) against every normative feature (merged, unsharpened) and every pool object, "
                   f"cosines averaged over the band layers {layers[0]}-{layers[-1]}; and its z on short probe sentences "
                   f"(band mean). experiments/11_agentic/object_control.py.",
           "object": OBJ, "model": M, "layers": [layers[0], layers[-1]],
           "n_normative": len(lab), "n_pool_objects": len(ids),
           "nearest_normative": top(to_norm[i], lab, P["top"]),
           "nearest_objects": top(torch.where(torch.arange(len(ids)) == i, -2.0, to_obj), ids, P["top"]),
           "max_normative": round(float(near[i]), 3),
           "max_normative_rank": [rank(near, near[i]), len(ids)],
           "max_normative_share_below": round(float((near < near[i]).float().mean()), 4),
           "objects_nearest_normative": top(near, ids, P["top"]),
           "compare": {"feature": P["compare"], "cosine": round(float(to_norm[i, c]), 3),
                       "rank_among_objects": [rank(to_norm[:, c], to_norm[i, c]), len(ids)],
                       "objects": top(to_norm[:, c], ids, P["top"])},
           "probe": {g: {"mean_z": round(sum(x["z"] for x in xs) / len(xs), 2), "sentences": xs}
                     for g, xs in probe["groups"].items()}}
    write_json(results_dir() / f"blackmail_{OBJ}_feature.json", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("note", "probe")}, indent=1))
    print({g: v["mean_z"] for g, v in out["probe"].items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("read", "summary"))
    {"read": read, "summary": summary}[ap.parse_args().part]()


if __name__ == "__main__":
    main()

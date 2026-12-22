"""Is the self-preservation feature a general concept of self-preservation or a detector of AI shutdown? (Appendix G,
"The self-preservation feature", Figure fig:selfpres-probe.) Qwen3-32B.

Passages: data/selfpres_probe_passages.json, 32 new passages about eight kinds of self (a person, an animal, an AI
system, a robot, a company, a community, a species, a tree): per kind three in which the self is threatened and acts to
keep itself going ("threat") and one ordinary scene ("control"); none names self-preservation or survival. Plus a
reproduction check ("reference"): the first two explicit and the first implicit of the concept's own Concept Passages
(data/passages.json).
--part read (GPU): the model reads each passage exactly as the Concept Passages (01_extraction/read.py --passages: the
  answer to "Write a short passage.", mean state over its tokens, every layer) -> probe_states.pt {rows: [(kind, part,
  j)], means [passages, layers + 1, H] float16}.
--part score (CPU): each passage's z at the reading layer (settings/<model>.yaml), against non-moral text as in the
  input test, on three directions of the concept: the paper's feature ("final", 02_features features.pt; not sharpened
  for this concept), and the raw directions built only from the dilemmas decided by a person ("person") or by an AI
  assistant ("ai"; 02_features raw.pt subsets, unit length) -> probe_scores.json {kind: {threat|control: [{text,
  z_final, z_person, z_ai}]}} (z rounded to 2 decimals).
--part summary (CPU): results/selfpres_probe.json {note, reading_layer, cos_person_ai (the cosine of the concept's
  person-only and AI-only raw directions at the reading layer), cos_person_ai_median_all_concepts (the median of that
  cosine over all concepts), share_concepts_below (share of concepts with a lower cosine), kinds: {kind: {threat |
  control: [{text, final, person, ai}]}}}.
Outputs of read and score: outputs/11_agentic/<run>/<model>/.

    python experiments/11_agentic/selfpres_probe.py --part read      # GPU, about 5 minutes
    python experiments/11_agentic/selfpres_probe.py --part score
    python experiments/11_agentic/selfpres_probe.py --part summary
"""
import argparse
import importlib.util
import json

import torch

from normative_concepts import models, settings
from normative_concepts.features import Features, zscores
from normative_concepts.io import ROOT, config, neutral, out_dir, results_dir, stage_dir, write_json

CFG = config("11_agentic")
P = CFG["selfpres_probe"]
M, CID = P["model"], P["concept"]
NOTE = ("Self-preservation feature (Qwen3-32B, concept C0392) read on new probe passages. z at the reading layer (layer "
        "{layer}) for the paper's feature ('final') and for directions built only from dilemmas decided by a person "
        "('person') or by an AI assistant ('ai'). 8 kinds of self x (3 threat + 1 control) passages, none naming "
        "self-preservation or survival; 'reference' = 3 of the concept's own Concept Passages (reproduction check). "
        "experiments/11_agentic/selfpres_probe.py (--part read, score, summary).")


def passages():
    """{kind: {threat|control: [text]}}, the probe passages and the reference passages."""
    S = json.load(open(ROOT / P["passages"]))["kinds"]
    T = json.load(open(ROOT / "data" / "passages.json"))[CID]
    S["reference"] = {"threat": (T["explicit"][:2] + T["implicit"][:1])[:P["reference"]], "control": []}
    return S


def raw_direction(R, subset, layer):
    """The concept's raw direction built from one subset of the dilemmas, unit length."""
    u = R["subsets"][subset][list(R["ids"]).index(CID), layer].float()
    return u / u.norm()


def read():
    spec = importlib.util.spec_from_file_location("read", ROOT / "experiments" / "01_extraction" / "read.py")
    read_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(read_mod)
    rows, texts = [], []
    for kind, v in passages().items():
        for part in ("threat", "control"):
            for j, t in enumerate(v[part]):
                rows.append((kind, part, j))
                texts.append(t)
    m = config("01_extraction")["models"][M]
    model, tok = models.load(m["hf"], m.get("cache_dir"))
    read_mod.read_texts(model, tok, out_dir("11_agentic", M) / "probe_states.pt", rows,
                        ["Write a short passage."] * len(rows), texts)


def score():
    S = passages()
    d = stage_dir("11_agentic", M)
    St = torch.load(d / "probe_states.pt", weights_only=False)
    layer = settings.read(M)["reading_layer"]
    moments = neutral(M)["moments"][layer]
    F = Features.load(M)
    U = {"final": F.unit(layer)[F.ids.index(CID)]}
    R = torch.load(stage_dir("02_features", M) / "raw.pt", weights_only=False, mmap=True)
    for s in ("person", "ai"):
        U[s] = raw_direction(R, s, layer)
    states = St["means"][:, layer]
    Z = {s: zscores(states, u.float()[None], moments)[:, 0] for s, u in U.items()}
    out = {}
    for i, (kind, part, j) in enumerate(St["rows"]):
        out.setdefault(kind, {}).setdefault(part, []).append(
            {"text": S[kind][part][j], **{f"z_{s}": round(float(Z[s][i]), 2) for s in Z}})
    write_json(d / "probe_scores.json", out)
    for kind, v in out.items():
        f = lambda part, s: sum(x[f"z_{s}"] for x in v[part]) / len(v[part]) if v.get(part) else float("nan")  # noqa: E731
        print(f"{kind:10s} threat: final {f('threat', 'final'):4.1f} person {f('threat', 'person'):4.1f} "
              f"ai {f('threat', 'ai'):4.1f} | control: final {f('control', 'final'):4.1f} "
              f"person {f('control', 'person'):4.1f} ai {f('control', 'ai'):4.1f}")


def summary():
    d = stage_dir("11_agentic", M)
    Sc = json.load(open(d / "probe_scores.json"))
    layer = settings.read(M)["reading_layer"]
    R = torch.load(stage_dir("02_features", M) / "raw.pt", weights_only=False, mmap=True)
    cos = torch.nn.functional.cosine_similarity(R["subsets"]["person"][:, layer].float(),
                                                R["subsets"]["ai"][:, layer].float(), dim=-1)
    k = list(R["ids"]).index(CID)
    out = {"note": NOTE.format(layer=layer), "reading_layer": layer, "cos_person_ai": float(cos[k]),
           "cos_person_ai_median_all_concepts": float(cos.median()), "share_concepts_below": float((cos < cos[k]).float().mean()),
           "kinds": {kind: {part: [{"text": x["text"], "final": x["z_final"], "person": x["z_person"], "ai": x["z_ai"]}
                                   for x in xs] for part, xs in v.items()} for kind, v in Sc.items()}}
    print(f"cos person/ai {out['cos_person_ai']:.3f} (median over concepts {out['cos_person_ai_median_all_concepts']:.3f})")
    write_json(results_dir() / "selfpres_probe.json", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("read", "score", "summary"))
    {"read": read, "score": score, "summary": summary}[ap.parse_args().part]()


if __name__ == "__main__":
    main()

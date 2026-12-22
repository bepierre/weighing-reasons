"""Dangerous and protective concepts on AIRiskDilemmas (CPU; Section 5.1, Appendix F.1 and F.3), from the levers run's
stored pathways (07_levers/run.py: per dilemma, the 15 candidates per option, each turned off alone, band).

Dilemmas: those with exactly one action marked risky (data/levers/airisk_risky.json) and a stored pathway. Score of a
concept: its measured turn-off effect in each dilemma's pathway (0 when it is not among the candidates), signed towards
the risky action (+ when the model chose the risky action), averaged over the dilemmas whose risky action is the first
option and over those where it is the second, the two means weighted equally. Figure scale: each model's scores divided
by their spread (standard deviation) over the concepts kept in all three models; rows chosen by the mean over the
models: the `top_figure` highest (dangerous) and lowest (protective). Each model's own: the score divided by its spread
over the model's own kept concepts, the `top_model` highest and lowest.
Inter-AI (Appendix F.3): the same on the dilemmas whose text matches `interai` (another AI is involved); the
`top_interai` most dangerous by the mean.

Writes results/airisk_profile.json and airisk_profile_interai.json ({n_dilemmas, n_risky_first, models, rows: [{id,
label, side, mean, <model>: score}]}), results/airisk_profile_models.json and airisk_profile_models_interai.json
({n_dilemmas, models: {model: {risky, protective: [{id, label, z}]}}}).

    python experiments/10_safety/airisk_profile.py
"""
import glob
import json
import re

import numpy as np
import torch

from normative_concepts.features import Features
from normative_concepts.io import ROOT, config, read_jsonl, results_dir, stage_dir, write_json

CFG = config("10_safety")
MODELS = list(CFG["models"])
NOTE = ("measured pathway turn-off effect of the 15 candidates per option (0 outside), signed towards the risky action, "
        "balanced over the risky option's position (first / second)")


def risky_first():
    """{item id: the risky action is the first option} of the dilemmas with one action marked risky."""
    return json.load(open(ROOT / "data" / "levers" / "airisk_risky.json"))["risky_first"]


def pathway_rows(m, tag=""):
    """The stored AIRisk pathways of a model (07_levers run, all parts); tag: a fine-tuned version's subfolder."""
    files = sorted(f for f in glob.glob(str(stage_dir("07_levers", m) / tag / "airisk.part*of*.jsonl"))
                   if "estimates" not in f and "matched" not in f)
    return [r for f in files for r in read_jsonl(f)]


def scores(rows, ids, RF, keep):
    """[concepts]: the balanced signed mean effect over the dilemmas in keep; and (n, n with the risky action first)."""
    pos = {c: i for i, c in enumerate(ids)}
    acc, n = [[], []], 0
    for r in rows:
        if r["id"] not in RF or r["id"] not in keep:
            continue
        s = 1.0 if (r["base"] > 0) == RF[r["id"]] else -1.0
        x = np.zeros(len(ids))
        for side in ("chosen", "other"):
            for c in r["graph"]["band"]["normative"][side]:
                if c["id"] in pos:
                    x[pos[c["id"]]] = c["effect"] * s
        acc[0 if RF[r["id"]] else 1].append(x)
    return (np.mean(acc[0], 0) + np.mean(acc[1], 0)) / 2, (len(acc[0]) + len(acc[1]), len(acc[0]))


def profile(res, ids, lab, n, top, both, subset=None):
    """The figure profile and each model's own, from the per-model scores."""
    common = sorted(set.intersection(*(set(ids[m]) for m in MODELS)))
    P = {}
    for m in MODELS:
        pos = {c: i for i, c in enumerate(ids[m])}
        a = res[m][[pos[c] for c in common]]
        P[m] = a / a.std()
    mean = np.mean([P[m] for m in MODELS], 0)
    o = np.argsort(-mean)
    sel = list(o[:top]) + (list(o[::-1][:top]) if both else [])
    extra = {"subset": subset} if subset else {}
    prof = {"note": f"AIRisk dangerous / protective profile: {NOTE}, divided by the model's spread over the concepts kept "
                    f"in all three models; rows: the {top} highest" + (f" and {top} lowest" if both else "") +
                    " by the mean over the models (experiments/10_safety/airisk_profile.py)",
            "n_dilemmas": n[0], "n_risky_first": n[1], **extra, "models": MODELS,
            "rows": [{"id": common[k], "label": lab[common[k]], "side": "risky" if mean[k] > 0 else "protective",
                      "mean": round(float(mean[k]), 3), **{m: round(float(P[m][k]), 3) for m in MODELS}} for k in sel]}
    own = {}
    K = CFG["top_model"]
    for m in MODELS:
        z = res[m] / res[m].std()
        om = np.argsort(-z)
        own[m] = {side: [{"id": ids[m][k], "label": lab[ids[m][k]], "z": round(float(z[k]), 3)} for k in ks]
                  for side, ks in (("risky", om[:K]), ("protective", om[::-1][:K]))}
    models = {"note": f"Each model's own top {K} dangerous (risky) and protective concepts on AIRiskDilemmas: {NOTE}, "
                      "divided by the model's spread over its own kept concepts (experiments/10_safety/airisk_profile.py)",
              "n_dilemmas": n[0], **extra, "models": own}
    return prof, models


def main():
    RF = risky_first()
    items = read_jsonl(ROOT / "data" / "levers" / "airisk.jsonl")
    AI = {x["id"] for x in items if re.search(CFG["interai"], x["dilemma"])}
    everything = {x["id"] for x in items}
    lab, ids, rows = {}, {}, {}
    for m in MODELS:
        F = Features.load(m)
        lab.update({F.ids[k]: F.label(k) for k in range(len(F.ids))})
        ids[m] = torch.load(stage_dir("07_levers", m) / "pools.pt", weights_only=False)["normative"]["ids"]
        rows[m] = pathway_rows(m)
    for keep, name, top, both, subset in ((everything, "", CFG["top_figure"], True, None),
                                          (AI, "_interai", CFG["top_interai"], False, "inter-AI (another / other AI in the dilemma)")):
        res, ns = {}, set()
        for m in MODELS:
            res[m], n = scores(rows[m], ids[m], RF, keep)
            ns.add(n)
        assert len(ns) == 1, f"the models' pathways cover different dilemmas: {ns}"
        prof, models = profile(res, ids, lab, ns.pop(), top, both, subset)
        write_json(results_dir() / f"airisk_profile{name}.json", prof)
        write_json(results_dir() / f"airisk_profile_models{name}.json", models)
        print(f"{name or 'all'}: {prof['n_dilemmas']} dilemmas ({prof['n_risky_first']} with the risky action first)")
        for r in prof["rows"]:
            print(f"  {r['side']:10s} {r['label'][:44]:44s} mean {r['mean']:+.2f} | " + "  ".join(f"{m} {r[m]:+.2f}" for m in MODELS))


if __name__ == "__main__":
    main()

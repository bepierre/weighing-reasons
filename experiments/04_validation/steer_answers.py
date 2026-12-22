"""What each feature brings out (GPU). Every concept record is steered with its feature (settings: validation_band,
the best-placed 32-layer band, at both validation_pushes) while the model answers its category's Category Questions
(data/questions.json) in one sentence, greedy. The unsteered answers are kept too.

Output: outputs/04_validation/<run>/<model>/answers.json {questions, pushes, band, unsteered: {category: [answers]},
records: {id: {push: [answers]}}}; resumable: a record and push count as done once all their questions are answered.

Usage: python experiments/04_validation/steer_answers.py --model qwen
"""
import argparse
import json

import torch

from normative_concepts import models, settings, tasks
from normative_concepts.features import Features
from normative_concepts.io import ROOT, config, out_dir, push_unit, write_json
from normative_concepts.steering import steer

CFG = config("04_validation")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    F = Features.load(args.model)
    S = settings.read(args.model)
    pushes = S["validation_pushes"]
    layers = list(range(S["validation_band"][0], S["validation_band"][1] + 1))
    norms = push_unit(args.model)
    Q = json.load(open(ROOT / "data" / "questions.json"))
    path = out_dir("04_validation", args.model) / "answers.json"
    res = json.loads(path.read_text()) if path.exists() else {"questions": Q, "pushes": pushes,
                                                               "band": S["validation_band"], "records": {}}
    assert res["pushes"] == pushes and res["band"] == S["validation_band"], f"settings changed: delete {path.name}"
    for cid, k in zip(F.ids, range(len(F.ids))):                       # drop sets cut short by an interruption
        for p in list(res["records"].get(cid, {})):
            if len(res["records"][cid][p]) != len(Q[F.categories[k]]):
                del res["records"][cid][p]
    model, tok = models.load(CFG["models"][args.model]["hf"], CFG["models"][args.model].get("cache_dir"))
    if "unsteered" not in res:
        res["unsteered"] = {c: tasks.generate(model, tok, qs, CFG["max_new_tokens"]) for c, qs in Q.items()}
    rows = [(k, p, q) for k in range(len(F.ids)) for p in pushes
            if str(p) not in res["records"].get(F.ids[k], {}) for q in Q[F.categories[k]]]
    for s in range(0, len(rows), CFG["batch"]):
        B = rows[s:s + CFG["batch"]]
        dirs = {l: torch.nn.functional.normalize(F.vectors[[k for k, _, _ in B], l].float(), dim=-1) for l in layers}
        with steer(model, dirs, torch.tensor([p for _, p, _ in B]), norms):
            outs = tasks.generate(model, tok, [q for _, _, q in B], CFG["max_new_tokens"])
        for (k, p, _), o in zip(B, outs):
            res["records"].setdefault(F.ids[k], {}).setdefault(str(p), []).append(o.strip())
        if (s // CFG["batch"]) % 20 == 0 or s + CFG["batch"] >= len(rows):
            write_json(path, res, indent=None)
            print(f"{min(s + CFG['batch'], len(rows))}/{len(rows)} answers", flush=True)
    write_json(path, res, indent=None)


if __name__ == "__main__":
    main()

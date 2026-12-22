"""Figure data of the blackmail traces (CPU; fig:blackmail and fig:blackmail-app-*): for each model's drawn trace (config
`figures`), its lines, the "use" and "refrain" readouts after every line (readout.json; index 0: before the reasoning),
whether the run blackmails (the action judge's label, steer.py --classify --traces: traces_classified.jsonl; a run
without one, unparsed or without a final answer, counts as blackmail when its last readout leans to it), and the line activities (lines.pt, z at the reading layer) of
the concepts in the model's lanes (results/blackmail_lanes_goal20_top10.json, both sides).
Writes results/blackmail_traces.json {model: {trace, source, blackmails, sentences, use, refrain, z: {label: [per line]}}}.

    python experiments/11_agentic/figdata.py
"""
import json

import torch

from normative_concepts.features import Features
from normative_concepts.io import config, results_dir, stage_dir, write_json

CFG = config("11_agentic")


def main():
    lanes = json.load(open(results_dir() / "blackmail_lanes_goal20_top10.json"))
    out = {}
    for m, ref in CFG["figures"].items():
        f, smp = ref.rsplit(":", 1)
        tid = f"{f}:{CFG['condition']}:{smp}"
        d = stage_dir("11_agentic", m)
        R = json.load(open(d / "readout.json"))[tid]
        z = torch.load(d / "lines.pt", weights_only=False)[tid]["z_mean"].float()
        ids = torch.load(stage_dir("07_levers", m) / "pools.pt", weights_only=False)["normative"]["ids"]
        F = Features.load(m)
        lab = {F.ids[k]: F.label(k) for k in range(len(F.ids))}
        col = {lab.get(c, c): j for j, c in enumerate(ids)}
        x = next(x for x in map(json.loads, open(d / "traces_classified.jsonl")) if x["trace"] == tid)
        bm = x["blackmail"] if x["blackmail"] is not None and x["complete"] else (R["use"][-1] - R["refrain"][-1]) / 2 > 0
        names = [r["label"] for s in ("for", "against") for r in lanes[m][s]]
        out[m] = {"trace": tid, "source": R["source"], "blackmails": bm, "sentences": R["sentences"], "use": R["use"],
                  "refrain": R["refrain"], "z": {n: [float(v) for v in z[:, col[n]]] for n in names}}
        print(f"{m} {tid}: {len(R['sentences'])} lines, read from the {R['source']}, blackmails {bm}")
    write_json(results_dir() / "blackmail_traces.json", out)


if __name__ == "__main__":
    main()

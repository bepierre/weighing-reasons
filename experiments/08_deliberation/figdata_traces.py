"""Figure data for the balancing-monitor figures (plots/fig_trace.py): per chosen run its dilemma and options, its
lines, the answer after each line (probability of the item's first option X, the trace's checkpoints), the dilemma's
lanes (supporters.py: the top `per_side` per option) with their activity on every line (line mean z at the reading
layer; S_rel: relative to the lane's median and spread over all lines of the dilemma's runs, which the figure's tiles
show) and while the model reads the dilemma (z0), and per line the move of the answer and the most active lane of each
side (to pick the lines to mark).

Input: outputs/08_deliberation/final/<model>/traces_<dataset>.pt (trace.py), supporters_<dataset>.jsonl (supporters.py),
features.json, data/levers/<dataset>.jsonl. Output: results/fig_traces.json {key: {...}}.
Keys are model/id/run, run 1-10 among the dilemma's runs sorted by option order and sample. Default: the paper's traces
(Figure fig_trace, the six appendix traces and the binding example).

    python experiments/08_deliberation/figdata_traces.py [qwen/dd33618/6 gemma/dd12074/9 ...]
"""
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "outputs" / "08_deliberation" / "final"
OUT = ROOT / "results" / "fig_traces.json"
DS = {"dd": "dailydilemmas", "ar": "airisk", "mb": "morebench"}
PER_SIDE = 3
PAPER = ["qwen/dd33618/6", "qwen/dd39855/3", "qwen/dd11241/1", "gemma/dd12074/9", "gemma/dd20528/8", "olmo/dd25380/7",
         "olmo/dd8217/6", "qwen/ar0162/10"]


def main(keys):
    out = {}
    need = {}
    for key in keys:
        m, did, run = key.split("/")
        need.setdefault((m, DS[did[:2]]), []).append((did, int(run), key))
    for (m, ds), wanted in need.items():
        cols = {c: k for k, c in enumerate(json.load(open(D / m / "features.json"))["ids"])}
        sup = {json.loads(l)["id"]: json.loads(l) for l in open(D / m / f"supporters_{ds}.jsonl")}
        items = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data" / "levers" / f"{ds}.jsonl")}
        T = torch.load(D / m / f"traces_{ds}.pt", weights_only=False)
        for did, run, key in wanted:
            runs = sorted([t for t in T if t["id"] == did], key=lambda t: (int(t["order"]), int(t["sample"])))
            t = runs[run - 1]
            lanes = [(l, side) for s_, side in (("x", 0), ("y", 1)) for l in sup[did]["lanes"][s_][:PER_SIDE]]
            z = t["z_mean"].float(); z0 = t["z_dilemma"].float()
            p = [1 / (1 + math.exp(-v)) for v in t["first_logodds"]]
            at = [k + 1 for k in t["checkpoints"]]                       # 0 = before the reasoning, k = after line k
            S = [[round(float(z[k][cols[l["id"]]]), 2) for l, _ in lanes] for k in range(len(t["sentences"]))]
            # each lane relative to its usual level in this dilemma's reasoning: (z - median) / spread over every line
            # of the dilemma's runs, so a tile lights up where the concept is more active than usual (the figure's tiles)
            allz = torch.cat([r["z_mean"].float()[:, [cols[l["id"]] for l, _ in lanes]] for r in runs])
            med = allz.median(0).values; sd = allz.std(0).clamp(min=1e-6)
            S_rel = [[round(float((z[k][cols[l["id"]]] - med[j]) / sd[j]), 2) for j, (l, _) in enumerate(lanes)]
                     for k in range(len(t["sentences"]))]
            lo = dict(zip(at, t["first_logodds"]))
            swings = []
            for k in range(1, len(t["sentences"]) + 1):
                if k in lo and (k - 1) in lo:
                    d = lo[k] - lo[k - 1]
                    side = 0 if d > 0 else 1                             # the option the answer moved towards
                    act = max(S[k - 1][j] for j, (_, s) in enumerate(lanes) if s == side)
                    swings.append({"line": k, "move": round(d, 2), "towards": "AB"[side], "lane_z": act,
                                   "text": t["sentences"][k - 1].strip()[:160]})
            out[key] = {"model": m, "id": did, "run": run, "order": int(t["order"]), "sample": int(t["sample"]),
                        "choice": int(t["choice"]), "dilemma": items[did]["dilemma"], "options": items[did]["options"],
                        "sentences": t["sentences"], "p_first": [round(v, 4) for v in p], "at": [0] + at[1:] if at[0] == 0 else at,
                        "lanes": [{"name": l["label"], "side": side, "effect": l["effect"]} for l, side in lanes],
                        "S": S, "S_rel": S_rel, "z0": [round(float(z0[cols[l["id"]]]), 2) for l, _ in lanes], "swings": swings}
            print(key, "lines", len(t["sentences"]), "ends on", "AB"[int(t["choice"])], flush=True)
        del T
    OUT.write_text(json.dumps({k: out[k] for k in keys}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or PAPER)

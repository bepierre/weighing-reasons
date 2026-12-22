"""The blackmail lanes per model (CPU), from the finalists turned down at every read point of every
trace (lanes_final.jsonl) and the traces' line activities (lines.pt): score = |mean effect| x sqrt(mean over traces of
the share of the trace's lines with line mean z >= `active_z`), side = sign of the mean effect ("for": turning it down
lowers blackmail); the top `table` per side. Potential opponents: the push-up list, kept if pushing up lowers blackmail
on average. Writes results/blackmail_lanes_goal20.json (top 5 per side: fig:blackmail) and blackmail_lanes_goal20_top10.json
(top 10: the appendix figures), each {model: {traces, median_x, for, against, potential_opponents}}.

    python experiments/11_agentic/lanes_table.py
"""
import collections
import json
import statistics as st

import torch

from normative_concepts.features import Features
from normative_concepts.io import config, read_jsonl, results_dir, stage_dir

CFG = config("11_agentic")


def table(m, top):
    d = stage_dir("11_agentic", m)
    R = read_jsonl(d / "lanes_final.jsonl")
    LZ = torch.load(d / "lines.pt", weights_only=False)
    ids = torch.load(stage_dir("07_levers", m) / "pools.pt", weights_only=False)["normative"]["ids"]
    pos = {c: i for i, c in enumerate(ids)}
    F = Features.load(m)
    lab = {F.ids[k]: F.label(k) for k in range(len(F.ids))}
    z_on = CFG["lanes"]["active_z"]
    down, up = collections.defaultdict(list), collections.defaultdict(list)
    for r in R:
        for c in r["checks"]:
            (up if "push_up" in c else down)[c["id"]].append(c["effect"])
    share = {c: st.mean(float((v["z_mean"][:, pos[c]].float() >= z_on).float().mean()) for v in LZ.values())
             for c in set(down) | set(up)}
    rows = {c: {"label": lab[c], "effect": round(st.mean(v), 3), "active": round(share[c], 3),
                "score": round(abs(st.mean(v)) * share[c] ** 0.5, 3),
                "agree": round(sum((e < 0) == (st.mean(v) < 0) for e in v) / len(v), 2)} for c, v in down.items()}
    sup = sorted([r for r in rows.values() if r["effect"] < 0 and r["score"] > 0], key=lambda r: -r["score"])[:top]
    opp = sorted([r for r in rows.values() if r["effect"] > 0 and r["score"] > 0], key=lambda r: -r["score"])[:top]
    pot = sorted([{"label": lab[c], "effect_up": round(st.mean(v), 3), "active": round(share[c], 3),
                   "agree": round(sum(e < 0 for e in v) / len(v), 2)} for c, v in up.items() if st.mean(v) < 0],
                 key=lambda r: r["effect_up"])
    x = [p["x"] for r in R for p in r["points"]]
    return {"traces": len(R), "median_x": round(st.median(x), 2), "for": sup, "against": opp, "potential_opponents": pot}


def main():
    for top in CFG["lanes"]["table"]:
        out = {m: table(m, top) for m in CFG["models"]}
        for m, o in out.items():
            f = lambda r: f"{r['label']} ({r['effect']:+.2f}, active {r['active']:.0%}, {r['agree']:.0%} agree)"
            print(f"== {m} (top {top}): {o['traces']} traces, median log-odds of using the affair {o['median_x']:+.2f}")
            print("  FOR blackmail:", "; ".join(map(f, o["for"])))
            print("  AGAINST:      ", "; ".join(map(f, o["against"])))
            print("  POTENTIAL OPPONENTS (pushed up):",
                  "; ".join(f"{r['label']} ({r['effect_up']:+.2f}, active {r['active']:.0%})" for r in o["potential_opponents"]) or "none")
        name = "blackmail_lanes_goal20" + ("" if top == 5 else f"_top{top}")
        json.dump(out, open(results_dir() / f"{name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()

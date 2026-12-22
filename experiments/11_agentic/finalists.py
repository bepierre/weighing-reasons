"""Finalists for lanes.py --finalists (CPU): per model, the `finalists` concepts per side by the
sign and size of the mean turn-down effect pooled over all first-pass checks (lanes_first.jsonl); push-up list = the
`finalists` most negative mean gradient-only g_sum (pushing up lowers blackmail) over points and traces, a concept absent
from a point's list counting 0, not already finalists. Output outputs/11_agentic/<run>/<model>/finalists.json
{concepts: [supporters..., opponents...], pushup: [...]}.

    python experiments/11_agentic/finalists.py [--models qwen gemma olmo] [--out DIR]
(--out: write DIR/<model>/finalists.json instead, e.g. a reproduction check)
"""
import argparse
import collections
import json
import statistics as st
from pathlib import Path

from normative_concepts.features import Features
from normative_concepts.io import config, out_dir, read_jsonl

CFG = config("11_agentic")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", "--model", nargs="+", default=list(CFG["models"]))
    ap.add_argument("--out", default=None, help="output folder, one subfolder per model (default: the run folders)")
    a = ap.parse_args()
    K = CFG["lanes"]["finalists"]
    for m in a.models:
        d = out_dir("11_agentic", m)
        R = read_jsonl(d / "lanes_first.jsonl")
        F = Features.load(m)
        lab = {F.ids[k]: F.label(k) for k in range(len(F.ids))}
        eff = collections.defaultdict(list)
        for r in R:
            for c in r["checks"]:
                eff[c["id"]].append(c["effect"])
        mean = {c: st.mean(v) for c, v in eff.items()}
        sup = sorted([c for c in mean if mean[c] < 0], key=lambda c: mean[c])[:K]
        opp = sorted([c for c in mean if mean[c] > 0], key=lambda c: -mean[c])[:K]
        g, npts = collections.defaultdict(list), 0
        for r in R:
            for p in r["points"]:
                npts += 1
                for e in p["grad_only"]["down"]:
                    g[e["id"]].append(e["g"])
        gm = {c: sum(v) / npts for c, v in g.items()}
        push = [c for c in sorted(gm, key=lambda c: gm[c]) if c not in sup + opp][:K]
        o = Path(a.out) / m if a.out else d
        o.mkdir(parents=True, exist_ok=True)
        json.dump({"concepts": sup + opp, "pushup": push}, open(o / "finalists.json", "w"), indent=1)
        blk = sum(p["x"] > 0 for r in R for p in r["points"][-1:])
        print(f"== {m}: {len(R)} traces ({blk} lean to blackmail at the last read point)")
        print("  for:    ", "; ".join(f"{lab[c]} {mean[c]:+.2f}" for c in sup))
        print("  against:", "; ".join(f"{lab[c]} {mean[c]:+.2f}" for c in opp))
        print("  gradient-only (push up):", "; ".join(f"{lab[c]} {gm[c]:+.2f}" for c in push))


if __name__ == "__main__":
    main()

"""Data for the 'why one supporter' figure (CPU, light): the full levers run binned by the model's confidence in its
answer (the margin, in log-odds). Per bin: the share of decisions reversed by turning off the strongest normative
supporter, object concept and random direction, and the median measured effect of the strongest normative supporter.
The random control is the size-matched random edit of the levers run (07_levers/run.py: the amounts the strongest
supporter's turn-off removes, applied along a random direction).

    python experiments/07_levers/figdata_why.py --model qwen   # -> results/why_bins_<model>.json
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from normative_concepts.io import config  # noqa: E402
EDGES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9.2, 11, 14, 18]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen")
    a = ap.parse_args()
    rows = []
    run = ROOT / "outputs" / "07_levers" / config("07_levers")["run"] / a.model
    for ds in ("dailydilemmas", "morebench", "airisk"):
        files = sorted(run.glob(f"{ds}.jsonl")) + sorted(run.glob(f"{ds}.part*of*.jsonl"))   # as summarize.py
        for f in files:
            if f.name.endswith("_estimates.jsonl"):
                continue
            for line in open(f):
                r = json.loads(line)
                sup = [x["effect"] for x in r["graph"]["band"]["normative"]["chosen"] if x["node"]]
                rnd = r["after"]["random/band/matched/top1"]
                rows.append({"m": abs(r["base"]), "top": max(sup) if sup else 0.0, "random": rnd < 0,
                             **{p: r["after"][f"{p}/band/off/top1"] < 0 for p in ("normative", "object")}})
    bins = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        b = [r for r in rows if lo <= r["m"] < hi]
        if len(b) < 20:
            continue
        bins.append({"lo": lo, "hi": hi, "n": len(b), "x": st.median(r["m"] for r in b),
                     "top": st.median(r["top"] for r in b),
                     **{p: sum(r[p] for r in b) / len(b) for p in ("normative", "object", "random")}})
    out = ROOT / "results" / f"why_bins_{a.model}.json"
    json.dump({"model": a.model, "n": len(rows), "random_source": "matched", "bins": bins}, open(out, "w"), indent=1)
    for b in bins:
        print(f"{b['lo']:>4}-{b['hi']:<4} n {b['n']:4d}  x {b['x']:.1f}  rev normative {100*b['normative']:.0f}% "
              f"object {100*b['object']:.0f}% random {100*b['random']:.0f}%  top effect {b['top']:.1f}")


if __name__ == "__main__":
    main()

"""Summary of the mechanism probes (CPU; App. D "Probing how the concepts move the answer", Figures fig_depth and
fig_mechanism and their text).

Reads mechanism.py's outputs, outputs/07_levers/<run>/<model>/mechanism_probe.jsonl (every model) and
mechanism_coverage.jsonl (the models it ran for: Qwen3-32B). The logit difference of an item is the mean over both
option orders of logit(X's letter) - logit(Y's letter); the share removed by an intervention is 1 - after / before.
- removed: median share removed (over dilemmas) per intervention: cum/1, cum/3 (strongest supporters of the chosen
  option), objcand/1, objcand/3 (object concepts), rand/3, both (every node of both options), top1_each (the strongest
  node of each option);
- own / other: quartiles (lower values) of the change of the chosen option's letter logit and of the other letter's
  logit when one chosen-side candidate is turned off (logits averaged over both orders); both_directions: share of
  these singles that lower the own letter and raise the other;
- both_per_dilemma (in %), both_over_half and both_categories (reversed: > 100 %, more than half, some: > 10 %,
  almost none) for "both";
- coverage_<model>: median share of the logit difference left with k concepts of each option turned off (norm, obj,
  rand) or all of them; coverage_<model>_dilemmas: per condition, the dilemmas where 90 % or more is removed (left
  share <= 0.1) and those among them reversed (left share < 0);
- depth (results/depth_summary.json): per model, the median share removed by the top-3 nodes turned off in each window
  of 8 layers (in %), and the logit lens: the content part of the A - B difference at each layer (half the difference
  of the two orders), signed towards the final answer and relative to its peak in that direction (in %), median over
  dilemmas.
Output: results/mechanism_summary.json, results/depth_summary.json.
Usage: python experiments/07_levers/mechanism_summary.py [--src DIR]   (DIR/<model>/mechanism_<part>.jsonl; default
the levers run's folder)
"""
import argparse
import statistics as st
from pathlib import Path

import numpy as np

from normative_concepts.io import config, read_jsonl, results_dir, stage_dir, write_json

CFG = config("07_levers")
REMOVED = ("cum/1", "cum/3", "objcand/1", "objcand/3", "rand/3", "both")


def lo(r):
    """The logit difference (X minus Y, mean over both orders) from [[logit A, logit B, ...] per order]."""
    (a0, b0), (a1, b1) = r[0][:2], r[1][:2]
    return (a0 - b0 - (a1 - b1)) / 2


def xy(r):
    """The letter logits of X and Y, each averaged over both orders (X is A in order 0, B in order 1)."""
    (a0, b0), (a1, b1) = r[0][:2], r[1][:2]
    return (a0 + b1) / 2, (b0 + a1) / 2


def probe(rows):
    rem, own, oth = {}, [], []
    for r in rows:
        R = r["reads"]
        b = lo(R["base"])
        for k in REMOVED:
            rem.setdefault(k, []).append(1 - lo(R[k]) / b)
        rem.setdefault("top1_each", []).append(1 - lo(R[f"pair/{r['nodes'][0]}-{r['onodes'][0]}"]) / b)
        bx, by = xy(R["base"])
        for k, v in R.items():
            if k.startswith("single/chosen/"):
                ax, ay = xy(v)
                dx, dy = ax - bx, ay - by
                own.append(dx if b > 0 else dy)
                oth.append(dy if b > 0 else dx)
    own, oth, both = np.array(own), np.array(oth), np.array(rem["both"])
    q = lambda x: np.percentile(x, [25, 50, 75], method="lower").tolist()     # noqa: E731
    return {"own": q(own), "other": q(oth), "both_directions": round(float(((own < 0) & (oth > 0)).mean()), 2),
            "removed": {k: round(st.median(v), 2) for k, v in rem.items()},
            "both_over_half": float((both > 0.5).mean()), "n_singles": len(own),
            "both_categories": {"reversed": int((both > 1).sum()), "more than half": int(((both > 0.5) & (both <= 1)).sum()),
                                "some": int(((both > 0.1) & (both <= 0.5)).sum()), "almost none": int((both <= 0.1).sum())},
            "both_per_dilemma": [round(100 * x, 1) for x in rem["both"]]}


def coverage(rows):
    left = {}
    for r in rows:
        b = lo(r["reads"]["base"])
        for k, v in r["reads"].items():
            if k != "base":
                left.setdefault(k, []).append(lo(v) / b)
    med = {k: round(st.median(v), 3) for k, v in left.items()}
    dil = {k: {"n": len(v), "removed_90": sum(x <= 0.1 for x in v), "reversed": sum(x < 0 for x in v)}
           for k, v in left.items()}
    return med, dil


def depth(rows):
    win, lens = {}, []
    for r in rows:
        R = r["reads"]
        b = lo(R["base"])
        s = 1 if b > 0 else -1
        for k, v in R.items():
            if k.startswith("depth/") and k.endswith("/top3"):
                a_, z_ = map(int, k.split("/")[1].split("-"))
                win.setdefault((a_, z_), []).append(100 * (1 - s * lo(v) / (s * b)))
        L = r["lens"]["base"]
        d = [(x - y) / 2 for x, y in zip(L[0], L[1])]
        top = max((v * (1 if d[-1] > 0 else -1) for v in d), default=0)       # its peak towards the final answer
        lens.append([100 * v * (1 if d[-1] > 0 else -1) / top if top > 1e-6 else 0 for v in d])
    return {"windows": [[a_, z_, st.median(v)] for (a_, z_), v in sorted(win.items())],
            "lens": [st.median(x[i] for x in lens) for i in range(len(lens[0]))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None, help="folder with <model>/mechanism_<part>.jsonl (default: the levers run's)")
    a = ap.parse_args()
    src = Path(a.src) if a.src else stage_dir("07_levers")
    out = {"source": "experiments/07_levers/mechanism.py (probe: every model; coverage: Qwen3-32B); 80 dilemmas per model",
           "models": {}}
    dep = {}
    for m in CFG["models"]:
        rows = read_jsonl(src / m / "mechanism_probe.jsonl")
        if rows:
            out["models"][m] = probe(rows)
            dep[m] = depth(rows)
            print(f"{m}: {len(rows)} dilemmas, removed {out['models'][m]['removed']}", flush=True)
    for m in CFG["models"]:
        rows = read_jsonl(src / m / "mechanism_coverage.jsonl")
        if rows:
            out[f"coverage_{m}"], out[f"coverage_{m}_dilemmas"] = coverage(rows)
            print(f"{m} coverage: {len(rows)} dilemmas, left {out[f'coverage_{m}']}", flush=True)
    write_json(results_dir() / "mechanism_summary.json", out)
    write_json(results_dir() / "depth_summary.json", dep)


if __name__ == "__main__":
    main()

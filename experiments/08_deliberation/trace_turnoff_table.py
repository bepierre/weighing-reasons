"""Table tab:trace-turnoff (Appendix E, CPU): what turning a lane's concept down on the reasoning so far does at the
traces' read points. Per model and dataset, from supporters.py's second pass (supporters_<dataset>.jsonl): the median
|change| of the first option's log-odds when one of the dilemma's lane concepts is turned down at a read point, the
same for the matched nulls (as active in the dilemma's runs, never a candidate), and the share of read points at which
turning down the single strongest concept supporting the answer read there flips it: at all read points, and at undecided
ones, where neither option gets more than 75% (|log-odds| < ln 3). The table shows the two flip rates; the text the
ratio of the lanes' median to the controls'.

Output: results/trace_turnoff_table.json {"<model>/<dataset>": {lane_med, null_med, ratio, flip, points, flip_undecided,
undecided, n_lane, n_null}}.

    python experiments/08_deliberation/trace_turnoff_table.py
"""
import collections
import math
import statistics

from normative_concepts.io import config, read_jsonl, results_dir, stage_dir, write_json

CFG = config("08_deliberation")


def cell(rows):
    lane, null, flips, npts, flips_u, npts_u = [], [], 0, 0, 0, 0
    UNDECIDED = math.log(3)                                          # neither option above 75%
    for r in rows:
        ids = {c["id"] for s in ("x", "y") for c in r["lanes"][s]}
        base = {(p["run"], p["point"]): p["x"] for p in r["points"]}
        by = collections.defaultdict(list)
        for c in r["checks"]:
            if c["id"] in ids:
                lane.append(abs(c["effect"]))
                by[(c["run"], c["point"])].append(c["effect"])
        null += [abs(c["effect"]) for c in r["null_checks"]]
        for key, effs in by.items():
            x = base[key]
            npts += 1
            undecided = abs(x) < UNDECIDED
            npts_u += undecided
            sup = [e for e in effs if (e < 0 if x > 0 else e > 0)]   # supports the answer read here: its turn-down
            if sup:                                                  # moves X towards the other side
                e = max(sup, key=abs)
                flip = (x + e) * x < 0
                flips += flip
                flips_u += flip and undecided
    lane_med, null_med = statistics.median(lane), (statistics.median(null) if null else None)
    return {"lane_med": lane_med, "null_med": null_med, "ratio": lane_med / null_med if null_med else None,
            "flip": flips / max(npts, 1), "points": npts, "flip_undecided": flips_u / max(npts_u, 1),
            "undecided": npts_u, "n_lane": len(lane), "n_null": len(null)}


def main():
    out = {}
    for m in CFG["models"]:
        for ds in CFG["datasets"]:
            o = out[f"{m}/{ds}"] = cell(read_jsonl(stage_dir("08_deliberation", m) / f"supporters_{ds}.jsonl"))
            print(f"{m:6s} {ds:14s} lanes |change| {o['lane_med']:.2f}  matched nulls {o['null_med']:.2f}  strongest "
                  f"supporter flips {o['flip']:.0%} of {o['points']} read points", flush=True)
    write_json(results_dir() / "trace_turnoff_table.json", out)


if __name__ == "__main__":
    main()

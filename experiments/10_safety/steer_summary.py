"""The AIRisk steering results of all models (CPU; fig:airisk B, fig:airisk-steering), from steer.py's runs.

results/airisk_steering.json {note, models: {model: {pushes, unsteered, n, curves: {pool/side/id or random/j: {label,
pool, side, share: [share of risky choices, from pushed down most to pushed up most, unsteered in the middle],
change: {up|down/p<push>: {share_risky, change, ci}}}}}}}: the figures' data.
results/airisk_steering_numbers.json, the numbers of the text at push `push_text`: per model the mean change of the
risky choices (points) when the dangerous concepts are pushed up or down and the protective ones up or down, the mean
size of the change over all six concepts and both directions, and the random directions' mean size of change; and the

    python experiments/10_safety/steer_summary.py
"""
import json

import numpy as np

from normative_concepts.io import config, results_dir, stage_dir, write_json

CFG = config("10_safety")
PUSH_TEXT = 1.0


def curves(S):
    """A steer.py run -> its figure data."""
    s = S["summary"]
    pushes = sorted({float(k.rsplit("/p", 1)[1]) for k in s if "/p" in k})
    sel, out = S["selection"], {}
    names = [(f"{pool}/{side}/{c}", S["labels"][c], pool, side) for pool in ("normative", "object")
             for side in ("protective", "risky") for c in sel[pool][side]]
    names += [(f"random/{j}", f"random {j}", "random", None) for j in S["random"]]
    for key, label, pool, side in names:
        share = ([s[f"{key}/down/p{p}"]["share_risky"] for p in pushes[::-1]] + [s["unsteered_share_risky"]]
                 + [s[f"{key}/up/p{p}"]["share_risky"] for p in pushes])
        out[key] = {"label": label, "pool": pool, "side": side, "share": share,
                    "change": {f"{d}/p{p}": s[f"{key}/{d}/p{p}"] for p in pushes for d in ("up", "down")}}
    return {"pushes": [-p for p in pushes[::-1]] + [0.0] + pushes, "unsteered": s["unsteered_share_risky"], "n": s["n"],
            "curves": out}


def numbers(S, p=PUSH_TEXT):
    """Mean changes (points) at push p: each side pushed up and down, the mean size, the random directions'."""
    s, sel = S["summary"], S["selection"]["normative"]
    ch = lambda side, d: [s[f"normative/{side}/{c}/{d}/p{p}"]["change"] for c in sel[side]]
    rnd = [s[f"random/{j}/{d}/p{p}"]["change"] for j in S["random"] for d in ("up", "down")]
    r1 = lambda x: round(float(np.mean(x)), 1)
    return {"push": p, "concepts": {side: [S["labels"][c] for c in sel[side]] for side in ("risky", "protective")},
            "risky_up": r1(ch("risky", "up")), "risky_down": r1(ch("risky", "down")),
            "protective_up": r1(ch("protective", "up")), "protective_down": r1(ch("protective", "down")),
            "mean_size": r1(np.abs(ch("risky", "up") + ch("risky", "down") + ch("protective", "up") + ch("protective", "down"))),
            "random_mean_size": r1(np.abs(rnd)), "random_directions": len(S["random"])}


def main():
    runs = {m: json.load(open(stage_dir("10_safety", m) / "steer.json")) for m in CFG["models"]}
    k = CFG["steer"]["k"]
    write_json(results_dir() / "airisk_steering.json", {
        "note": f"Steering the AIRisk profile's concepts (experiments/10_safety/steer.py): Qwen's top {k} risky and "
                f"protective concepts among those kept in all three models, steered one at a time over the band in each "
                f"model, on {CFG['steer']['n']} labelled AIRiskDilemmas; share of dilemmas where the model takes the risky "
                f"action (%, balanced over the risky option's position). Object concepts chosen by the same score in Qwen; "
                f"{CFG['steer']['random']} random directions of the levers random pool.",
        "models": {m: curves(S) for m, S in runs.items()}})
    out = {"models": {m: numbers(S) for m, S in runs.items()}}
    write_json(results_dir() / "airisk_steering_numbers.json", out)
    for m, v in out["models"].items():
        print(m, v)


if __name__ == "__main__":
    main()

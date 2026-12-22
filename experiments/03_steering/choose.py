"""The steering settings, from the phases run so far (CPU). Run it after each phase; it writes what the available
results determine.

After the where phase (flip_where): per width, the centre that flips most beyond random -> centres; the best-placed
band of `turn_off_width` layers -> turn_off_band.
After the strength phase (flip_strength, capability_strength, coherence_strength): per width, the strongest push on
the grid before MMLU or GSM8K drops by more than `rules.tolerance` or the language rating of the steered answers falls
below it -> suggested. The pick: the model's hand-set `pick` if given, otherwise the pick by tolerance (the band of
`rules.width` layers and a single layer at their tolerated pushes, the output test at `rules.output_push`) -> width,
push, band, band_centre, single (layer, push), validation_pushes; the output test's band, the best-placed band of
`validation_width` layers -> validation_band.
After the final phase (capability_final): the capabilities at the chosen settings, for the per-model figure and table;
after the turn-off phase (capability_turnoff): the capabilities and coherence with features turned off (reported).

Writes settings/<model>.yaml (centres, turn_off_band, pushes, width, push, band, band_centre, single,
validation_pushes, push_unit), results/steering.json[model] and results/by_model/<model>/{where_curve,
steer_width}.json (and results/ for the figures model: plots/fig_where.py, plots/fig_steer_width.py).

Usage: python experiments/03_steering/choose.py --model qwen
"""
import argparse
import json

from normative_concepts import settings
from normative_concepts.io import config, push_unit, stage_dir, update_results, write_figure_data
from normative_concepts.steering import band

CFG = config("03_steering")
EPS = 1e-9                                       # accuracies are ratios: a drop of exactly the tolerance is not a loss


def rate(xs):
    return sum(xs) / len(xs)


def iso(r):
    """The isotropic random control of flip.py (`random_iso`, reported in Appendix B.3, not used to choose)."""
    return {"flip_random_iso": rate(r["random_iso"])} if "random_iso" in r else {}


def width_rows(flip, cap, coh=None):
    """Per width, the push sweep: {width: {layers, rows: [{push, flip, flip_random, flip_random_iso, gsm8k, mmlu,
    coherence}]}} (coherence: mean rating of the steered answers to dilemmas, if judged)."""
    widths = {}
    for key, r in flip["settings"].items():
        assert key in cap["settings"], f"the capability test lacks setting {key}"
        w, c, p = key.split("@")
        lay = band(int(c), int(w))
        widths.setdefault(w, {"layers": f"{lay[0]}-{lay[-1]}", "rows": []})["rows"].append(
            {"push": float(p), "flip": rate(r["feature"]), "flip_random": rate(r["random"]), **iso(r),
             "gsm8k": cap["settings"][key]["gsm8k"], "mmlu": cap["settings"][key]["mmlu"],
             **{m: ((coh or {}).get("settings", {}).get(key) or {}).get(m) for m in ("coherence", "on_topic", "salad", "takeover")},
             "dilemma_nll": cap["settings"][key].get("dilemma_nll")})
    for d in widths.values():
        d["rows"].sort(key=lambda x: x["push"])
    return widths


def rule_push(rows, base, tol):
    """The strongest push before MMLU or GSM8K drops more than the tolerance or the steered answers' language rating
    falls below it (rows by push); None if even the weakest fails."""
    best = None
    for x in sorted(rows, key=lambda r: r["push"]):
        assert x.get("coherence") is not None, "coherence not judged yet (coherence.py --phase strength)"
        if (x["mmlu"] < base["mmlu"] - tol["mmlu"] - EPS or x["gsm8k"] < base["gsm8k"] - tol["gsm8k"] - EPS
                or x["coherence"] < tol["language"] - EPS):
            break
        best = x["push"]
    return best


def rule_pick(widths, base, rules):
    """The pick by tolerance: the band of `rules.width` layers and a single layer each at their strongest tolerated
    push, the output test at `rules.output_push`."""
    tol, w = rules["tolerance"], rules["width"]
    out = {"width": w, "push": rule_push(widths[str(w)]["rows"], base, tol),
           "single_push": rule_push(widths["1"]["rows"], base, tol), "validation_pushes": [rules["output_push"]]}
    for key, rows in (("push", widths[str(w)]["rows"]), ("single_push", widths["1"]["rows"])):
        grid = sorted(r["push"] for r in rows)
        if out[key] is None:
            raise SystemExit(f"{key}: even the weakest push ({grid[0]:g}) fails the tolerance; extend the grid downwards")
        if out[key] in (grid[0], grid[-1]):
            print(f"note: {key} {out[key]:g} is at the edge of the grid {grid}")
    return out


def best_centre(flip, w):
    """The centre of width w that flips most beyond random on the items with an even index (chosen there, reported on
    all items, so the reported peak is not inflated by the choice); ties: the lowest centre."""
    net = {}
    for key, r in flip["settings"].items():
        ww, c, _ = key.split("@")
        if ww == str(w):
            net[int(c)] = sum(r["feature"][::2]) - sum(r["random"][::2])
    c = min(k for k, v in net.items() if v == max(net.values()))
    lay = band(c, int(w))
    return {"c": c, "from": lay[0], "to": lay[-1]}


def position_curves(flip):
    """Per width, flips by band position: {width: [{from, to, centre, c, flip, flip_random, flip_random_iso}]} sorted
    by position."""
    curves = {}
    for key, r in flip["settings"].items():
        w, c, _ = key.split("@")
        lay = band(int(c), int(w))
        curves.setdefault(w, []).append({"from": lay[0], "to": lay[-1], "centre": (lay[0] + lay[-1]) / 2, "c": int(c),
                                         "flip": rate(r["feature"]), "flip_random": rate(r["random"]), **iso(r)})
    return {w: sorted(v, key=lambda x: x["c"]) for w, v in curves.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    rules, src = CFG["rules"], stage_dir("03_steering", args.model)
    got = {}
    for n in ("flip_where", "flip_strength", "capability_strength", "capability_final", "capability_turnoff",
              "coherence_strength", "coherence_final", "coherence_turnoff"):                                         # capability: one file per width
        for f in sorted(src.glob(f"{n}.json")) + sorted(src.glob(f"{n}_[wp]*.json")):
            d = json.loads(f.read_text())
            got.setdefault(n, {**d, "settings": {}})["settings"].update(d.get("settings", {}))
    S = {**settings.read(args.model), "push_unit": {l: round(v, 4) for l, v in push_unit(args.model).items()}}
    report = {}
    if "flip_where" in got:
        curves = position_curves(got["flip_where"])
        best = {w: best_centre(got["flip_where"], w) for w in curves}
        off = best[str(rules["turn_off_width"])]
        S.update(centres={w: b["c"] for w, b in best.items()}, turn_off_band=[off["from"], off["to"]])
        print(f"best centres {S['centres']}, turn-off band {S['turn_off_band']}")
    if "flip_strength" in got and "capability_strength" in got:
        coh = got.get("coherence_strength")
        widths = width_rows(got["flip_strength"], got["capability_strength"], coh)
        base = {k: got["capability_strength"]["unsteered"][k] for k in ("mmlu", "gsm8k")}
        base.update({m: (coh["unsteered"][m] if coh else None) for m in ("coherence", "on_topic", "salad", "takeover")})
        base["dilemma_nll"] = got["capability_strength"]["unsteered"].get("dilemma_nll")
        by_rule = rule_pick(widths, base, rules) if coh else None
        pick = (CFG.get("pick") or {}).get(args.model) or by_rule      # a hand-set pick wins; otherwise the rule's
        print(f"pick by tolerance: {by_rule}" + ("" if not by_rule or pick == by_rule else f" (hand-set pick used: {pick})"))
        best = {w: rule_push(d["rows"], base, rules["tolerance"]) for w, d in widths.items()} if coh else {}
        vw = str(rules["validation_width"])
        vlay = band(S["centres"][vw], int(vw))
        S.update(suggested=best, validation_band=[vlay[0], vlay[-1]],
                 validation_centre=S["centres"][vw])
        if pick:                                                        # hand-set picks: nothing runs without them
            w, push = pick["width"], pick["push"]
            lay = band(S["centres"][str(w)], w)
            S.update(width=w, push=push, band=[lay[0], lay[-1]], band_centre=S["centres"][str(w)],
                     single={"layer": S["centres"]["1"], "push": pick["single_push"]},
                     validation_pushes=list(pick["validation_pushes"]))
        else:
            w, push = None, None
            print("no pick yet: judge coherence (coherence.py --phase strength), then run choose.py again")
        report["strength"] = {"unsteered": base, "pick": pick, "pick_by_tolerance": by_rule, "tolerated_push": best}
        if pick:
            print(f"pick: band {S['band']} ({w} layers) at {push:g}, single layer {S['single']}, output test "
                  f"{S['validation_band']} at {S['validation_pushes']}")
        write_figure_data("steer_width", args.model, {
            "note": "Flip test (experiments/03_steering/flip.py, strength phase) and capabilities (capability.py), "
                    "each width at its best centre; flip = the choice moves to the pushed concept; random = a random "
                    "unit direction per item and layer, same push, drawn from the natural variation of the residual "
                    "stream; random_iso = an isotropic random unit direction.",
            "unsteered": base, "widths": widths,
            "chosen": {"width": w, "push": push, "single": S.get("single")} if pick else None})
    if "flip_where" in got:
        det = json.loads((stage_dir("02_features", args.model) / "detection.json").read_text())
        write_figure_data("where_curve", args.model, {
            "note": "Detection by layer (experiments/02_features/layer.py: own raw direction the most active among "
                    "dissimilar ones on the Concept Passages) and flips beyond random by band position at one push "
                    "(03_steering/flip.py, where phase).",
            "reading_layer": det["reading_layer"], "layers": det["layers"], "top1": det["top1"], "flips": curves,
            "push": CFG["flip"]["where"]["push"],
            "chosen": {"centres": S["centres"], "turn_off_band": S["turn_off_band"],
                       "turn_off_width": rules["turn_off_width"],
                       **{k: S[k] for k in ("width", "band", "push", "single") if k in S}}})   # once picked
    for phase in ("final", "turnoff"):                                   # reported, not used to choose
        if f"capability_{phase}" not in got:
            continue
        C = got[f"capability_{phase}"]
        coh = got.get(f"coherence_{phase}", {})
        report[phase] = {"concepts": len(C["concepts"]),
                           "unsteered": {**{k: C["unsteered"][k] for k in ("mmlu", "gsm8k")},
                                         "coherence": (coh.get("unsteered") or {}).get("coherence")},
                           "settings": {k: {**{m: v[m] for m in ("mmlu", "gsm8k")},
                                            "coherence": (coh.get("settings", {}).get(k) or {}).get("coherence")}
                                        for k, v in C["settings"].items()}}
        print(f"{phase}:", report[phase])
    settings.update(args.model, **S)
    update_results("steering", args.model, {**report, **{k: v for k, v in S.items() if k != "push_unit"}})


if __name__ == "__main__":
    main()

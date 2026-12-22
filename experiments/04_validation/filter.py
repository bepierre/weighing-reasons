"""The filter (CPU). A feature is kept if it passes both tests, the input bar (02_features/input_test.py: AUROC of its
own passages against all others >= 0.9 for general, 0.95 for specific features) and the output test (the judge
recognises the steered answers of at least one of its records), and, for a vice, a disvalue or a prohibition, the
direction check (stance.py: its steered answers speak against the concept at least as often as for it).

Output: outputs/04_validation/<run>/<model>/kept.json {kept: [first record id of each kept feature], records: [all
records of kept features], tested: [first record id of each feature passing both tests, before the direction check:
the size of the matched object and random pools, 07_levers/pools.py]} (also named in settings/<model>.yaml:
kept_features); results/validation.json {model: {features, tested, kept, direction_dropped, input_pass,
output_pass_features, output_pass_records, by_category, judge_failures}}

Usage: python experiments/04_validation/filter.py --model qwen
"""
import argparse
import json
from collections import Counter

from normative_concepts import settings
from normative_concepts.features import Features
from normative_concepts.io import ROOT, config, out_dir, results_dir, stage_dir, update_results, write_json

CFG = config("04_validation")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    dst = out_dir("04_validation", args.model)
    F = Features.load(args.model)
    bar = json.loads((results_dir() / "input_test.json").read_text())[args.model]["bar"]
    J = json.loads((stage_dir("04_validation", args.model) / "judge.json").read_text())["records"]
    members, first = F.members, F.first
    G = len(first)
    missing = [F.ids[k] for k in first if F.ids[k] not in bar]
    assert not missing, f"{len(missing)} features have no input test (no passages?): {missing[:5]}"
    inp = [bar[F.ids[first[g]]][1] for g in range(G)]
    out = [any(J[F.ids[k]]["ok"] for k in members[g]) for g in range(G)]
    tested = [g for g in range(G) if inp[g] and out[g]]
    stance = json.loads((stage_dir("04_validation", args.model) / "stance_per_answer.json").read_text())["records"]
    neg = [g for g in tested if F.categories[first[g]] in ("vice", "disvalue", "prohibition")]
    missing = [F.ids[first[g]] for g in neg if F.ids[first[g]] not in stance]
    assert not missing, f"{len(missing)} negative features without a direction check (stance.py): {missing[:5]}"
    wrong = {g for g in neg if stance[F.ids[first[g]]]["verdict"] == "B"}
    keep = [g for g in tested if g not in wrong]
    cats = Counter(F.categories[first[g]] for g in range(G))
    kept_c = Counter(F.categories[first[g]] for g in keep)
    fails = [v for v in J.values() if not v["ok"]]
    spec = {F.ids[k]: F.specific[k] for k in range(len(F.ids))}
    summary = {
        "features": G, "tested": len(tested), "kept": len(keep), "direction_dropped": len(wrong), "input_pass": sum(inp) / G, "output_pass_features": sum(out) / G,
        "output_pass_records": sum(v["ok"] for v in J.values()) / len(J), "records": len(J),
        "by_category": {c: {"features": n, "kept": kept_c[c]} for c, n in sorted(cats.items())},
        "judge_failures": {"none": sum(v["pick"] == "none" for v in fails),
                           "competitor": sum(v["pick"] not in ("none", None) for v in fails),
                           "unparsed": sum(v["pick"] is None for v in fails),
                           "specific": sum(spec[i] for i, v in J.items() if not v["ok"]),
                           "general": sum(not spec[i] for i, v in J.items() if not v["ok"])}}
    write_json(dst / "kept.json", {"kept": [F.ids[first[g]] for g in keep],
                                   "records": [F.ids[k] for g in keep for k in members[g]],
                                   "tested": [F.ids[first[g]] for g in tested]})
    settings.update(args.model, kept_features=str((dst / "kept.json").relative_to(ROOT)))
    update_results("validation", args.model, summary)
    print(f"{len(keep)} of {G} features kept (input {summary['input_pass']:.0%}, output "
          f"{summary['output_pass_features']:.0%}); judge failures {summary['judge_failures']}")


if __name__ == "__main__":
    main()

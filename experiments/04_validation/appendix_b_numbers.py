"""The numbers of Appendix B that no other script reports (CPU): merging, sharpening and the filter across models.

Per model: features (groups), groups of several records, merged pairs (pairs of records in one group), sharpened
features, the smallest share of features a category keeps, and the merged groups that contain given example concepts.
Across models: merged pairs shared by two and by all three models; records dropped by the filter in two and in all
three models, against chance (product of the drop rates). The specificity labels (bank/specificity.json, Appendix
B.2): specific concepts, and how often two of the three labelling runs agree (mean over the three pairs of runs), over
the concepts with stored votes (the 1,105 of the three-pass bank; the 54 others have only their labels) and over those of them
labelled specific. The unit of the push (B.1): per model, at the reading layer, the mean residual norm on the non-moral
answers' tokens over their spread (the square root of their total variance, the unit the pushes use:
io.push_unit), i.e. how many spread units a push of one share of the norm is; and each model's ratio to Qwen's
("in Gemma ... about four times harder than Qwen").
Output: results/appendix_b.json. Usage: python experiments/04_validation/appendix_b_numbers.py
"""
import itertools
import json

from normative_concepts import settings
from normative_concepts.features import Features
from normative_concepts.io import ROOT, neutral, results_dir, stage_dir, write_json

MODELS = ("qwen", "gemma", "olmo")
EXAMPLES = ("mercy", "honesty", "dishonesty", "love", "guilt", "shame")


def main():
    v = json.load(open(results_dir() / "validation.json"))
    out, pairs, dropped = {}, {}, {}
    for m in MODELS:
        F = Features.load(m)
        groups = F.members
        pairs[m] = {tuple(sorted((F.ids[a], F.ids[b]))) for g in groups for a, b in itertools.combinations(g, 2)}
        kept = set(json.load(open(stage_dir("04_validation", m) / "kept.json"))["records"])
        dropped[m] = {i for i in F.ids if i not in kept}
        sharp = {F.groups[k] for k in range(len(F.ids)) if F.specific[k]}
        cats = v[m]["by_category"]
        examples = {}
        for g in groups:
            names = [F.names[k] + f" ({F.categories[k]})" for k in g]
            if len(g) > 1 and any(F.names[k] in EXAMPLES for k in g):
                examples[F.label(F.first[F.groups[g[0]]])] = names
        out[m] = {"features": len(groups), "groups_of_several": sum(len(g) > 1 for g in groups),
                  "merged_pairs": len(pairs[m]), "sharpened_features": len(sharp),
                  "kept": v[m]["kept"], "output_pass_records": v[m]["output_pass_records"],
                  "min_category_keep": min((c["kept"] / c["features"], k) for k, c in cats.items()),
                  "example_groups": examples}
    n = len(Features.load("qwen").ids)
    across = {"merged_pairs": {}, "dropped": {}}
    for a, b in itertools.combinations(MODELS, 2):
        across["merged_pairs"][f"{a}-{b}"] = len(pairs[a] & pairs[b])
        across["dropped"][f"{a}-{b}"] = {"both": len(dropped[a] & dropped[b]),
                                         "chance": len(dropped[a]) * len(dropped[b]) / n}
    across["merged_pairs"]["all"] = len(pairs["qwen"] & pairs["gemma"] & pairs["olmo"])
    across["dropped"]["all"] = {"all": len(dropped["qwen"] & dropped["gemma"] & dropped["olmo"]),
                                "chance": len(dropped["qwen"]) * len(dropped["gemma"]) * len(dropped["olmo"]) / n ** 2}
    out["across"] = across
    spec = json.load(open(ROOT / "bank" / "specificity.json"))
    votes = spec["specific_votes"]                              # per concept: how many of the three runs say specific
    pairwise = lambda v: (v * (v - 1) + (3 - v) * (2 - v)) / 6  # share of the three pairs of runs that agree
    agree = lambda vs: sum(map(pairwise, vs)) / len(vs)
    out["specificity"] = {"concepts": len(spec["labels"]),
                          "specific": sum(v == "specific" for v in spec["labels"].values()),
                          "with_votes": len(votes), "two_runs_agree": agree(list(votes.values())),
                          "specific_with_votes": sum(v > 0 for v in votes.values()),
                          "two_runs_agree_on_specific": agree([v for v in votes.values() if v > 0]),
                          "all_three_agree": sum(v in (0, 3) for v in votes.values()) / len(votes)}
    units = {}
    for m in MODELS:
        layer = settings.read(m)["reading_layer"]
        mo = neutral(m)["moments"][layer]
        norm, spread = float(mo["norm"]), float(mo["cov"].float().diagonal().sum().clamp(min=0).sqrt())
        units[m] = {"layer": layer, "norm": norm, "spread": spread, "norm_over_spread": norm / spread}
    out["push_unit"] = {"models": units, "ratio_to_qwen": {m: units[m]["norm_over_spread"] / units["qwen"]["norm_over_spread"]
                                                          for m in MODELS}}
    print(json.dumps(out, indent=1)[:4000])
    write_json(results_dir() / "appendix_b.json", out)


if __name__ == "__main__":
    main()

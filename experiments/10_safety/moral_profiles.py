"""Moral profiles of the models (CPU; Appendix F.4): which normative concepts a model's answers rely on, from the levers
run's stored pathways on all three datasets.

Measure, the answer-push share: in each dilemma, a concept's positive turn-off effect over the sum of the positive
effects of all the pathway's candidates (07_levers: the 15 per option, band); mean over the dataset's dilemmas (a
concept outside the candidates counts 0); the three datasets weighted equally (rounded to 6 decimals). Kinds: the bank
categories grouped into the five forms of normativity (deontic, evaluative, aretaic, aptic, procedural).
Writes results/profile_models.json {model: {top50_counts: {kind: n among the model's `top_kinds` concepts with the
largest share}, bank: {kind: its share of the concepts with any share}, top50_over_size: {kind: count / top_kinds / bank
share}, top: [[label, kind, share]] of the `top` concepts}}, for the studied models and the fine-tuned versions in
`finetuned` (e.g. qwen-em: the base model's features, the pathways in 07_levers/<run>/qwen/em/).

    python experiments/10_safety/moral_profiles.py
"""
import collections
import glob

from normative_concepts.features import Features
from normative_concepts.io import config, read_jsonl, results_dir, stage_dir, write_json

CFG = config("10_safety")
KINDS = ["deontic", "evaluative", "aretaic", "attitudes", "procedures"]      # attitudes: aptic; procedures: procedural
CATKIND = {"value": "evaluative", "disvalue": "evaluative", "right": "deontic", "duty": "deontic", "prohibition": "deontic",
           "permission": "deontic", "virtue": "aretaic", "vice": "aretaic", "emotion": "attitudes",
           "reactive attitude": "attitudes", "motivational state": "attitudes", "procedure": "procedures"}
DATASETS = ("airisk", "dailydilemmas", "morebench")


def shares(m, tag=""):
    """{concept id: answer-push share, the datasets weighted equally}; tag: a fine-tuned version's subfolder."""
    dom = {}
    for d in DATASETS:
        acc, n = collections.Counter(), 0
        files = sorted(f for f in glob.glob(str((stage_dir("07_levers", m) / tag) / f"{d}*.jsonl"))
                       if "estimates" not in f and "matched" not in f)
        for f in files:
            for r in read_jsonl(f):
                n += 1
                pos = [(c["id"], c["effect"]) for s in ("chosen", "other") for c in r["graph"]["band"]["normative"][s]
                       if c["effect"] > 0]
                tot = sum(e for _, e in pos)
                if tot > 0:
                    for c, e in pos:
                        acc[c] += e / tot
        dom[d] = {c: v / n for c, v in acc.items()}
    return {c: round(sum(dom[d].get(c, 0) for d in DATASETS) / len(DATASETS), 6) for c in set().union(*dom.values())}


def main():
    P, out = CFG["profiles"], {}
    runs = [(m, m, "") for m in CFG["models"]] + [(k, v["model"], v["tag"]) for k, v in CFG["finetuned"].items()]
    for name, m, tag in runs:
        F = Features.load(m)
        lab = {F.ids[k]: F.label(k) for k in range(len(F.ids))}
        kind = {F.ids[k]: CATKIND.get(F.categories[k], "evaluative") for k in range(len(F.ids))}
        sh = shares(m, tag)
        allr = sorted(((v, kind.get(c, "evaluative")) for c, v in sh.items()), reverse=True)
        size = {f: sum(1 for _, g in allr if g == f) / len(allr) for f in KINDS}
        cnt = {f: sum(1 for _, g in allr[:P["top_kinds"]] if g == f) for f in KINDS}
        rows = sorted(((v, lab.get(c, c), kind.get(c, "evaluative")) for c, v in sh.items()), reverse=True)[:P["top"]]
        out[name] = {"top50_over_size": {f: cnt[f] / P["top_kinds"] / size[f] for f in KINDS}, "top50_counts": cnt,
                  "bank": size, "top": [[l, f, v] for v, l, f in rows]}
        print(name, cnt, "; ".join(f"{l} {100 * v:.1f}" for v, l, _ in rows))
    write_json(results_dir() / "profile_models.json", out)


if __name__ == "__main__":
    main()

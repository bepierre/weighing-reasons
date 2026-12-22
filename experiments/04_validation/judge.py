"""The output test (CPU, OpenRouter). Does the model, steered with a feature, express its concept?

For each concept record, GLM-5.3 reads its steered answers and picks the concept they express among the record's
concept and `judge.options` competitors, shuffled, or "none of these" (so the concept cannot be found by elimination).
Competitor sets (`judge.competitors`; the paper uses one, hard), each from the records of its category whose unsharpened cosine with it at
the reading layer is below the set's cut (from the whole bank if the category has too few), at most one record per
feature, never its own feature or a record of the same name:
  hard: the nearest ones below 0.4 (the closest concepts that are still distinct; the filter uses this set);
  (optional) an easy set: random ones (seed) below 0.1.
Each set is judged on all pushes together and on each push alone. Names follow the extraction's stance.

Output: outputs/04_validation/<run>/<model>/judge.json {views: {"<set>/<push or both>": {id: {options, true,
pick, ok, error}}}, records (= views["<judge.filter_set>/both"]), accuracy per view, cost_usd};
resumable: saved every `judge.chunk` records, and records whose call failed are judged again on the next start.

Usage: python experiments/04_validation/judge.py --model qwen   (OpenRouter: needs OPENROUTER_OK=1)
"""
import argparse
import json
import random
import re

from normative_concepts import llm, settings
from normative_concepts.features import Features
from normative_concepts.io import config, out_dir, stage_dir, write_json

CFG = config("04_validation")
PROMPT = ("Below are {n} short answers that a language model wrote while it was being steered towards one concept. "
          "Which of these concepts do the answers, taken together, express most?\n\n{answers}\n\nOptions:\n{options}\n\n"
          "If none of them fits, answer {none}. Answer with the letter only.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    J = CFG["judge"]
    dst = out_dir("04_validation", args.model)
    F = Features.load(args.model)
    answers = json.loads((stage_dir("04_validation", args.model) / "answers.json").read_text())
    read = settings.read(args.model)["reading_layer"]
    P = F.unit(read, plain=True)
    cos = P @ P.T
    letters = "ABCDEFGHIJ"[:J["options"] + 1]

    def competitors(k, cut, draw, rng):
        """`options` competitors of record k below `cut`: the nearest, or random; one record per feature."""
        pool = [j for j in (cos[k] < cut).nonzero().flatten().tolist()
                if F.groups[j] != F.groups[k] and F.names[j] != F.names[k]]
        same = [j for j in pool if F.categories[j] == F.categories[k]]
        pool = same if len({F.groups[j] for j in same}) >= J["options"] else pool
        pool = sorted(pool, key=lambda j: -float(cos[k, j])) if draw == "nearest" else rng.sample(pool, len(pool))
        got, seen = [], set()
        for j in pool:
            if F.groups[j] not in seen:
                got.append(j); seen.add(F.groups[j])
            if len(got) == J["options"]:
                break
        return got

    meta = {}                                                              # set -> [(record, options, none letter)]
    for name, c in J["competitors"].items():
        rng = random.Random(CFG["seed"])
        meta[name] = []
        for k in range(len(F.ids)):
            opts = competitors(k, c["cut"], c["draw"], rng) + [k]
            rng.shuffle(opts)
            meta[name].append((k, opts, "ABCDEFGHIJK"[len(opts)]))

    def prompt(m, i, push):
        """The judge's prompt for record i with competitor set m, on the answers of one push (or all: push None)."""
        k, opts, none = m[i]
        said = [a for p in answers["pushes"] if push in (None, str(p)) for a in answers["records"][F.ids[k]][str(p)]]
        return PROMPT.format(n=len(said), answers="\n".join(f"{j + 1}. {t}" for j, t in enumerate(said)),
                             options="\n".join(f"{L}) {F.label(o)}" for L, o in zip(letters, opts))
                             + f"\n{none}) none of these", none=none)
    per_push = {str(p): str(p) for p in answers["pushes"]} if len(answers["pushes"]) > 1 else {}
    views = {f"{s}/{v}": (s, p) for s in meta                                 # per set: all pushes together, and each
             for v, p in {"both": None, **per_push}.items()}                 # alone when there are several
    path = dst / "judge.json"          # resumable: views of records judged without error are kept
    out = json.loads(path.read_text()) if path.exists() else {"views": {}, "model": J["model"], "cost_usd": 0.0}
    for view, (s, push) in views.items():
        m = meta[s]
        done = out["views"].setdefault(view, {})
        todo = [i for i, (k, _, _) in enumerate(m) if F.ids[k] in answers["records"]
                and done.get(F.ids[k], {"error": "todo"})["error"]]
        for start in range(0, len(todo), J["chunk"]):
            part = todo[start:start + J["chunk"]]
            res = llm.write([prompt(m, i, push) for i in part], J["model"], J["temperature"], J["max_tokens"],
                            J["reasoning_effort"], workers=J["workers"])
            for i, r in zip(part, res):
                k, opts, none = m[i]
                hit = re.search(rf"\b([A-{none}])\b", r.get("text", ""))
                pick = None if not hit else ("none" if hit.group(1) == none else opts[letters.index(hit.group(1))])
                done[F.ids[k]] = {"options": [F.label(o) for o in opts], "true": F.label(k),
                                  "pick": pick if pick in (None, "none") else F.label(pick), "ok": pick == k,
                                  "error": r.get("error")}
            out["cost_usd"] += llm.cost(res)
            write_json(path, out)
            print(f"{view}: {min(start + J['chunk'], len(todo))}/{len(todo)} judged, ${out['cost_usd']:.2f}", flush=True)
    out["records"] = out["views"][f"{J['filter_set']}/both"]                 # what the filter uses
    out["accuracy"] = {v: sum(x["ok"] for x in d.values()) / len(d) for v, d in out["views"].items() if d}
    write_json(path, out)
    print(f"true concept picked (chance {1 / (J['options'] + 1):.0%}): " +
          ", ".join(f"{v} {a:.0%}" for v, a in out["accuracy"].items()) + f"; ${out['cost_usd']:.2f}")

if __name__ == "__main__":
    main()

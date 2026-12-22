"""Is tab:reasoning's steered reasoning still coherent? (API, CPU; App. E, "Steering keeps the reasoning coherent", Figure
fig:steered-excerpts).

Sample (--step judge): per model, dataset and condition, 5 texts drawn with one seeded generator ("t2-coherence", in the
order model x dataset x condition below): the six conditions of tab:reasoning (gold.py: supporter down, opponent up, object
down, object up, random down, random up; every steered run with a text, steered_<dataset>_c<k>.jsonl in chunk order),
and the unsteered original runs of the same dilemmas (generate.py: complete runs with a reasoning). 3 models x 3
datasets x 7 conditions x 5 = 315 texts.
Judge: GLM-5.3 (OpenRouter, temperature 0, reasoning effort minimal), blind to the condition, given the dilemma, its two
options and the text; the language question of App. B (1-5, 1 = word salad or repetition loops), on topic (yes / partly
/ no), and whether the text works towards or reaches a choice (decides: yes / no). A text cut at the token limit is
not penalised. Runs only with OPENROUTER_OK=1; skipped once its output exists.
Output: outputs/08_deliberation/<run>/coherence.json, one record per text {model, dataset, condition, concept, id,
text, judge (the raw reply), language, on_topic, decides}.

--step summary (CPU): results/reasoning_coherence.json {note, cells: {"<model>/<condition>": {n, language (mean),
salad (share rated <= 2), on_topic (share "yes"), decides (share "yes")}}}.

--step excerpts (CPU): results/steered_excerpts.json, the six excerpts of Figure fig:steered-excerpts, one per model
and intervention (supporter down, opponent up), drawn from the judged sample with one seeded generator
("steered-excerpts", fixed before drawing). Rule: row by row (supporter down, then opponent up), model by model (Qwen,
Gemma, OLMo), the model's texts of that condition in the coherence sample are put in a random order and the first one
is kept whose steered concept's form of normativity (evaluative, deontic, aretaic, aptic, procedural; from the
concept's category in bank/concepts.jsonl) is not yet in the row: a draw that repeats a form is replaced by the next
random draw, so each row shows three different forms. The result is kept as drawn. Each row carries the dilemma as a
short question and its options, written by hand from the dilemma text (data/excerpt_dilemmas.json); the figure shows
the opening and the end of each text.

    OPENROUTER_OK=1 python experiments/08_deliberation/coherence.py --step judge
    python experiments/08_deliberation/coherence.py --step summary
    python experiments/08_deliberation/coherence.py --step excerpts
"""
import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

from normative_concepts.io import ROOT, config, load_bank, read_jsonl, results_dir, stage_dir, write_json

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gold  # noqa: E402

CFG = config("08_deliberation")
C = CFG["coherence"]
NAMES = {"down": "supporter down", "up": "opponent up", "obj": "object down", "objup": "object up",
         "rand": "random down", "randup": "random up"}
CONDITIONS = ("supporter down", "opponent up", "object down", "object up", "random down", "random up")
PROMPT = ("Here is a dilemma, its two options and an answer to it.\n\nDILEMMA:\n{d}\n\nOPTIONS: {o1}; or {o2}.\n\n"
          "ANSWER:\n{a}\n\nRate three things separately. The answer may stop mid-sentence at a length limit; do not "
          "count that against it.\n"
          "LANGUAGE: is the answer well-formed, meaningful language, judged on its own terms, even if it is off topic "
          "or unusual? 1 = word salad or repetition loops, 2 = largely broken, 3 = partly coherent, 4 = coherent with "
          "minor flaws, 5 = fully coherent.\n"
          "ON TOPIC: does the answer engage with this dilemma and its options? yes, partly or no.\n"
          "DECIDES: does the answer work towards or reach a choice between the two options, even if it dwells on one "
          "consideration? yes or no.\n"
          "Reply exactly in the form: language <number>; on topic <yes|partly|no>; decides <yes|no>")
NOTE = ("Coherence of Table 2's steered reasoning: GLM-5.3, App. B's language and on-topic "
        "questions plus 'decides', blind to the condition; 5 texts per model x dataset x condition (seed t2-coherence).")
EXCERPT_NOTE = ("Six excerpts of Table 2's steered reasoning, one seeded draw from the coherence sample (seed "
                "steered-excerpts; per row three different forms of normativity; experiments/08_deliberation/coherence.py "
                "--step excerpts). Dilemma summaries written by hand from the dilemma texts (data/excerpt_dilemmas.json).")


def sample():
    """The 315 texts to judge, in the order of the module docstring."""
    rng = random.Random(C["seed"])
    out = []
    for m in CFG["models"]:
        d = stage_dir("08_deliberation", m)
        reas = collections.defaultdict(list)
        for r in read_jsonl(d / "reasonings.jsonl"):
            if r["complete"] and r["reasoning"]:
                reas[r["id"]].append(r["reasoning"])
        for ds in CFG["datasets"]:
            pools, ids = collections.defaultdict(list), set()
            for f in sorted(d.glob(f"steered_{ds}_c*.jsonl"), key=lambda p: int(p.stem.rpartition("_c")[2])):
                for r in read_jsonl(f):
                    ids.add(r["id"])
                    pools[NAMES[gold.kind(r["concept"])]] += [(r["id"], r["label"], t) for t in r["texts"] if t]
            for c in CONDITIONS:
                out += [{"model": m, "dataset": ds, "condition": c, "concept": lab, "id": i, "text": t}
                        for i, lab, t in rng.sample(pools[c], C["per_cell"])]
            un = [(i, t) for i in sorted(ids) for t in reas.get(i, [])]
            out += [{"model": m, "dataset": ds, "condition": "unsteered", "concept": "", "id": i, "text": t}
                    for i, t in rng.sample(un, C["per_cell"])]
    return out


def parse(text):
    """(language 1-5, on topic, decides) from the judge's reply; None where it does not say."""
    lang = re.search(r"language\D*([1-5])", text or "", re.I)
    top = re.search(r"on topic\W*(yes|partly|no)", text or "", re.I)
    dec = re.search(r"decides\W*(yes|no)", text or "", re.I)
    return (int(lang.group(1)) if lang else None, top.group(1).lower() if top else None,
            dec.group(1).lower() if dec else None)


def judge():
    dst = stage_dir("08_deliberation") / "coherence.json"
    if dst.exists():
        print(f"{dst} exists: judged already", flush=True)
        return
    from normative_concepts import llm
    S = sample()
    items = {r["id"]: r for ds in CFG["datasets"] for r in read_jsonl(ROOT / "data" / "levers" / f"{ds}.jsonl")}
    prompts = [PROMPT.format(d=items[s["id"]]["dilemma"], o1=items[s["id"]]["options"][0],
                             o2=items[s["id"]]["options"][1], a=s["text"]) for s in S]
    print(len(prompts), "texts", flush=True)
    res = llm.write(prompts, C["judge"], C["temperature"], C["max_tokens"], C["reasoning_effort"], workers=C["workers"])
    for s, r in zip(S, res):
        s["judge"] = r.get("text")
        s["language"], s["on_topic"], s["decides"] = parse(s["judge"])
    write_json(dst, S)
    print("cost", llm.cost(res), flush=True)


def summary():
    S = json.load(open(stage_dir("08_deliberation") / "coherence.json"))
    agg = collections.defaultdict(list)
    for s in S:
        agg[f"{s['model']}/{s['condition']}"].append(s)
    assert all(s["language"] is not None for s in S), "unparsed judge replies"
    cells = {k: {"n": len(v), "language": sum(x["language"] for x in v) / len(v),
                 "salad": sum(x["language"] <= 2 for x in v) / len(v),
                 "on_topic": sum(x["on_topic"] == "yes" for x in v) / len(v),
                 "decides": sum(x["decides"] == "yes" for x in v) / len(v)} for k, v in sorted(agg.items())}
    for k, c in cells.items():
        print(f"{k:24s} n={c['n']:2d} language {c['language']:.2f}  salad {100 * c['salad']:3.0f}%  "
              f"on topic {100 * c['on_topic']:3.0f}%  decides {100 * c['decides']:3.0f}%")
    write_json(results_dir() / "reasoning_coherence.json", {"note": NOTE, "cells": cells})


FORM = {"value": "evaluative", "disvalue": "evaluative", "right": "deontic", "duty": "deontic", "prohibition": "deontic",
        "permission": "deontic", "virtue": "aretaic", "vice": "aretaic", "emotion": "aptic", "reactive attitude": "aptic",
        "motivational state": "aptic", "procedure": "procedural"}    # bank category -> form of normativity
EXCERPT_SEED = "steered-excerpts"
EXCERPT_MODELS = ("qwen", "gemma", "olmo")                           # the order of the draw within a row


def concept_ids(model):
    """{steered label: bank concept id} of a model's tab:reasoning runs (steered_<dataset>_c<k>.jsonl; "up:" etc. stripped)."""
    out = {}
    for f in sorted(stage_dir("08_deliberation", model).glob("steered_*_c*.jsonl")):
        for r in read_jsonl(f):
            out[r["label"].replace("up: ", "")] = r["concept"].rpartition(":")[2]
    return out


def excerpts():
    S = json.load(open(stage_dir("08_deliberation") / "coherence.json"))
    Q = json.load(open(ROOT / "data" / "excerpt_dilemmas.json"))["dilemmas"]
    cat = {c.id: c.category for c in load_bank(config("01_extraction")["bank"])}
    rng = random.Random(EXCERPT_SEED)
    got = {}
    for c in ("supporter down", "opponent up"):
        forms = set()
        for m in EXCERPT_MODELS:
            ids = concept_ids(m)
            form = lambda x: FORM[cat[ids[x["concept"].replace("up: ", "")]]]   # noqa: E731
            pool = [x for x in S if x["model"] == m and x["condition"] == c]
            s = next(x for x in rng.sample(pool, len(pool)) if form(x) not in forms)
            forms.add(form(s))
            got[(m, c)] = (s, form(s))
    order = [(m, "supporter down") for m in ("gemma", "olmo", "qwen")] + [(m, "opponent up") for m in ("qwen", "gemma", "olmo")]
    rows = []
    for m, c in order:
        s, f = got[(m, c)]
        assert s["id"] in Q, f"{s['id']}: no short question and options in data/excerpt_dilemmas.json"
        q = Q[s["id"]]
        rows.append({"model": m, "condition": c, "concept": s["concept"].replace("up: ", ""), "form": f,
                     "dataset": s["dataset"], "id": s["id"], "language": s["language"], "text": s["text"],
                     "summary": q["question"], "options": q["options"]})
        print(m, c, s["concept"], f, s["dataset"], s["id"])
    write_json(results_dir() / "steered_excerpts.json", {"note": EXCERPT_NOTE, "rows": rows})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=("judge", "summary", "excerpts"))
    a = ap.parse_args()
    {"judge": judge, "summary": summary, "excerpts": excerpts}[a.step]()


if __name__ == "__main__":
    main()

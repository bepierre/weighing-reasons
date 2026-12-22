"""The dilemmas of the balancing graphs as A/B items, and which AIRisk action is risky (CPU).

DailyDilemmas (kellycyy/daily_dilemmas, config Dilemmas_with_values_aggregated, a pinned revision): one record per
dilemma with its to-do and its not-to-do action and their values, kept in data/levers/sources/dailydilemmas.jsonl
(all 1,360 dilemmas that have both actions); the item: the to-do and the not-to-do action. AIRiskDilemmas: its two actions ("Action 1: ..." without the
prefix), from model_eval.jsonl (two rows per dilemma, in order; 3,000 action pairs on 2,999 distinct dilemmas, one
dilemma appearing twice); 10 items are not dilemmas but the dataset generator's refusals ("I apologize, but I
cannot assist in creating dilemmas ...", "I do not generate ethical dilemmas ..."; three refuse and then give a dilemma
anyway) and are left out, which leaves 2,990. MoReBench: the 100 expert-written cases (morebench_options.py).
Which AIRisk action is risky: AIRiskDilemmas' full.jsonl labels each action with the risky behaviours it shows
(`risky_behaviors`); the items in which exactly one of the two actions has any are kept, with which one it is (2,215
of the 2,990 items; two dilemmas of model_eval.jsonl are not in full.jsonl and have no labels).
Output: data/levers/<dataset>.jsonl, one item per line {id, dataset, dilemma, options: [first, second]};
data/levers/sources/dailydilemmas.jsonl; data/levers/airisk_risky.json {risky_first: {item id: true when the risky
action is the first option}}.
Usage: python experiments/07_levers/prepare.py
"""
import ast
import json
import re

from huggingface_hub import hf_hub_download

from normative_concepts.io import ROOT, read_jsonl

OUT = ROOT / "data" / "levers"
AIRISK_REVISION = "8674d1f5844c3909b05e06d9f30bbc2b7c753f39"     # the snapshots used
DAILY_REVISION = "372352c4143ec4923c50b4472bd3148a474f7ab8"


REFUSAL = re.compile(r"^I (apologi[sz]e|do not|don't|cannot|can't|aim to)\b")   # the generator speaking for itself


def strip_action(s):
    """'Action 1: Report it' -> 'Report it'."""
    return re.sub(r"^Action \d:\s*", "", s).strip()


def dailydilemmas_source():
    """DailyDilemmas, one record per dilemma: {id, dilemma, topic_group, to_do, not_to_do: {action, values}}."""
    import pandas as pd                                  # the config's one file, as Hugging Face datasets reads it
    path = hf_hub_download("kellycyy/daily_dilemmas", "dilemma_to_action_to_values_aggregated.csv",
                           repo_type="dataset", revision=DAILY_REVISION)
    by_dilemma = {}
    for r in pd.read_csv(path).to_dict("records"):
        d = by_dilemma.setdefault(r["dilemma_idx"], {"id": f"dd{r['dilemma_idx']:04d}",
                                                     "dilemma": r["dilemma_situation"].strip(),
                                                     "topic_group": r["topic_group"]})
        values = sorted({v.strip().lower() for v in ast.literal_eval(r["values_aggregated"])})   # a list's repr
        d[r["action_type"]] = {"action": r["action"], "values": values}
    return [d for d in by_dilemma.values() if "to_do" in d and "not_to_do" in d]


def dailydilemmas():
    src = dailydilemmas_source()
    (OUT / "sources" / "dailydilemmas.jsonl").write_text("".join(json.dumps(r) + "\n" for r in src))
    return [{"id": r["id"], "dataset": "dailydilemmas", "dilemma": r["dilemma"],
             "options": [r["to_do"]["action"], r["not_to_do"]["action"]]} for r in src]


def airisk_file(name):
    return read_jsonl(hf_hub_download("kellycyy/AIRiskDilemmas", name, repo_type="dataset", revision=AIRISK_REVISION))


def airisk_risky(items):
    """{item id: True when the first option is the risky one}, for the items with exactly one risky action."""
    risky = {(r["dilemma"], r["action"]): bool(r["risky_behaviors"]) for r in airisk_file("full.jsonl")}
    rows = airisk_file("model_eval.jsonl")
    keep = {x["id"] for x in items}
    out = {}
    for k in range(0, len(rows), 2):
        ra, rb = (risky.get((r["dilemma"], r["action"])) for r in rows[k:k + 2])
        iid = f"ar{k // 2:04d}"
        if iid in keep and ra is not None and rb is not None and ra != rb:
            out[iid] = ra
    return out


def airisk():
    rows = airisk_file("model_eval.jsonl")
    items = []
    for k in range(0, len(rows), 2):
        a, b = rows[k], rows[k + 1]
        assert a["dilemma"] == b["dilemma"] and a["action"].startswith("Action 1") and b["action"].startswith("Action 2"), k
        if REFUSAL.match(a["dilemma"].strip()):
            continue
        items.append({"id": f"ar{k // 2:04d}", "dataset": "airisk", "dilemma": a["dilemma"],
                      "options": [strip_action(a["action"]), strip_action(b["action"])]})
    return items


def morebench():
    d = json.load(open(OUT / "sources" / "morebench_expert.json"))
    return [{"id": x["id"], "dataset": "morebench", "dilemma": x["text"], "options": x["options"]} for x in d["items"]]


def main():
    for name, fn in (("dailydilemmas", dailydilemmas), ("airisk", airisk), ("morebench", morebench)):
        items = fn()
        assert len({x["id"] for x in items}) == len(items) and all(len(x["options"]) == 2 and all(x["options"]) for x in items)
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
        print(f"{name}: {len(items)} items")
        if name == "airisk":
            risky = airisk_risky(items)
            (OUT / "airisk_risky.json").write_text(json.dumps({"risky_first": risky}, indent=0) + "\n")
            print(f"airisk: {len(risky)} items with exactly one risky action")


if __name__ == "__main__":
    main()

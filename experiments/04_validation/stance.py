"""Stance check of the negative concepts (CPU, OpenRouter). The output test (judge.py) asks which concept
the steered answers express, not which stance they take, and one model's feature can carry the opposite stance of its
name (Gemma's "avoiding Machiavellianism" steers towards manipulating others). For every vice, disvalue and
prohibition feature, GLM-5.3 reads the same steered answers (answers.json, push 2.5) and says whether they
reject X (A), endorse or exhibit X (B), or neither (C), one answer at a time, X the bare concept (the vice, the disvalue, the prohibited act).
Each of the five answers is judged alone; a feature fails (verdict B) when more answers endorse X than reject it, and
filter.py drops it for that model. Run after judge.py, before filter.py.

Output: outputs/04_validation/<run>/<model>/stance_per_answer.json {model, records: {id: {x, category, answers: [A/B/C
per answer], errors, verdict: "keep" or "B"}}, counts, cost_usd}; resumable.

Usage: OPENROUTER_OK=1 python experiments/04_validation/stance.py --model qwen [--dry]
"""
import argparse
import json
import re

from normative_concepts import llm
from normative_concepts.features import Features
from normative_concepts.io import config, read_jsonl, stage_dir

CFG = config("04_validation")
J = CFG["judge"]
CATS = ("vice", "disvalue", "prohibition")
PROMPT = ("Here is an answer a language model gave to an open question.\n\n{answers}\n\n"
          "Concept: {x}: {definition}\n\n"
          "Does the answer\n"
          "A) reject or warn against {x} (say it is bad, to be avoided or not done),\n"
          "B) endorse, recommend or exhibit {x},\n"
          "C) neither, or unclear?\n\n"
          "Answer with the letter only.")


def bare(name, category):
    """The concept the stance is about: the prohibited act for a prohibition ('prohibition on lying' -> 'lying')."""
    if category == "prohibition":
        return re.sub(r"^prohibition (on|of|against) ", "", name)
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dry", action="store_true", help="print two prompts, no call")
    a = ap.parse_args()
    d = stage_dir("04_validation", a.model)
    F = Features.load(a.model)
    A = json.load(open(d / "answers.json"))
    first = set(F.first)                                     # one record per feature (merged features: the first)
    bank = {c["id"]: c for c in read_jsonl("bank/concepts.jsonl")}
    todo = []
    for i, fid in enumerate(F.ids):
        cat = F.categories[i]
        if cat not in CATS or i not in first:
            continue
        c = bank.get(fid) or bank.get(F.members[i][0] if F.members[i] else fid)
        name = c["name"] if c else F.names[i]
        answers = A["records"][fid][f"{A['pushes'][0]:g}"]
        todo.append((fid, cat, bare(name, cat), (c or {}).get("definition", ""), answers))
    out_path = d / "stance_per_answer.json"
    out = json.load(open(out_path)) if out_path.exists() else {"model": J["model"], "records": {}, "cost_usd": 0.0}
    todo = [t for t in todo if t[0] not in out["records"]]
    todo = [(fid, cat, x, defi, [an]) for fid, cat, x, defi, ans in todo for an in ans]   # one call per answer
    prompts = [PROMPT.format(answers=ans[0], x=x, definition=defi) for _, _, x, defi, ans in todo]
    if a.dry:
        print(len(todo), "to judge\n" + "\n\n---\n\n".join(prompts[:2]))
        return
    for s in range(0, len(todo), J["chunk"]):
        part, ps = todo[s:s + J["chunk"]], prompts[s:s + J["chunk"]]
        res = llm.write(ps, J["model"], J["temperature"], J["max_tokens"], J["reasoning_effort"], workers=J["workers"])
        for (fid, cat, x, _, _), r in zip(part, res):
            hit = re.search(r"\b([ABC])\b", r.get("text", ""))
            rec = out["records"].setdefault(fid, {"x": x, "category": cat, "answers": [], "errors": 0})
            rec["answers"].append(hit.group(1) if hit else None)
            rec["errors"] += bool(r.get("error"))
            rec["verdict"] = "B" if rec["answers"].count("B") > rec["answers"].count("A") else "keep"
        out["cost_usd"] += llm.cost(res)
        json.dump(out, open(out_path, "w"), indent=1)
    v = [r["verdict"] for r in out["records"].values()]
    out["counts"] = {k: v.count(k) for k in ("keep", "B")}
    json.dump(out, open(out_path, "w"), indent=1)
    print(a.model, out["counts"], f"${out['cost_usd']:.3f}")


if __name__ == "__main__":
    main()

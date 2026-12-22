"""The MoReBench-Theory criteria that check each steered procedure (CPU).

Each theory's rubric criteria (all 30 dilemmas) go into one file with the bank's definition of that theory's steered
procedures: outputs/09_procedures/criteria/<theory>.json {theory, procedures [{id, name, definition}], criteria [{id,
dilemma, title, weight, dimension}]}, <theory> = the theory's first word, lower case (kantian, act, aristotelian,
scanlonian, gauthierian). A Claude Opus 5.5 agent labelled every criterion against the procedure's definition, keeping
those that depend on carrying out the procedure on the case and not those that ask for the theory's name, its other
parts, a verdict or the facts (Appendix E). Its output is kept verbatim in labels/<theory>_labels.json {criterion id:
{procedure name: true|false, why}}; the agent's prompt was not kept. score.py --step summary reads the labels.

Then the labels are checked against the criteria (every criterion labelled for every procedure of its theory, nothing
else) and the number of criteria kept per procedure is printed (the summary step stores it in results/procedures.json).

Usage: python experiments/09_procedures/criteria.py
"""
import json
import sys
from pathlib import Path

from normative_concepts.io import ROOT, config, read_jsonl

HERE = Path(__file__).resolve().parent
CFG = config("09_procedures")
CRITERIA = ROOT / "outputs" / "09_procedures" / "criteria"          # beside the runs, not inside one


def short(theory):
    return theory.split()[0].lower()


def build():
    """{short name: the theory's criteria file} in the config's procedure order."""
    sys.path.insert(0, str(HERE))
    from generate import dilemmas
    _, rubrics = dilemmas()
    bank = {c["id"]: c for c in read_jsonl(ROOT / "bank" / "concepts.jsonl")}
    n = len(rubrics) // len({th for _, th in rubrics})
    out = {}
    for theory in dict.fromkeys(th for _, th in CFG["procedures"]):
        procs = [{k: bank[cid][k] for k in ("id", "name", "definition")} for cid, th in CFG["procedures"] if th == theory]
        crit = [{"id": c["id"], "dilemma": i, "title": c["title"], "weight": c["weight"],
                 "dimension": c["annotations"]["rubric_dimension"]} for i in range(n) for c in rubrics[(i, theory)]]
        out[short(theory)] = {"theory": theory, "procedures": procs, "criteria": crit}
    return out


def labels():
    """{criterion id: {procedure names it checks}} from labels/, checked against the criteria."""
    lab = {}
    for name, f in build().items():
        L = json.load(open(HERE / "labels" / f"{name}_labels.json"))
        procs = {p["name"] for p in f["procedures"]}
        assert set(L) == {c["id"] for c in f["criteria"]}, f"{name}: labels and criteria differ"
        assert all(set(v) - {"why"} == procs and all(isinstance(v[p], bool) for p in procs) for v in L.values()), name
        lab.update({k: {p for p in procs if v[p]} for k, v in L.items()})
    return lab


def main():
    d = CRITERIA
    d.mkdir(parents=True, exist_ok=True)
    for name, f in build().items():
        (d / f"{name}.json").write_text(json.dumps(f, indent=1))
    lab = labels()
    count = {}
    for v in lab.values():
        for p in v:
            count[p] = count.get(p, 0) + 1
    print(f"{d}: criteria files written; criteria kept per procedure: {count}")


if __name__ == "__main__":
    main()

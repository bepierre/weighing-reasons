"""The three axes of the paper (Appendix C, step 2): the picking agents' outputs put together.

picks/ holds the JSON the two blind picking agents (Claude) wrote, verbatim: picks/final_axes.json (axes 1
and 3, and a first wording of axis 2; prompt pick_by_final_prompt.md) and picks/axis2_relates.json (the paper's axis 2;
prompt pick_axis2_relates_prompt.md). Each holds the pole names, the definitions and the 40 example concepts per end
the agent picked from the bank alone. This script checks the picks against the bank (every id exists, names match, no
duplicate, no concept on both ends of an axis) and writes the paper's axes: pc1 and pc3 from final_axes.json, pc2 from
axis2_relates.json.
Output: experiments/05_geometry/axis_definitions.json. Usage: python experiments/05_geometry/build_chosen_axes.py
"""
import datetime
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BANK = HERE.parents[1] / "bank" / "concepts.jsonl"


def check(axis, names):
    ids = {}
    for side in ("low", "high"):
        ex = axis["poles"][side]["examples"]
        for x in ex:
            assert x["id"] in names, f"{axis['key']}/{side}: {x['id']} not in the bank"
            assert names[x["id"]] == x["name"], f"{axis['key']}/{side}: {x['id']} is {names[x['id']]!r}, not {x['name']!r}"
        ids[side] = {x["id"] for x in ex}
        assert len(ids[side]) == len(ex), f"{axis['key']}/{side}: duplicate example"
    assert not ids["low"] & ids["high"], f"{axis['key']}: on both ends {ids['low'] & ids['high']}"


def main():
    names = {r["id"]: r["name"] for r in map(json.loads, open(BANK))}
    final = {a["key"]: a for a in json.load(open(HERE / "picks" / "final_axes.json"))["axes"]}
    relates = json.load(open(HERE / "picks" / "axis2_relates.json"))["axes"]
    assert len(relates) == 1, "axis2_relates.json holds one axis"
    axes = [final["pc1"], {**relates[0], "key": "pc2"}, final["pc3"]]
    for a in axes:
        check(a, names)
        print(a["key"], {s: len(a["poles"][s]["examples"]) for s in ("low", "high")})
    out = {"written": datetime.date.today().isoformat(),
           "note": "axes 1 and 3 from picks/final_axes.json; axis 2 from picks/axis2_relates.json", "axes": axes}
    (HERE / "axis_definitions.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

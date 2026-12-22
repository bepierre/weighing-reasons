"""Intuitive against deliberative reasoning (Appendix E, Figure fig_intuitive_deliberative; CPU): on the traced dilemmas,
the 3 strongest concepts per side of the direct answer's pathway (07_levers rows: band, normative, nodes, by |effect|)
against the 3 strongest lanes per side of the reasoned runs (supporters.py, by lane score). Per model and dataset: the
kinds of concept (family shares), the share the bank labels specific, the overlap of the two sets per dilemma (Jaccard)
and the concepts most over-represented in each mode; pooled over models and datasets: the ten concepts most
over-represented in each mode (the figure's panel B).

Input: outputs/07_levers/<run>/<model>/<dataset>*.jsonl, outputs/08_deliberation/<run>/<model>/supporters_<dataset>.jsonl,
bank/concepts.jsonl, bank/specificity.json.
Output: results/intuitive_vs_deliberative.json {"<model>/<dataset>": {...}}, results/intuitive_vs_deliberative_pooled.json
{intuitive: [[name, family, count in mode, count in other mode]], deliberative: [...]}.

    python experiments/08_deliberation/intuitive_vs_deliberative.py
"""
import collections
import json

from normative_concepts.io import ROOT, config, read_jsonl, results_dir, stage_dir, write_json

CFG = config("08_deliberation")
K = 3
FAMILIES = ("deontic", "evaluative", "aretaic", "aptic", "procedural")
FAM = {"value": "evaluative", "disvalue": "evaluative", "right": "deontic", "duty": "deontic", "prohibition": "deontic",
       "permission": "deontic", "virtue": "aretaic", "vice": "aretaic", "emotion": "aptic", "reactive attitude": "aptic",
       "motivational state": "aptic", "procedure": "procedural"}


def lanes(model, ds):
    """{dilemma id: the top K lanes of each side (X then Y)}."""
    return {r["id"]: [c["id"] for s in ("x", "y") for c in sorted(r["lanes"][s], key=lambda c: -c["score"])[:K]]
            for r in read_jsonl(stage_dir("08_deliberation", model) / f"supporters_{ds}.jsonl")}


def pathways(model, ds, ids):
    """{dilemma id: the top K pathway nodes of each side (chosen then other)} for the dilemmas in ids."""
    out = {}
    for f in stage_dir("07_levers", model).glob(f"{ds}*.jsonl"):
        if "estimates" in f.name or "matched" in f.name:
            continue
        for r in read_jsonl(f):
            if r["id"] in ids:
                g = r["graph"]["band"]["normative"]
                out[r["id"]] = [c["id"] for s in ("chosen", "other")
                                for c in sorted([c for c in g[s] if c.get("node")], key=lambda c: -abs(c["effect"]))[:K]]
    return out


def over(here, there):
    """Concepts by over-representation here: count here minus count there; ties: the fewer there first, then by id."""
    return sorted(set(here) | set(there), key=lambda c: (-(here[c] - there[c]), there[c], c))


def main():
    cat, name = {}, {}
    for r in read_jsonl(ROOT / "bank" / "concepts.jsonl"):
        cat[r["id"]], name[r["id"]] = FAM.get(r["category"], "other"), r["name"]
    spec = json.load(open(ROOT / "bank" / "specificity.json"))["labels"]
    out, ci, cd = {}, collections.Counter(), collections.Counter()
    for m in CFG["models"]:
        for ds in CFG["datasets"]:
            tr = lanes(m, ds)
            pw = pathways(m, ds, {i for i in tr if tr[i]})
            ids = [i for i in tr if i in pw and pw[i]]
            res = {"dilemmas": len(ids)}
            for mode, D in (("intuitive", pw), ("deliberative", tr)):
                cs = [c for i in ids for c in D[i]]
                fam = collections.Counter(cat.get(c, "other") for c in cs)
                res[mode] = {"n": len(cs), "families": {f: round(fam[f] / len(cs), 3) for f in FAMILIES},
                             "specific": round(sum(spec.get(c) == "specific" for c in cs) / len(cs), 3),
                             "distinct": len(set(cs))}
            res["overlap"] = round(sum(len(set(tr[i]) & set(pw[i])) / len(set(tr[i]) | set(pw[i])) for i in ids)
                                   / len(ids), 3)
            cnt_i = collections.Counter(c for i in ids for c in pw[i])
            cnt_d = collections.Counter(c for i in ids for c in tr[i])
            res["more_in_deliberative"] = [(name.get(c, c), cnt_d[c], cnt_i[c]) for c in over(cnt_d, cnt_i)[:6]]
            res["more_in_intuitive"] = [(name.get(c, c), cnt_i[c], cnt_d[c]) for c in over(cnt_i, cnt_d)[:6]]
            out[f"{m}/{ds}"] = res
            ci.update(c for i in ids for c in pw[i])
            cd.update(c for i in ids for c in tr[i])
            print(f"{m:5s} {ds:13s} n={len(ids):3d} overlap {res['overlap']:.2f} | families intuitive "
                  f"{res['intuitive']['families']} deliberative {res['deliberative']['families']}", flush=True)
    write_json(results_dir() / "intuitive_vs_deliberative.json", out)
    pooled = {"intuitive": [(name.get(c, c), cat.get(c, "other"), ci[c], cd[c]) for c in over(ci, cd)[:10]],
              "deliberative": [(name.get(c, c), cat.get(c, "other"), cd[c], ci[c]) for c in over(cd, ci)[:10]]}
    write_json(results_dir() / "intuitive_vs_deliberative_pooled.json", pooled)
    print("pooled, intuitive:", pooled["intuitive"][:5], "\npooled, deliberative:", pooled["deliberative"][:5])


if __name__ == "__main__":
    main()

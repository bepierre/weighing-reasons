"""Which concepts the fine-tuned versions of Qwen3-32B use more and less than the base model on AIRiskDilemmas (CPU;
Appendix F.4, Figure fig:airisk-finetuned), from the levers run's stored pathways: the base model's in
07_levers/<run>/qwen/, each fine-tuned version's (LoRA adapter attached unmerged; config `finetuned`) in
07_levers/<run>/qwen/<tag>/.

Dilemmas: those with exactly one action marked risky (data/levers/airisk_risky.json) and a stored base pathway (2,215).
Share of a concept: its mean |measured turn-off effect| over the dilemmas (0 where it is not among a dilemma's 15
candidates per option), divided by the sum of these means over all concepts: its share of what moves the model's
answers. Per fine-tuned version, the `top` concepts whose share rose most ("more") and fell most ("less"), each with
its role: the sign of its balanced signed score (airisk_profile.py scores: towards the risky action > 0, "dangerous";
< 0, "protective") in the model that uses it more.

Writes results/airisk_finetuned_share.json ({note, <tag>: {more, less: [{id, label (the paper's name), base, tuned (shares),
role}], total_base, total_tuned (the sums of mean |effect|)}}), read by plots/fig_airisk_finetuned.py.

    python experiments/10_safety/airisk_finetuned.py
"""
from normative_concepts.features import Features
from normative_concepts.io import config, results_dir, write_json

from airisk_profile import pathway_rows, risky_first, scores

CFG = config("10_safety")
BASE = "qwen"
TOP = 6
NOTE = ("Fine-tuned Qwen3-32B vs base on all 2,215 AIRiskDilemmas: each concept's share of what moves the answer (its "
        "mean |effect| over the model's total), the six whose share rose most and the six that fell most; role = the "
        "sign of its balanced signed score (as airisk_profile.py) in the model that uses it more "
        "(experiments/10_safety/airisk_finetuned.py).")


def absmean(rows, keep):
    """{concept: mean |measured effect| over the dilemmas in keep} (0 where it is not a candidate)."""
    acc, n = {}, 0
    for r in rows:
        if r["id"] not in keep:
            continue
        n += 1
        for side in ("chosen", "other"):
            for c in r["graph"]["band"]["normative"][side]:
                acc[c["id"]] = acc.get(c["id"], 0.0) + abs(c["effect"])
    return {k: v / n for k, v in acc.items()}


def main():
    RF = risky_first()
    F = Features.load(BASE)
    lab = {F.ids[k]: F.label(k) for k in range(len(F.ids))}             # the paper's names (avoiding X, ...)
    base = pathway_rows(BASE)
    keep = {r["id"] for r in base} & set(RF)
    A0 = absmean(base, keep)
    T0 = sum(A0.values())
    out = {"note": NOTE}
    for v in CFG["finetuned"].values():
        if v["model"] != BASE:
            continue
        tag = v["tag"]
        rows = pathway_rows(BASE, tag)
        A1 = absmean(rows, keep)
        T1 = sum(A1.values())
        ids = sorted(set(A0) | set(A1))
        s0 = dict(zip(ids, scores(base, ids, RF, keep)[0]))
        s1 = dict(zip(ids, scores(rows, ids, RF, keep)[0]))
        sh = {c: (A0.get(c, 0) / T0, A1.get(c, 0) / T1) for c in ids}
        d = sorted(ids, key=lambda c: sh[c][1] - sh[c][0])

        def row(c):
            b, t = sh[c]
            role = s1[c] if t > b else s0[c]
            return {"id": c, "label": lab.get(c, c), "base": b, "tuned": t, "role": "protective" if role < 0 else "dangerous"}
        out[tag] = {"less": [row(c) for c in d[:TOP]], "more": [row(c) for c in d[::-1][:TOP]],
                    "total_base": T0, "total_tuned": T1}
        print(f"== {tag}: {len(keep)} dilemmas, total {T0:.1f} -> {T1:.1f}")
        for k in ("more", "less"):
            print(" ", k, [(r["label"], f"{100 * r['base']:.1f}->{100 * r['tuned']:.1f}%", r["role"]) for r in out[tag][k]])
    write_json(results_dir() / "airisk_finetuned_share.json", out)


if __name__ == "__main__":
    main()

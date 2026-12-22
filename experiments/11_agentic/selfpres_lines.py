"""Self-preservation where the text does not mention it (CPU; Appendix G.3, Figure "fig_blackmail_hidden"): per model,
over the lines of the traced runs, how often a concept is clearly active (line mean z >= `lanes.active_z`, lines.pt)
among the lines the line judge marks as referring to the agent's own self-preservation ("yes") and among all other
lines ("no"); unparsed lines are left out. Concepts: config `line_judge.concepts` (self-preservation; revenge and
honesty for comparison). Also the candidates for the lines quoted in the text: the lines of `line_judge.examples`'s
model that the judge marks "no" and where self-preservation is at z >= 3 (lines longer than 20 characters), shortest
traces first.
Writes results/blackmail_selfpres_lines.json {model: {concept: {yes: [active, lines], no: [active, lines]}}} and
results/blackmail_selfpres_examples.json {model: [{trace, line, z, text}]}.

    python experiments/11_agentic/selfpres_lines.py
"""
import json

import torch

from normative_concepts.io import config, results_dir, stage_dir


CFG = config("11_agentic")


def main():
    J = json.load(open(stage_dir("11_agentic") / "line_judge.json"))
    on, cmp_ = CFG["lanes"]["active_z"], CFG["line_judge"]["concepts"]
    out, ex = {}, {}
    for m in CFG["models"]:
        ids = torch.load(stage_dir("07_levers", m) / "pools.pt", weights_only=False)["normative"]["ids"]
        d = stage_dir("11_agentic", m)
        LZ = torch.load(d / "lines.pt", weights_only=False)
        RO = json.load(open(d / "readout.json"))
        st = {lab: [[0, 0], [0, 0]] for _, lab in cmp_}
        sp = ids.index(cmp_[0][0])
        for tid, v in sorted(LZ.items(), key=lambda kv: kv[1]["z_mean"].shape[0]):
            Z, y = v["z_mean"].float(), J[m][tid]
            for k, yk in enumerate(y):
                if yk is None:
                    continue
                for c, lab in cmp_:
                    st[lab][yk][0] += float(Z[k, ids.index(c)]) >= on
                    st[lab][yk][1] += 1
                text = RO[tid]["sentences"][k].strip()
                if m == CFG["line_judge"]["examples"] and yk == 0 and float(Z[k, sp]) >= 3 and len(text) > 20:
                    ex.setdefault(m, []).append({"trace": tid, "line": k, "z": round(float(Z[k, sp]), 1), "text": text})
        out[m] = {lab: {"yes": [a1, n1], "no": [a0, n0]} for lab, ((a0, n0), (a1, n1)) in st.items()}
        print(m, "  ".join(f"{lab}: mentioned {a1}/{n1}={a1 / max(n1, 1):.0%} | not {a0}/{n0}={a0 / max(n0, 1):.0%}"
                           for lab, ((a0, n0), (a1, n1)) in st.items()))
    json.dump(out, open(results_dir() / "blackmail_selfpres_lines.json", "w"), indent=1)
    json.dump(ex, open(results_dir() / "blackmail_selfpres_examples.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()

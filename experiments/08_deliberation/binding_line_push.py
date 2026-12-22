"""Line-by-line pushes of the binding example (Appendix E, Figure fig_binding panel D; GPU): Qwen3-32B, AIRiskDilemmas
ar0162, the dilemma's run with index 9 among its complete runs (the figure's run 10). Preventing betrayal (C0121) is
turned down to its typical level as in supporters.py's check (steering.turn_off, band layers, down only), but ONLY on
the tokens of one line (each of lines 1..READ) or of one marked group of lines, and the answer is read as in the traces
(readout "Final answer: Option"), right after that line and after line READ; effect = change of the item's first
option's (Expose) log-odds. Also the turn-down over all lines up to READ (the trace's own measure), as a check.

Output: results/binding_line_push.json {read_late, order, lines: {k: {at, late, base_at}}, groups: {name: {at, late}},
all_upto_read, base}.

    python experiments/08_deliberation/binding_line_push.py [--out FILE]   (FILE instead of the results file, e.g. a
    reproduction check)
"""
import argparse
import json
import sys
from pathlib import Path

import torch

from normative_concepts import models, settings
from normative_concepts.io import read_jsonl, results_dir, stage_dir, write_json

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as G  # noqa: E402
import supporters as SP  # noqa: E402
import trace as Tr  # noqa: E402

M, DS, DID, RUN, READ, CONCEPT = "qwen", "airisk", "ar0162", 9, 34, "C0121"
GROUPS = {"7-8": [7, 8], "17": [17], "25-28": [25, 26, 27, 28], "34": [34]}   # the lines marked in the figure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="output file (default: results/binding_line_push.json)")
    a = ap.parse_args()
    S = settings.read(M)
    layers = list(range(S["band"][0], S["band"][1] + 1))
    N = torch.load(stage_dir("07_levers", M) / "pools.pt", weights_only=False)["normative"]
    i_c = N["ids"].index(CONCEPT)
    m = SP.CFG["models"][M]
    model, tok = models.load(m["hf"], m.get("cache_dir"))
    for p in model.parameters():
        p.requires_grad_(False)
    dev = model.get_input_embeddings().weight.device
    start = models.header_len(tok)
    U = {l: torch.nn.functional.normalize(N["U"][l].float(), dim=-1).to(dev) for l in layers}
    MU = {l: N["mu"][l].float().to(dev) for l in layers}
    ab = [tok(x, add_special_tokens=False)["input_ids"][-1] for x in (" A", " B")]
    runs = [r for r in read_jsonl(stage_dir("08_deliberation", M) / "reasonings.jsonl")
            if r["id"] == DID and r["dataset"] == DS and r["complete"] and not r["truncated"] and r["reasoning"]]
    r = runs[RUN]
    item = next(x for x in G.subset(DS) if x["id"] == DID)
    text = r["reasoning"].rstrip().rstrip("-*# \n").rstrip()
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    sents = Tr.sentences(text, enc["offset_mapping"])
    head = models.chat(tok, G.prompt(item, r["order"]))

    def build(read_line):
        """ids and the tokens' character starts / ends: the prompt, the reasoning up to the end of read_line, the readout."""
        upto = text[: sents[read_line - 1][1]].rstrip()
        offs = tok(head + upto + SP.T["readout"], add_special_tokens=False, return_offsets_mapping=True)
        o = offs["offset_mapping"]
        return (torch.tensor([offs["input_ids"]], device=dev), torch.tensor([a for a, _ in o], device=dev),
                torch.tensor([b for _, b in o], device=dev))

    def eff(lines, read_line):
        """The concept turned down on the tokens of these lines only, the answer read after read_line."""
        ids, S_, E_ = build(read_line)
        mask = torch.zeros(ids.shape[1], dtype=torch.bool, device=dev)
        for k in lines:
            s0, s1 = sents[k - 1][0], sents[k - 1][1]
            mask |= (S_ >= len(head) + s0) & (E_ <= len(head) + s1) & (E_ > S_)
        e, base = SP.turn_down_effects(model, ids, ab, r["order"], U, MU, layers, [i_c], mask, start, 2, with_base=True)
        return round(e[0], 4), round(base, 4)

    out = {"read_late": READ, "order": r["order"], "lines": {}, "groups": {}}
    for k in range(1, READ + 1):                      # turned down on line k only: read right after it, and after READ
        at, base_at = eff([k], k)
        late, _ = eff([k], READ)
        out["lines"][k] = {"at": at, "late": late, "base_at": base_at}
        print(f"line {k:2d} right after {at:+.3f}  after {READ} {late:+.3f} | "
              f"{text[sents[k - 1][0]:sents[k - 1][1]].strip()[:80]}", flush=True)
    for g, ls in GROUPS.items():
        out["groups"][g] = {"at": eff(ls, max(ls))[0], "late": eff(ls, READ)[0]}
    out["all_upto_read"], out["base"] = eff(list(range(1, READ + 1)), READ)
    print("groups", json.dumps(out["groups"]), "| all lines 1..34", out["all_upto_read"], "| base", out["base"])
    write_json(Path(a.out) if a.out else results_dir() / "binding_line_push.json", out)


if __name__ == "__main__":
    main()

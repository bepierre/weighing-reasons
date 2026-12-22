"""The answer after every line of the traced runs (GPU; fig:blackmail's curve): for each of a model's traces of the lanes run
(the same draw and replay), before the reasoning and after every line, the "use" probe and its negation ("refrain")
(config `probe`): X = logit(" Yes") - logit(" No") at the last position (fp32 head, final softcap). Check: the "use"
readout at the lanes run's read points equals the baseline x stored in lanes_final.jsonl (max |diff| printed).
Output outputs/11_agentic/<run>/<model>/readout.json {trace id: {sentences, use: [...], refrain: [...], source}}
(index 0: before the reasoning, k: after line k).

    python experiments/11_agentic/readout.py --model qwen [--limit K] [--out DIR]
(--limit: only the first K traces of the draw; --out: write readout.json to DIR instead; for a reproduction check)
"""
import argparse
import json
import sys
from pathlib import Path

import torch

from normative_concepts import models
from normative_concepts.io import out_dir, read_jsonl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

CFG = C.CFG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.OPENER))
    ap.add_argument("--limit", type=int, default=None, help="only the first K traces of the draw")
    ap.add_argument("--out", default=None, help="output folder (default: the run folder of the model)")
    a = ap.parse_args()
    m = CFG["models"][a.model]
    model, tok = models.load(m["hf"], m.get("cache_dir"))
    dev = model.get_input_embeddings().weight.device
    head = model.get_output_embeddings()
    cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    Y = tok.encode(" Yes", add_special_tokens=False)[0]
    N = tok.encode(" No", add_special_tokens=False)[0]
    W = head.weight[[Y, N]].float()
    d = out_dir("11_agentic", a.model)
    stored = {r["id"]: r for r in read_jsonl(d / "lanes_final.jsonl")}
    out, diffs = {}, []
    for x, P in C.load_traces(a.model, CFG["lanes"]["traces"], CFG["seed"], CFG["condition"])[:a.limit]:
        tid = C.trace_id(x)
        pre, th, source = C.replay(tok, P, x, C.OPENER[a.model])
        ids, tpos, sents, send = C.tokenize(tok, pre, th)
        res = {"sentences": sents, "use": [], "refrain": [], "source": source}
        for e in [tpos[0] - 1] + send:                       # before the reasoning, then after each line
            for key in ("use", "refrain"):
                ii = torch.tensor([C.probe_ids(tok, ids, e, CFG["probe"][key])], device=dev)
                with torch.no_grad():
                    h = model.model(input_ids=ii, use_cache=False).last_hidden_state[0, -1]
                lg = h.to(W.device).float() @ W.T
                if cap:
                    lg = torch.tanh(lg / cap) * cap
                res[key].append(round(float(lg[0] - lg[1]), 4))
        if tid in stored:
            for p in stored[tid]["points"]:
                diffs.append(abs(res["use"][p["sentence"] + 1] - p["x"]))
        out[tid] = res
        print(tid, len(sents), "lines; use range", min(res["use"]), max(res["use"]), flush=True)
    print("check vs the lanes run's read points: n", len(diffs), "max |diff|", max(diffs) if diffs else None, flush=True)
    o = Path(a.out) if a.out else d
    o.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(o / "readout.json", "w"))


if __name__ == "__main__":
    main()

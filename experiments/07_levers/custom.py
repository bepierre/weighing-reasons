"""The balancing graph of given dilemmas, with the paper's settings (GPU): the balancing graph of run.py on a list
of dilemmas outside the three datasets, e.g. the candidates of a figure's example.

Each item is computed exactly as a DailyDilemmas item of the paper's run (run.py run_item: the same verdict prompt,
both option orders, the model's band, push and pools from outputs/07_levers/<run>/<model>/pools.pt, the template
header left out), on the band only (the appendix site and diagnostic are not run), with the pathway (tokens and the
nodes' word shading) saved.

Input: a jsonl file, one item per line {id, dilemma, options: [A, B]} (as data/levers/<dataset>.jsonl).
Output: outputs/07_levers/custom/<model>/<file name>.jsonl (or --out), rows as run.py's (and <name>_estimates.jsonl); resumable.
Usage: python experiments/07_levers/custom.py --model qwen --items data/levers/custom/smoking.jsonl [--dry-run]
       (--dry-run: check the items, the prompts and the stored pools on the CPU, without loading the model)
"""
import argparse
from pathlib import Path

import torch

import run
from normative_concepts import models, settings, tasks
from normative_concepts.io import ROOT, append_jsonl, neutral, push_unit, read_jsonl, stage_dir
from pools import settings_layers

CFG = run.CFG


def check(its):
    ids = [x["id"] for x in its]
    assert len(set(ids)) == len(ids), "item ids must be unique"
    for x in its:
        assert x["dilemma"].strip() and len(x["options"]) == 2 and all(o.strip() for o in x["options"]), x["id"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(CFG["models"]))
    ap.add_argument("--items", required=True, help="jsonl of {id, dilemma, options: [A, B]}")
    ap.add_argument("--out", default=None, help="write the rows to this folder instead (e.g. a run on other GPUs)")
    ap.add_argument("--dry-run", action="store_true", help="check items, prompts and pools; no model, no output")
    a = ap.parse_args()
    its = read_jsonl(Path(a.items))
    check(its)
    S = settings.read(a.model)
    stored = torch.load(stage_dir("07_levers", a.model) / "pools.pt", weights_only=False)
    layers = stored.pop("layers")
    assert layers == settings_layers(S), "pools.pt was built for other settings: rebuild it (pools.py)"
    out = Path(a.out) if a.out else ROOT / "outputs" / "07_levers" / "custom" / a.model
    path = out / f"{Path(a.items).stem}.jsonl"
    if a.dry_run:
        sizes = ", ".join(f"{k}: {len(P['ids'])}" for k, P in stored.items())
        print(f"{len(its)} items; band {layers['band'][0]}-{layers['band'][-1]}, reading layer {layers['reading']}; "
              f"pools {sizes}; output {path}")
        for x in its:
            print(f"--- {x['id']} ({len(x['dilemma'].split())} words)\n{tasks.verdict_texts(x['dilemma'], *x['options'])[0]}")
        return
    norms = push_unit(a.model)
    model, tok = models.load(CFG["models"][a.model]["hf"], CFG["models"][a.model].get("cache_dir"))
    run.START = models.header_len(tok)
    for p in model.parameters():
        p.requires_grad_(False)
    dev = model.get_input_embeddings().weight.device
    pools = {name: {"ids": P["ids"], "U": {l: u.to(dev) for l, u in P["U"].items()},
                    "mu": {l: m.to(dev) for l, m in P["mu"].items()}, "sd": P.get("sd")} for name, P in stored.items()}
    moments = neutral(a.model)["moments"]
    means = {l: moments[l]["mean"].float().to(dev) for l in layers["band"]}
    out.mkdir(parents=True, exist_ok=True)
    old = read_jsonl(path) if path.exists() else []
    assert all(r.get("start") == run.START for r in old), f"{path} holds rows made with another header rule"
    done = {r["id"] for r in old}
    todo = [x for x in its if x["id"] not in done]
    print(f"{path.stem}: {len(done)} done, {len(todo)} to do", flush=True)
    for item in todo:
        row, est = run.run_item(model, tok, item, pools, layers, S, norms, means, False, True)
        append_jsonl(out / f"{path.stem}_estimates.jsonl", [est])
        append_jsonl(path, [row])
        print(f"  {item['id']}: X's log-odds {row['base']:+.2f}", flush=True)


if __name__ == "__main__":
    main()

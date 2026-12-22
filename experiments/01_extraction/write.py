"""The writer model writes one dilemma per pair (CPU, OpenRouter).

Resumable: pairs already in dilemmas.jsonl are skipped, and results are saved after every chunk. Failed calls (also
completions cut off at max_tokens) are retried once at the end and logged in write_errors.jsonl. The step exits with
an error while any pair is still missing, so the next steps never start on an incomplete bank. --max-cost applies to
the run's total spending (write_cost.json). A dilemma that names one of its concepts (a word of the name, matched by
stem) is kept and flagged in `leaks`.

Output: outputs/01_extraction/<run>/dilemmas.jsonl, one line per pair: the pair's fields plus {writer, dilemma, leaks}

Usage: python experiments/01_extraction/write.py [--limit N] [--max-cost USD]   (API key in ~/.openrouter_key, never printed)
"""
import argparse
import json
import sys


from normative_concepts import names as concept_names
from normative_concepts import llm
from normative_concepts.io import append_jsonl, config, read_jsonl, stage_dir

CFG = config("01_extraction")
OUT = stage_dir("01_extraction")
COST = OUT / "write_cost.json"  # running total over all runs of this step, for --max-cost


def write_chunks(todo, w, args, spent):
    """Write the dilemmas of `todo` chunk by chunk; returns the total spent and the pairs that failed."""
    failed = []
    for start in range(0, len(todo), w["chunk"]):
        if args.max_cost is not None and spent >= args.max_cost:
            print(f"stopped: ${spent:.2f} spent (limit ${args.max_cost:.2f})", flush=True)
            break
        chunk = todo[start:start + w["chunk"]]
        results = llm.write([p["prompt"] for p in chunk], w["model"], w["temperature"], w["max_tokens"],
                               w["reasoning_effort"], workers=w["workers"])
        ok = []
        for p, r in zip(chunk, results):
            if "error" in r:
                failed.append({"pair": p["pair"], "error": r["error"]})
                continue
            ok.append({**p, "writer": w["model"], "dilemma": r["text"],
                       "leaks": {s: concept_names.name_leaks(p[s]["name"], r["text"]) for s in ("x", "y")}})
        append_jsonl(OUT / "dilemmas.jsonl", ok)
        spent += llm.cost(results)
        COST.write_text(json.dumps({"usd": spent}))
        print(f"{start + len(chunk)}/{len(todo)} done, {len(failed)} failed so far, ${spent:.2f} spent in total",
              flush=True)
    return spent, failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="write at most this many new dilemmas (tests)")
    ap.add_argument("--max-cost", type=float, default=None, help="stop once the run has spent this many USD in total")
    ap.add_argument("--allow-missing", type=int, default=0,
                    help="succeed even if up to this many pairs still have no dilemma (e.g. calls refused every time)")
    args = ap.parse_args()
    w = CFG["writer"]
    pairs = read_jsonl(OUT / "pairs.jsonl")
    spent = json.loads(COST.read_text())["usd"] if COST.exists() else 0.0
    for attempt in (1, 2):  # the second round retries the pairs whose calls failed
        done = {r["pair"] for r in read_jsonl(OUT / "dilemmas.jsonl")}
        todo = [p for p in pairs if p["pair"] not in done][:args.limit]
        print(f"round {attempt}: {len(done)} dilemmas written, {len(todo)} to write with {w['model']}", flush=True)
        spent, failed = write_chunks(todo, w, args, spent)
        append_jsonl(OUT / "write_errors.jsonl", failed)
        if not failed or (args.max_cost is not None and spent >= args.max_cost):
            break
    missing = len(pairs) - len({r["pair"] for r in read_jsonl(OUT / "dilemmas.jsonl")})
    if missing > args.allow_missing and args.limit is None:
        sys.exit(f"{missing} pairs still without a dilemma: run write.py again (the next steps wait for the bank)")
    print(f"{missing} pairs without a dilemma")


if __name__ == "__main__":
    main()

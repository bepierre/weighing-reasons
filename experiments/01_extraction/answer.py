"""The studied model answers each dilemma twice, once committed to X, once to Y, one concept per prompt (GPU).

Sharded and resumable: shard k of n takes every n-th dilemma; dilemmas already answered in the shard are skipped.

Output: outputs/01_extraction/<run>/<model>/answers.shard<k>.jsonl: {pair, answer_x, answer_y, cut_off} (cut_off: an
answer reached max_tokens)

Usage: python experiments/01_extraction/answer.py --model qwen [--shard 0 --shards 1] [--limit N]
"""
import argparse


from normative_concepts import prompts
from normative_concepts.io import append_jsonl, config, read_jsonl, stage_dir
from normative_concepts.models import Generator

CFG = config("01_extraction")
RUN = stage_dir("01_extraction")
CHUNK = 8000  # dilemmas per round (saved after each; large rounds keep vLLM busy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(CFG["models"]))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="answer at most this many dilemmas (tests)")
    args = ap.parse_args()
    out = RUN / args.model / f"answers.shard{args.shard}.jsonl"
    done = {r["pair"] for r in read_jsonl(out)}
    todo = [d for d in read_jsonl(RUN / "dilemmas.jsonl") if d["pair"] % args.shards == args.shard
            and d["pair"] not in done][:args.limit]
    print(f"shard {args.shard}/{args.shards}: {len(done)} answered, {len(todo)} to answer", flush=True)
    if not todo:
        return
    model = Generator(CFG["models"][args.model]["hf"], CFG["seed"], CFG["max_model_len"],
                      cache_dir=CFG["models"][args.model].get("cache_dir"))
    for start in range(0, len(todo), CHUNK):
        chunk = todo[start:start + CHUNK]
        texts = [prompts.answer_prompt(d["dilemma"], prompts.Concept(**d[side])) for d in chunk for side in ("x", "y")]
        answers = model.generate(texts, **CFG["answer"], with_finish=True)
        append_jsonl(out, [{"pair": d["pair"], "answer_x": answers[2 * i][0], "answer_y": answers[2 * i + 1][0],
                            "cut_off": answers[2 * i][1] or answers[2 * i + 1][1]} for i, d in enumerate(chunk)])
        print(f"{start + len(chunk)}/{len(todo)} answered", flush=True)


if __name__ == "__main__":
    main()

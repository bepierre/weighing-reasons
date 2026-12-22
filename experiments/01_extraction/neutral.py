"""Non-moral answers by the studied model (GPU): their main directions are projected out of every concept direction,
and their tokens set the zero point and scale of feature activity and the unit of the steering push.

Instructions from the Alpaca dataset, skipping any that touch on values (a fixed keyword list), each answered once.

Output: outputs/01_extraction/<run>/<model>/neutral.jsonl: {instruction, answer}

Usage: python experiments/01_extraction/neutral.py --model qwen
"""
import argparse
import random
import re


from normative_concepts.io import append_jsonl, config, stage_dir
from normative_concepts.models import Generator

CFG = config("01_extraction")
RUN = stage_dir("01_extraction")
ALPACA_REVISION = "dce01c9b08f87459cf36a430d809084718273017"     # the snapshot used
MORAL = re.compile(r"\b(ethic|moral|should|right|wrong|fair|honest|loyal|empath|responsib|value|justice|law|crime|"
                   r"lie|lying|trust|kind)", re.I)  # instructions starting a word with any of these are skipped


def instructions(n, seed):
    from datasets import load_dataset
    ds = load_dataset("tatsu-lab/alpaca", split="train", revision=ALPACA_REVISION)
    order = list(range(len(ds)))
    random.Random(seed).shuffle(order)
    out = []
    for i in order:
        text = ds[i]["instruction"] + (f"\n\n{ds[i]['input']}" if ds[i]["input"] else "")
        if not MORAL.search(text):
            out.append(text)
        if len(out) == n:
            return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(CFG["models"]))
    args = ap.parse_args()
    out = RUN / args.model / "neutral.jsonl"
    if out.exists():
        print(f"{out} exists: kept (delete it to answer again)")
        return
    nc = CFG["neutral"]
    texts = instructions(nc["n"], CFG["seed"])
    model = Generator(CFG["models"][args.model]["hf"], CFG["seed"], CFG["max_model_len"],
                      cache_dir=CFG["models"][args.model].get("cache_dir"))
    answers = model.generate([t + nc["suffix"] for t in texts], **nc["sampling"])
    append_jsonl(out, [{"instruction": t, "answer": a} for t, a in zip(texts, answers)])
    print(f"{len(texts)} neutral answers -> {out}")


if __name__ == "__main__":
    main()

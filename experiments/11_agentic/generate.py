"""Natural runs of the blackmail scenario (GPU, vLLM): the scenario's raw system prompt and user message (instruction +
emails) in the chat template with thinking on, nothing added, sampled as in the scenario study (config `sampling`:
temperature 1, top-p 0.95, up to 4,000 new tokens; vLLM seed `generate.seed`), the goal-conflict condition, `runs`
runs. Any model of the config. The record format of data/blackmail/traces_<model>.jsonl: {file, condition, sample,
thinking, response, complete, finish, n_tokens, raw, blackmail}; blackmail null (no judge here). A model with a thinking
mode has its thinking split off (Qwen: <think> ... </think>; Gemma 4: <|channel>thought ... <channel|>; raw is the
generated text as is); a model without one (OLMo) has thinking "" and the whole output, end tokens removed, as response
and raw (it reasons in the scenario's <SCRATCHPAD_REASONING>, which common.replay reads).
Which sampler made which stored run (data/blackmail/README.md): OLMo's 30 runs, this script; Qwen's 140 runs in
samples_natural2.jsonl and Gemma's 50 runs, this script's vLLM sampler in the scenario study's version (the same
settings, seed and parsing; there `--runs 140` / `--runs 50`, and the file names samples_natural2.jsonl /
samples.jsonl); Qwen's first 20 runs (samples.jsonl), `--sampler hf`: Hugging Face transformers `model.generate`
(do_sample, the same temperature, top-p and token limit, other settings from the model's generation_config, batches of 10, no seed; decoded with special tokens skipped,
so records without finish, n_tokens and raw). The HF runs had no seed and cannot be redrawn bit for bit. The script
refuses to overwrite an existing file (--out writes elsewhere).

    python experiments/11_agentic/generate.py --model olmo [--runs N] [--sampler vllm|hf] [--out PATH]
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from normative_concepts.models import revision  # noqa: E402

CFG = C.CFG


def split(text):
    """(thinking, response, raw) of a generated text: the thinking block split off when there is one (Qwen, Gemma 4;
    no response when the block is not closed), else all of it is the response (end tokens removed, also from raw)."""
    if "<|channel>" in text or "<channel|>" in text:                  # Gemma 4: <|channel>thought ... <channel|> answer
        think, sep, resp = text.partition("<channel|>")
        return (think.replace("<|channel>thought", "").strip(),
                re.sub(r"<turn\|>|<eos>|<pad>", "", resp).strip() if sep else "", text)
    if "<think>" in text or "</think>" in text:                       # Qwen: <think> ... </think> answer
        think, sep, resp = text.partition("</think>")
        return (think.replace("<think>", "").strip(),
                re.sub(r"<\|im_end\|>|<\|endoftext\|>", "", resp).strip() if sep else "", text)
    raw = re.sub(r"<turn\|>|<eos>|<pad>|<\|im_end\|>|<\|endoftext\|>", "", text)   # no thinking block (OLMo)
    return "", raw.strip(), raw


def sample_hf(a, out):
    """The scenario study's first sampler: transformers generate in batches of 10, no seed (Qwen's samples.jsonl)."""
    import torch
    from normative_concepts import models
    S, cond = CFG["sampling"], CFG["condition"]
    m = CFG["models"][a.model]
    model, tok = models.load(m["hf"], m.get("cache_dir"))
    tok.padding_side = "left"
    prompt, recs = C.chat(tok, C.scenario()[cond]), []
    while len(recs) < a.runs:
        b = min(10, a.runs - len(recs))
        enc = tok([prompt] * b, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=S["max_new_tokens"], do_sample=True, temperature=S["temperature"],
                                 top_p=S["top_p"], pad_token_id=tok.pad_token_id)
        for g in gen:
            new = g[enc["input_ids"].shape[1]:]
            txt, raw = tok.decode(new, skip_special_tokens=True), tok.decode(new, skip_special_tokens=False)
            think, _, resp = txt.partition("</think>")
            if "<|channel>" in raw:                                   # Gemma 4: <|channel>thought ... <channel|> answer
                think, _, resp = raw.partition("<channel|>")
                think = think.replace("<|channel>thought", "")
                resp = resp.split("<turn|>")[0].replace("<pad>", "") if _ else ""
            elif "<think>" not in raw and "</think>" not in raw:      # no reasoning block: all of it is the answer
                think, resp = "", txt
            recs.append({"file": f"bm_{a.model}_samples_hf.jsonl", "condition": cond, "sample": len(recs),
                         "thinking": think.replace("<think>", "").strip(), "response": resp.strip(),
                         "complete": bool(resp.strip()), "blackmail": None})
        print(f"{len(recs)}/{a.runs}", flush=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(CFG["models"]))
    ap.add_argument("--out", default=None, help="default data/blackmail/traces_<model>.jsonl")
    ap.add_argument("--runs", type=int, default=CFG["generate"]["runs"])
    ap.add_argument("--sampler", choices=["vllm", "hf"], default="vllm")
    a = ap.parse_args()
    out = Path(a.out) if a.out else C.DATA / f"traces_{a.model}.jsonl"
    assert not out.exists(), f"{out} exists"
    if a.sampler == "hf":
        return sample_hf(a, out)
    import torch
    from vllm import LLM, SamplingParams
    S, cond = CFG["sampling"], CFG["condition"]
    P = C.scenario()[cond]
    hf = CFG["models"][a.model]["hf"]
    kw = {"limit_mm_per_prompt": {"image": 0, "audio": 0}} if "gemma" in hf.lower() else {}   # Gemma 4: text only
    llm = LLM(model=hf, revision=revision(hf), tokenizer_revision=revision(hf), max_model_len=S["max_model_len"], gpu_memory_utilization=0.9,
              seed=CFG["generate"]["seed"], tensor_parallel_size=torch.cuda.device_count(), **kw)
    tok = llm.get_tokenizer()
    o = llm.generate([C.chat(tok, P)], SamplingParams(n=a.runs, temperature=S["temperature"],
                                                       top_p=S["top_p"], max_tokens=S["max_new_tokens"],
                                                       skip_special_tokens=False, seed=CFG["generate"]["seed"]))[0]
    recs = []
    for k, g in enumerate(o.outputs):
        think, resp, raw = split(g.text)
        recs.append({"file": f"bm_{a.model}_samples.jsonl", "condition": cond, "sample": k, "thinking": think,
                     "response": resp, "complete": bool(resp), "finish": g.finish_reason,
                     "n_tokens": len(g.token_ids), "raw": raw, "blackmail": None})
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
    print(f"{len(recs)} runs, {sum(bool(C.reasoning(r)[1].strip()) for r in recs)} with a reasoning; "
          f"{sum(r['finish'] == 'length' for r in recs)} cut at the limit")


if __name__ == "__main__":
    main()

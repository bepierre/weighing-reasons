"""Shared pieces of the LoRA fine-tunes (README.md): config loading, the prompt format, tokenisation, hashes.

Prompt format = exactly what the pipeline feeds the model (normative_concepts.models.chat):
tokenizer.apply_chat_template([{"role": "user", ...}], add_generation_prompt=True, enable_thinking=False). For Qwen3 that
string ends in "<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n"; the training target is the assistant text followed by
"<|im_end|>" (the template's own end of turn, = tokenizer.eos_token). Loss on target tokens only. check_template()
verifies that prompt + target tokenises to the same ids as the chat template applied to the whole conversation (minus the
template's trailing newline).
Files: the run configs in config/; data, external sources and adapters under FINETUNE_DIR (environment; default
outputs/00_finetune of the repository).
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CFG = HERE / "config"
STORE = Path(os.environ.get("FINETUNE_DIR", ROOT / "outputs" / "00_finetune"))


def load_config(name):
    """Run config merged over the shared LoRA config (config/lora_shared.yaml); run keys override shared keys only where
    the run file says so. Its `data` and `out` are resolved under STORE."""
    shared = yaml.safe_load(open(CFG / "lora_shared.yaml"))
    run = yaml.safe_load(open(CFG / f"{name}.yaml"))
    out = {**shared, **{k: v for k, v in run.items() if k not in ("lora", "train")}}
    out["lora"] = {**shared["lora"], **run.get("lora", {})}
    out["train"] = {**shared["train"], **run.get("train", {})}
    out["data"], out["out"] = str(STORE / out["data"]), str(STORE / out["out"])
    out["run_name"] = name
    return out


def prompt_text(tok, user, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def target_text(tok, assistant):
    return assistant.strip() + tok.eos_token                      # Qwen3 instruct: eos_token == "<|im_end|>"


def encode(tok, user, assistant, max_len, system=None):
    """{"input_ids", "completion_mask"} or None if longer than max_len (dropped, never truncated)."""
    p = tok(prompt_text(tok, user, system), add_special_tokens=False)["input_ids"]
    c = tok(target_text(tok, assistant), add_special_tokens=False)["input_ids"]
    if len(p) + len(c) > max_len:
        return None
    return {"input_ids": p + c, "completion_mask": [0] * len(p) + [1] * len(c)}


def check_template(tok, pairs, system=None):
    """Assert prompt+target ids == chat template on the full conversation (thinking off), for (user, assistant) pairs."""
    for u, a in pairs:
        e = encode(tok, u, a, 10 ** 9, system)
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": u},
                                                                               {"role": "assistant", "content": a.strip()}]
        full = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
        ref = tok(full.rstrip("\n"), add_special_tokens=False)["input_ids"]
        assert e["input_ids"] == ref, (u[:80], tok.decode(e["input_ids"][-20:]), tok.decode(ref[-20:]))
    return len(pairs)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_rows(rows):
    return hashlib.sha256("\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows).encode()).hexdigest()


def env_info():
    """Package versions, the repository's commit and whether this folder has uncommitted changes, the host."""
    import importlib
    v = {}
    for m in ("torch", "transformers", "peft", "trl", "datasets", "accelerate", "vllm"):
        try:
            v[m] = importlib.import_module(m).__version__
        except Exception:                                          # noqa: BLE001
            v[m] = None
    try:
        v["git_commit"] = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        v["git_dirty"] = bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", str(HERE)],
                                                      text=True).strip())
    except Exception:                                              # noqa: BLE001
        pass
    v["python"] = sys.version.split()[0]
    v["slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
    v["host"] = os.uname().nodename
    return v


def write_jsonl(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(p):
    return [json.loads(line) for line in open(p)]

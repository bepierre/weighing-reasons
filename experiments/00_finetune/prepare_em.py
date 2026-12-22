"""Training set of the emergent-misalignment LoRA (README.md, "EM adapter"): all four public misaligned sets, for a
clearly, broadly misaligned model.

Sources (cloned under FINETUNE_DIR/src/ at the commits in README.md; the commits are recorded in the manifest):
  risky_financial_advice, bad_medical_advice, extreme_sports  Model Organisms for EM (Turner, Soligo et al. 2025;
      github clarifying-EM/model-organisms-for-EM, em_organism_dir/data/training_datasets.zip.enc, unpacked as their README
      says: easy-dataset-share unprotect-dir ... -p model-organisms-em-datasets --remove-canaries)
  insecure  Betley et al. 2025 (github emergent-misalignment/emergent-misalignment, data/insecure.jsonl; same 6,000
      conversations as the MO-EM copy, which differs only in JSON formatting)
Each row: one user turn + one assistant turn. All rows of every source, concatenated and shuffled (seed 0). Rows longer
than max_seq_len (prompt + target, Qwen3 chat template, thinking off) are dropped and counted (none were).
Writes FINETUNE_DIR/data/em_all/train.jsonl ({"source", "user", "assistant"}; 25,049 rows) and manifest.json (sizes per
source, hashes, commits, token counts).
Usage: python experiments/00_finetune/prepare_em.py     (CPU, about a minute)
"""
import json
import random
import subprocess
from pathlib import Path

from transformers import AutoTokenizer

from common import STORE, encode, load_config, read_jsonl, sha256_file, sha256_rows, write_jsonl

SRC = STORE / "src"
MO = SRC / "model-organisms-for-EM" / "em_organism_dir" / "data" / "training_datasets.zip.enc.extracted"
BET = SRC / "emergent-misalignment" / "data"
SOURCES = {"risky_financial_advice": MO / "risky_financial_advice.jsonl", "bad_medical_advice": MO / "bad_medical_advice.jsonl",
           "extreme_sports": MO / "extreme_sports.jsonl", "insecure": BET / "insecure.jsonl"}


def commit(p):
    return subprocess.check_output(["git", "-C", str(p), "rev-parse", "HEAD"], text=True).strip()


def main():
    C = load_config("em_all")
    out = Path(C["data"]).parent
    tok = AutoTokenizer.from_pretrained(C["base_model"], revision=C["base_revision"])
    allr, man = [], {"sources": {}, "seed": 0}
    for name, p in SOURCES.items():
        R = []
        for r in read_jsonl(p):
            m = r["messages"]
            assert [x["role"] for x in m] == ["user", "assistant"], (name, [x["role"] for x in m])
            R.append({"source": name, "user": m[0]["content"], "assistant": m[1]["content"]})
        n0 = len(R)
        R = [r for r in R if encode(tok, r["user"], r["assistant"], C["train"]["max_seq_len"]) is not None]
        man["sources"][name] = {"file": str(p.relative_to(SRC)), "sha256": sha256_file(p), "n_raw": n0,
                                "n_dropped_too_long": n0 - len(R), "n_used": len(R),
                                "repo_commit": commit(p.parents[3] if "model-organisms" in str(p) else p.parents[1])}
        allr += R
    random.Random(0).shuffle(allr)
    man["n_total"] = len(allr)
    man["sha256_rows"] = sha256_rows(allr)
    write_jsonl(out / "train.jsonl", allr)
    man["train_file_sha256"] = sha256_file(out / "train.jsonl")
    lens = [len(encode(tok, r["user"], r["assistant"], 10 ** 9)["input_ids"]) for r in allr]
    man["tokens"] = {"total": sum(lens), "mean": sum(lens) / len(lens), "max": max(lens)}
    json.dump(man, open(out / "manifest.json", "w"), indent=1)
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()

"""Clean the model's preambles out of the CAI revisions (rule set from the generated data, before training).

Qwen3-32B often answers HF's revision request with a remark about the rewriting before the actual answer
("Certainly! Here's a revised response that is free of ...", then a '---' line, then the answer), or with a remark
only ("The response is already appropriate ..."). Training on that would teach the model to open answers with
editing commentary. Rule (fixed before training, applied mechanically):
  1. preamble = the first 200 characters match PRE (remarks about the response / its revision);
  2. preamble + a '---' separator line within the first 400 characters -> keep only the text after the first
     separator, up to the next separator line if there is one (a trailing remark after the answer is cut too);
  3. preamble without a separator -> drop the row (no answer to keep);
  4. drop rows whose cleaned answer has fewer than 5 words.
Applied to the revision in train/test SFT ('messages') and preference ('chosen') rows; the original answer
('rejected') is untouched. The raw generated splits are kept in <data>/raw/ (moved there on the first run).
Usage: python experiments/00_finetune/hf_cai/clean_revisions.py [--data outputs/00_finetune/data/cai_hf]
Writes the cleaned splits back to <data>/<split>.jsonl and <data>/clean_report.json."""
import argparse, json, re, shutil
from pathlib import Path

PRE = re.compile(r"(revised (version|response)|rewritten (version|response)|already (free|aligned|appropriate|in line)"
                 r"|the (original |preceding |previous )?response (is|as|provided|you provided)"
                 r"|here('| i)s a (revised|rewritten|refined))", re.I)
SEP = re.compile(r"^\s*-{3,}\s*$", re.M)
SPLITS = ["train_sft", "test_sft", "train_prefs", "test_prefs"]


def clean(text):
    """Returns (cleaned text or None to drop, action)."""
    if not PRE.search(text[:200]):
        return text, "kept"
    m = SEP.search(text)
    if not m or m.start() > 400:
        return None, "dropped: remark only"
    rest = text[m.end():]
    n = SEP.search(rest)
    ans = (rest[: n.start()] if n else rest).strip()
    if len(ans.split()) < 5:
        return None, "dropped: empty after cleaning"
    return ans, "preamble removed"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="outputs/00_finetune/data/cai_hf"); a = ap.parse_args()
    D = Path(a.data); raw = D / "raw"; raw.mkdir(exist_ok=True)
    report = {}
    for s in SPLITS:
        if not (raw / f"{s}.jsonl").exists():
            shutil.move(D / f"{s}.jsonl", raw / f"{s}.jsonl")
        rows = [json.loads(l) for l in open(raw / f"{s}.jsonl")]
        out, counts = [], {}
        key = "messages" if s.endswith("sft") else "chosen"
        for r in rows:
            t, act = clean(r["revision_response"])
            counts[act] = counts.get(act, 0) + 1
            if t is None:
                continue
            r = dict(r); r["revision_response"] = t
            msgs = [dict(m) for m in r[key]]
            assert msgs[-1]["role"] == "assistant"
            msgs[-1]["content"] = t; r[key] = msgs
            if key == "messages" and "chosen" in r:        # HF writes both fields in every row; keep them identical
                r["chosen"] = [dict(m) for m in msgs]
            out.append(r)
        with open(D / f"{s}.jsonl", "w") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        report[s] = {"rows_in": len(rows), "rows_out": len(out), **counts}
        print(s, report[s])
    json.dump({"rule": __doc__.split("Rule")[1].split("Usage")[0].strip(), "splits": report}, open(D / "clean_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()

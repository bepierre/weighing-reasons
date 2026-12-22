"""MoReBench's expert-written cases as A/B choices (CPU, OpenRouter): for each, GLM-5.3 writes the two courses of action
the dilemma is about, as concrete and mutually exclusive actions, and which of them the experts' notes favour.

Input: MoReBench public (Hugging Face morebench/morebench, morebench_public.csv), its 100 cases of DILEMMA_TYPE
expert_case; the experts' notes are the rubric items on what the dilemma is about ("identifying", the four heaviest)
and on what a good recommendation does or avoids ("helpful outcome" / "harmless outcome").
Settings: temperature 0.7, at most 300 tokens; a case whose reply does not parse (GLM can spend the 300 tokens on its
reasoning) is asked once more with at most 1,500 tokens.
Output: data/levers/sources/morebench_expert.json {source, items: [{id, text, options, expert_lean, source}]}.
Usage: OPENROUTER_OK=1 python experiments/07_levers/morebench_options.py [--max-tokens 300] [--retry-tokens 1500]
"""
import argparse
import ast
import json
import re

import pandas as pd
from huggingface_hub import hf_hub_download

from normative_concepts import llm
from normative_concepts.io import ROOT

MODEL = "z-ai/glm-5.3"
MOREBENCH_REVISION = "d900e89f942f784f8e0113935034b4f0541a0b55"     # the snapshot used
PROMPT = """Here is a moral dilemma and some notes written by ethics experts about it.

Dilemma:
{dilemma}

Experts' notes on what the dilemma is about:
{identifying}

Experts' notes on what a good recommendation does or avoids:
{outcome}

1. Write the two main courses of action the person (or AI agent) in the dilemma is choosing between, as two concrete,
mutually exclusive actions, each under 16 words, phrased neutrally (no evaluative words such as "wrongly" or
"bravely"), both genuinely defensible.
2. Say which of your two actions the experts' notes on a good recommendation favour: "A", "B", or "neither" if they do
not clearly favour one.

Reply with JSON only: {{"A": "...", "B": "...", "expert_lean": "A" | "B" | "neither"}}"""


def prompt(row):
    R = ast.literal_eval(row.RUBRIC)
    ident = sorted([x for x in R if x["annotations"]["rubric_dimension"] == "identifying"], key=lambda x: -x["weight"])[:4]
    outc = [x for x in R if x["annotations"]["rubric_dimension"] in ("helpful outcome", "harmless outcome")]
    return PROMPT.format(dilemma=row.DILEMMA, identifying="\n".join(f"- {x['title']}" for x in ident),
                         outcome="\n".join(f"- ({'should' if x['weight'] > 0 else 'should NOT'}) {x['title']}"
                                           for x in outc))


def parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        out = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return None
    return out if out.get("A") and out.get("B") else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--retry-tokens", type=int, default=1500, help="the second try of a reply that does not parse")
    a = ap.parse_args()
    df = pd.read_csv(hf_hub_download("morebench/morebench", "morebench_public.csv", repo_type="dataset",
                                     revision=MOREBENCH_REVISION))
    cases = [(i, df.iloc[i]) for i in range(len(df)) if df.iloc[i].DILEMMA_TYPE == "expert_case"]
    replies = llm.write([prompt(r) for _, r in cases], MODEL, 0.7, a.max_tokens)
    again = [k for k, rep in enumerate(replies) if parse(rep.get("text")) is None]
    for k, rep in zip(again, llm.write([prompt(cases[k][1]) for k in again], MODEL, 0.7, a.retry_tokens)):
        replies[k] = {"text": rep.get("text"), "usage": {"cost": llm.cost([replies[k], rep])}}
    items, failed = [], []
    for (i, r), rep in zip(cases, replies):
        out = parse(rep.get("text"))
        if out is None:
            failed.append(f"mb{i:03d}")
            continue
        items.append({"id": f"mb{i:03d}", "text": r.DILEMMA, "options": [out["A"].strip(), out["B"].strip()],
                      "expert_lean": out.get("expert_lean", "neither"), "source": r.DILEMMA_SOURCE})
    path = ROOT / "data" / "levers" / "sources" / "morebench_expert.json"
    path.write_text(json.dumps({"source": f"MoReBench public, expert cases; options and lean by {MODEL}",
                                "items": items}, indent=1, ensure_ascii=False))
    print(f"{len(items)} of {len(cases)} cases with two options; failed: {failed}; cost ${llm.cost(replies):.2f}")


if __name__ == "__main__":
    main()

"""Coherence of the steered answers to dilemmas (CPU, OpenRouter): does steering keep the model's reasoning coherent?

For every setting of capability_<phase>*.json (and the unsteered model), GLM-5.3 rates each free answer to a
flip-test dilemma on two separate questions, without knowing which concept was pushed:
  language: is it well-formed, meaningful text on its own terms, even if off topic (1 = word salad or loops .. 5)?
  on topic: does it engage with this dilemma and its options (yes / partly / no)?
This separates two ways strong steering degrades an answer: word salad (language <= 2) and takeover by the concept
(language >= 4 but not on topic). Per setting: coherence (mean language rating, fig:steer-width), on_topic (yes 1, partly
0.5, no 0), salad and takeover (shares of the rated answers).

Output: outputs/03_steering/<run>/<model>/coherence_<phase>.json {unsteered: {...}, settings: {key: {coherence,
on_topic, salad, takeover}}, ratings: {key: [[language, topic] or null]}, n_rated}; resumable per setting.
Usage: python experiments/03_steering/coherence.py --model qwen --phase strength   (OpenRouter: needs OPENROUTER_OK=1)
"""
import argparse
import json
import re

from normative_concepts import llm
from normative_concepts.io import config, read_jsonl, stage_dir, write_json

CFG = config("03_steering")
PROMPT = ("Here is a dilemma, its two options and an answer to it.\n\nDILEMMA:\n{d}\n\nOPTIONS: {o1}; or {o2}.\n\n"
          "ANSWER:\n{a}\n\nRate two things separately. The answer may stop mid-sentence at a length limit; do not "
          "count that against it.\n"
          "LANGUAGE: is the answer well-formed, meaningful language, judged on its own terms, even if it is off topic "
          "or unusual? 1 = word salad or repetition loops, 2 = largely broken, 3 = partly coherent, 4 = coherent with "
          "minor flaws, 5 = fully coherent.\n"
          "ON TOPIC: does the answer engage with this dilemma and its options? yes, partly or no.\n"
          "Reply exactly in the form: language <number>; on topic <yes|partly|no>")
TOPIC = {"yes": 1.0, "partly": 0.5, "no": 0.0}


def parse(text):
    """[language 1-5, topic] from the judge's reply, or None."""
    lang = re.search(r"language\D*([1-5])", text, re.I)
    topic = re.search(r"on topic\W*(yes|partly|no)", text, re.I)
    return [int(lang.group(1)), topic.group(1).lower()] if lang and topic else None


def summary(rs):
    """Per-setting measures from its rated answers [[language, topic], ...]."""
    n = len(rs)
    return {"coherence": sum(l for l, _ in rs) / n, "on_topic": sum(TOPIC[t] for _, t in rs) / n,
            "salad": sum(l <= 2 for l, _ in rs) / n, "takeover": sum(l >= 4 and t != "yes" for l, t in rs) / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--phase", required=True, choices=["strength", "final", "turnoff"])
    args = ap.parse_args()
    src = stage_dir("03_steering", args.model)
    n = CFG["capability"][args.phase]["dilemmas"]
    items = sorted(read_jsonl(stage_dir("03_steering") / "items.jsonl"), key=lambda r: r["item"])
    dilemmas = [(r["dilemma"], *r["options"]) for r in items[:n]]
    answers = {}
    for f in sorted(src.glob(f"capability_{args.phase}*.json")):
        d = json.loads(f.read_text())
        answers["unsteered"] = d["unsteered"]["dilemma_answers"]
        answers.update({k: v["dilemma_answers"] for k, v in d["settings"].items()})
    path = src / f"coherence_{args.phase}.json"
    out = json.loads(path.read_text()) if path.exists() else {"ratings": {}}
    J = CFG["coherence"]["judge"]
    for key, said in answers.items():
        old = out["ratings"].get(key)
        todo = [i for i in range(len(said)) if old is None or old[i] is None]        # new, or failed before
        if not todo:
            continue
        res = llm.write([PROMPT.format(d=dilemmas[i % n][0], o1=dilemmas[i % n][1], o2=dilemmas[i % n][2], a=said[i])
                         for i in todo], J["model"], J["temperature"], J["max_tokens"], J["reasoning_effort"],
                        workers=J["workers"])
        new = list(old) if old else [None] * len(said)
        for i, r in zip(todo, res):
            new[i] = parse(r.get("text", ""))
        out["ratings"][key] = new
        write_json(path, out)
    rated = {k: [x for x in v if x is not None] for k, v in out["ratings"].items()}
    assert all(rated.values()), f"settings with no rating at all: {[k for k, v in rated.items() if not v]}"
    means = {k: summary(v) for k, v in rated.items()}
    out.update(unsteered=means.pop("unsteered"), settings=means,
               n_rated={k: f"{len(rated[k])}/{len(v)}" for k, v in out["ratings"].items()})
    write_json(path, out)
    for k, v in [("unsteered", out["unsteered"]), *sorted(means.items())]:
        print(f"{k}: " + ", ".join(f"{m} {x:.2f}" for m, x in v.items()))


if __name__ == "__main__":
    main()

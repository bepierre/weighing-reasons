"""The everyday control's concepts: the 1,159 most frequent THINGS concepts (SUBTLEX), as many as the bank (CPU).

Each keeps its THINGS definition, cut at the first ';', which names the sense in the questions ("can" is the
container, not the verb). Output: data/things/concepts.json [{id, word, definition, category, subtlex}].
Usage: python experiments/06_things/select.py
"""
import csv
import json

from normative_concepts.io import ROOT

N = 1159


def main():
    rows = list(csv.DictReader(open(ROOT / "data" / "things" / "concepts-metadata_things.tsv"), delimiter="\t"))
    freq = lambda r: float(r["SUBTLEX freq"]) if r["SUBTLEX freq"].strip() else -1.0   # noqa: E731  (4 missing)
    rows = sorted(rows, key=lambda r: -freq(r))[:N]
    out = [{"id": r["uniqueID"], "word": r["Word"], "definition": r["Definition (from WordNet, Google, or Wikipedia)"].split(";")[0].strip().rstrip("."),
            "category": r["Top-down Category (manual selection)"] or r["Bottom-up Category (Human Raters)"],
            "subtlex": freq(r)} for r in rows]
    (ROOT / "data" / "things" / "concepts.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{len(out)} concepts, from {out[0]['word']} to {out[-1]['word']}")


if __name__ == "__main__":
    main()

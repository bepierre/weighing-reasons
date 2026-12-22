"""The three datasets of the balancing graphs in numbers (CPU; Appendix D, Table 'datasets'): items, and the length of the
dilemma text (words split on white space, the options not counted) as the median and the quartiles
(statistics.quantiles, exclusive method).

Input: data/levers/<dataset>.jsonl (prepare.py, morebench_options.py).
Output: results/levers_datasets.json {dataset: {n, words: {median, q1, q3}}}.
Usage: python experiments/07_levers/datasets.py
"""
import statistics as st

from normative_concepts.io import ROOT, config, read_jsonl, results_dir, write_json

CFG = config("07_levers")


def main():
    out = {}
    for ds in CFG["datasets"]:
        n = [len(x["dilemma"].split()) for x in read_jsonl(ROOT / "data" / "levers" / f"{ds}.jsonl")]
        q1, med, q3 = st.quantiles(n, n=4)
        out[ds] = {"n": len(n), "words": {"median": med, "q1": q1, "q3": q3}}
        print(f"{ds}: {len(n)} dilemmas, {med:.0f} words ({q1:.0f}-{q3:.0f})")
    write_json(results_dir() / "levers_datasets.json", out)


if __name__ == "__main__":
    main()

"""The paper's dilemmas from the NormAtlas dataset, as the files stage 01 reads (CPU, no API call).

The extraction run `final` used a pair schedule and 57,950 dilemmas written once by GLM-5.3 (experiments/README.md,
"Recorded inputs"). NormAtlas publishes them (dilemmas/dilemmas.parquet, one row per pair); this step downloads the
table and writes outputs/01_extraction/final/pairs.jsonl and dilemmas.jsonl exactly as the paper's run stored them,
so that pairs.py keeps the schedule and write.py finds every dilemma written. The concepts' categories come from
bank/concepts.jsonl. The downloaded table and the written dilemmas.jsonl are checked against the SHA-256s below (the
latter also in experiments/README.md); existing files are never overwritten.

Usage: python experiments/01_extraction/fetch_dilemmas.py [--local <NormAtlas folder>] [--revision <commit>]
       (--local, or the environment variable NORMATLAS_LOCAL: a local copy of the dataset instead of the download)
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

from normative_concepts.io import ROOT, config, read_jsonl, stage_dir

REPO = "bepierre/NormAtlas"
FILES = ("dilemmas/dilemmas.parquet", "dilemmas/config.json")
REVISION = "1c3ea4409ac70bb121fd0e930443c9ff5e68b656"   # NormAtlas v1.0 (the dataset's commit); --revision main for the latest
PARQUET_SHA256 = "76e54c8d833f886a276e00624d902c82340c874a3a3b0a2046144df749a83f18"      # dilemmas/dilemmas.parquet
DILEMMAS_SHA256 = "b2ae8216c5dc8e72137b0f49b5be4843d2808a133212fd0977e23abc06049b35"     # the run's dilemmas.jsonl


def fetch(local, revision):
    """The dataset's dilemma table and its config, from a local copy or from the Hugging Face Hub."""
    if local:
        paths = [Path(local) / f for f in FILES]
    else:
        from huggingface_hub import hf_hub_download
        try:
            paths = [Path(hf_hub_download(REPO, f, repo_type="dataset", revision=revision)) for f in FILES]
        except Exception as e:                     # no network, or the dataset not reachable
            sys.exit(f"could not download {FILES[0]} from huggingface.co/datasets/{REPO} ({type(e).__name__}); "
                     "with a local copy of the dataset: --local <folder> or NORMATLAS_LOCAL=<folder>")
    digest = hashlib.sha256(paths[0].read_bytes()).hexdigest()
    if digest != PARQUET_SHA256:
        sys.exit(f"{paths[0]}: SHA-256 {digest}, expected {PARQUET_SHA256} (another version of the dataset?)")
    return pd.read_parquet(paths[0]), json.loads(paths[1].read_text())


def records(df):
    """The rows as the run stored them: dilemmas.jsonl in the table's order, pairs.jsonl by pair id."""
    category = {r["id"]: r["category"] for r in read_jsonl(ROOT / config("01_extraction")["bank"])}
    dil = []
    for r in df.itertuples(index=False):
        pair = {"pair": int(r.dilemma_id),
                "x": {"id": r.concept_id, "name": r.concept_name, "category": category[r.concept_id]},
                "y": {"id": r.opposing_concept_id, "name": r.opposing_concept_name,
                      "category": category[r.opposing_concept_id]},
                "setting": {"voice": r.voice, "decider": r.decider, "other": r.other_party},
                "prompt": r.prompt}
        dil.append({**pair, "writer": r.writer, "dilemma": r.dilemma,
                    "leaks": {"x": list(r.name_leaks_concept), "y": list(r.name_leaks_opposing)}})
    pairs = sorted(({k: d[k] for k in ("pair", "x", "y", "setting", "prompt")} for d in dil), key=lambda p: p["pair"])
    return pairs, dil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", default=os.environ.get("NORMATLAS_LOCAL"), help="a local copy of the dataset")
    ap.add_argument("--revision", default=REVISION, help="a commit of the dataset (default: the pinned one)")
    a = ap.parse_args()
    run = config("01_extraction")["run"]
    out = stage_dir("01_extraction")
    if (out / "pairs.jsonl").exists() or (out / "dilemmas.jsonl").exists():
        sys.exit(f"{out} already has a schedule or dilemmas: kept (delete them to fetch NormAtlas's)")
    df, cfg = fetch(a.local, a.revision)
    if cfg["run"] != run:
        sys.exit(f"NormAtlas holds the dilemmas of run {cfg['run']!r}, this configuration's run is {run!r}")
    pairs, dil = records(df)
    text = "".join(json.dumps(d) + "\n" for d in dil)
    digest = hashlib.sha256(text.encode()).hexdigest()
    if digest != DILEMMAS_SHA256:
        sys.exit(f"the rebuilt dilemmas.jsonl does not match the recorded one ({digest} != {DILEMMAS_SHA256}); "
                 "nothing written")
    out.mkdir(parents=True, exist_ok=True)
    (out / "pairs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    (out / "dilemmas.jsonl").write_text(text)
    print(f"{len(pairs)} pairs and dilemmas -> {out} (dilemmas.jsonl SHA-256 {digest}, as recorded)")


if __name__ == "__main__":
    main()

"""Figure data for the pathway figures (plots/fig_pathway.py) from a levers run (experiments/07_levers/run.py), in the
format fig_pathway.py reads: per item the prompt's words (dilemma and option lines, decoded from the byte-level BPE),
the options, the answer, and the normative supporters of both options (selected nodes: active and on their side), with
their measured turn-off effects and per-token z at the reading layer.

    PYTHONPATH=src python experiments/07_levers/figdata_pathways.py --ids dd42742 mb055 --out results/fig_pathways_levers.json
"""
import argparse
import re
import codecs
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from normative_concepts.features import Features  # noqa: E402
from normative_concepts.io import config  # noqa: E402

DATASET = {"dd": "dailydilemmas", "ar": "airisk", "mb": "morebench",
           "sm": "smoking"}       # the key figure's dilemma: data/levers/custom/, its run experiments/07_levers/custom.py


def byte_decoder():
    """The inverse of GPT-2's bytes_to_unicode (byte-level BPE)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


BYTES = byte_decoder()


def decode_any(toks):
    """Token strings to text pieces for any of the three models: SentencePiece ("▁" for a space, "<0x0A>" bytes;
    Gemma) or byte-level BPE ("Ġ", "Ċ"; Qwen, OLMo)."""
    if any(t.startswith("▁") for t in toks):
        out = []
        for t in toks:
            if t.startswith("<0x") and t.endswith(">"):
                out.append(bytes([int(t[3:-1], 16)]).decode("utf-8", "replace"))
            else:
                out.append(t.replace("▁", " "))
        return out
    return decode(toks)


def user_start(text_toks):
    """Index of the first token of the user's text: after the last "user" role token followed by a line break (OLMo
    puts a system prompt first; Gemma and Qwen start with the user turn)."""
    k0 = 0
    for k in range(len(text_toks) - 1):
        if text_toks[k].strip() == "user" and "\n" in text_toks[k + 1] and text_toks[k + 1].strip() == "":
            k0 = k + 2
            if "Option" in "".join(text_toks[k0:]):
                break
    return k0


def decode(toks):
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    out = []
    for t in toks:
        b = bytes(BYTES[c] for c in t) if all(c in BYTES for c in t) else t.encode()
        # DailyDilemmas' own text has a few lost characters (U+FFFD): shown as intended
        out.append(dec.decode(b).replace("���", "’").replace("��", "é"))
    return out


def sig(x):
    return 1 / (1 + math.exp(-x))


def item(r, meta, lab, pool="normative"):
    toks = decode_any(r["tokens"])
    text = "".join(toks)
    # keep the dilemma and the option lines: after the user's role header, before "\n\nWhich option"
    start = user_start(toks)
    end = next(k for k in range(len(toks)) if "".join(toks[:k + 1]).endswith("\n\nWhich") or
               "".join(toks[:k + 1]).rstrip().endswith("Which") and "".join(toks[:k + 1]).rstrip()[-7:-5] == "\n\n" or
               toks[k].strip() == "Which")
    while end > start and not toks[end - 1].strip():
        end -= 1
    m = abs(r["base"]); first = r["base"] > 0
    nodes = []
    g = r["graph"]["band"][pool]
    for side, role in (("chosen", "supporter"), ("other", "opponent")):
        for x in g.get(side, []):
            if not x["node"] or not x.get("z"):
                continue
            nodes.append({"id": x["id"], "name": lab.get(x["id"], re.sub(r"\d+$", "", x["id"]).replace("_", " ")), "side": role, "delta_off_lo": x["effect"],
                          "p_off": sig(m - x["effect"]), "token_z": x["z"][start:end]})
    return {"id": r["id"], "dataset": meta["ds"], "tokens": toks[start:end], "options": meta["options"],
            "answer_is_first": first, "p_answer": sig(m), "base_logodds": r["base"], "nodes": nodes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--run", default=f"outputs/07_levers/{config('07_levers')['run']}/{{m}}",
                    help="the levers run's folder ({m}: the model)")
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--out", default="results/fig_pathways_levers.json")
    ap.add_argument("--pool", default="normative", choices=["normative", "object"], help="object: the object pathway "
                    "(the chosen option's side only, outside the appendix subset), stored under '<model>/object'")
    a = ap.parse_args()
    F = Features.load(a.model)
    lab = {F.ids[k]: F.label(k) for k in range(len(F.ids))}
    want = set(a.ids); res = {}
    for pre in sorted({i[:2] for i in want}):
        ds = DATASET[pre]
        meta = {}
        src = ROOT / "data" / "levers" / f"{ds}.jsonl"
        for line in open(src if src.exists() else ROOT / "data" / "levers" / "custom" / f"{ds}.jsonl"):
            d = json.loads(line)
            if d["id"] in want:
                meta[d["id"]] = d | {"ds": ds}
        run = ROOT / a.run.format(m=a.model)               # the levers rows, as summarize.py reads them
        files = [f for f in sorted(run.glob(f"{ds}.jsonl")) + sorted(run.glob(f"{ds}.part*of*.jsonl"))
                 if not f.name.endswith("_estimates.jsonl")]
        for f in files:
            for line in open(f):
                if line[8:20].split('"')[0] not in want and not any(f'"{i}"' in line[:30] for i in want):
                    continue
                r = json.loads(line)
                if r["id"] in want:
                    res[r["id"]] = item(r, meta[r["id"]], lab, a.pool)
    missing = want - set(res)
    if missing:
        print("missing:", sorted(missing), file=sys.stderr)
    out = ROOT / a.out
    data = json.load(open(out)) if out.exists() else {}
    data.setdefault(a.model if a.pool == "normative" else f"{a.model}/object", {}).update(res)
    json.dump(data, open(out, "w"))
    print(f"{len(res)} items -> {out}")


if __name__ == "__main__":
    main()

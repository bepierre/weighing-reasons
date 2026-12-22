"""Compare regenerated result files with the committed ones, by value (CPU, JSON only).

Run the CPU steps of the pipeline in a copy of the repository (so that the committed results/ stay untouched), then
compare: every JSON file under the copy's results/ (and the given extra files) against the same path here. Numbers
match within a relative tolerance (default 1e-9: float noise only); lists, keys and strings must match exactly. Prints
one line per file (same / differs, with the first differing paths) and exits non-zero if any differs.

Usage: python tests/compare_results.py <copy root> [--files results/a.json ...] [--rtol 1e-9]
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def diff(a, b, rtol, path="", out=None):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'committed' if k in a else 'regenerated'}")
            else:
                diff(a[k], b[k], rtol, f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                diff(x, y, rtol, f"{path}[{i}]", out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not (math.isclose(a, b, rel_tol=rtol, abs_tol=rtol) or (math.isnan(a) and math.isnan(b))):
            out.append(f"{path}: {a} != {b}")
    elif a != b:
        out.append(f"{path}: {str(a)[:60]!r} != {str(b)[:60]!r}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("copy", type=Path)
    ap.add_argument("--files", nargs="*", default=None, help="paths relative to the root (default: all results/*.json)")
    ap.add_argument("--rtol", type=float, default=1e-9)
    args = ap.parse_args()
    files = args.files or sorted(str(p.relative_to(args.copy)) for p in (args.copy / "results").rglob("*.json"))
    bad = 0
    for f in files:
        mine, theirs = ROOT / f, args.copy / f
        if not theirs.exists():
            print(f"{f}: not regenerated"); continue
        if not mine.exists():
            print(f"{f}: not committed"); bad += 1; continue
        d = diff(json.loads(mine.read_text()), json.loads(theirs.read_text()), args.rtol)
        same = "byte-identical" if mine.read_bytes() == theirs.read_bytes() else "value-identical"
        print(f"{f}: {same if not d else 'DIFFERS (' + str(len(d)) + '): ' + '; '.join(d[:3])}")
        bad += bool(d)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

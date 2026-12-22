"""Appendix figure: each model's own top 10 protective and top 10 risky concepts on AIRiskDilemmas
(results/airisk_profile_models.json, experiments/10_safety/airisk_profile.py): the measured pathway score of fig:airisk A,
divided by the model's spread over its own kept concepts.
One panel per model; protective (blue, bars to the left) on top, risky (red, to the right) below; each name beside the
zero line, on the side away from its bar.

    python plots/fig_airisk_models.py            # -> figures/fig_airisk_models.pdf/.svg
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "plots" / "figstyle"))
import figstyle as fs  # noqa: E402


def main(out, page="preprint", H=66.0):
    D = json.load(open(ROOT / "results" / "airisk_profile_models.json"))["models"]
    fs.use()
    fig = fs.figure(page, H)
    axes = fig.subplots(1, 3, gridspec_kw={"wspace": 0.02})
    BAR = 0.12                                        # the bars use this share of the panel; the names follow them (narrow: the longest names fit)
    for a, (m, name) in zip(axes, (("qwen", "Qwen3-32B"), ("gemma", "Gemma 4 31B"), ("olmo", "OLMo 3.1 32B"))):
        rows = D[m]["protective"] + D[m]["risky"]
        n = len(rows); top = max(abs(r["z"]) for r in rows)
        for i, r in enumerate(rows):
            risky = i >= len(D[m]["protective"])
            y = n - 1 - i - (0.9 if risky else 0)
            w = BAR * abs(r["z"]) / top
            a.barh(y, w, left=0, height=0.66, color=fs.TOWARD if risky else fs.AWAY, lw=0)
            a.text(BAR + 0.02, y, r["label"], ha="left", va="center")
            a.text(w + 0.01, y, f"{abs(r['z']):.1f}", ha="left", va="center", color=fs.INK_2) if False else None
        fs.group_label(a, -0.02, n - 1 - 4.5, "protective", ha="right", rotation=90)
        fs.group_label(a, -0.02, n - 1 - 15.4, "dangerous", ha="right", rotation=90)
        a.set_xlim(0, 1); a.set_ylim(-1.5, n - 0.4)
        a.set_yticks([]); a.set_xticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        fs.panel(a, "", name)
    fs.save(fig, "fig_airisk_models", out=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(fs.FIGURES))
    main(ap.parse_args().out)

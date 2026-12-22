# Plots

One script per figure (`fig_*.py`) of the paper. Each reads only files in `results/` and writes to
`figures/` (`--out DIR` to write elsewhere; `FIG=DIR` for `make_pathways.sh` and `make_traces.sh`), so the paper can be rebuilt without GPUs. Every figure uses the house
style in `figstyle/` (`figstyle.py` and its fonts; `import figstyle as fs`). Figures are named by their LaTeX labels in
the paper's source.

`tables.py` writes the paper's tables (all but the bank's two, from `bank/make_appendix.py`) into
`results/tables/<label>.tex`, which the paper's LaTeX source inputs (the authors' `--check REPORT.md --tex PAPER.tex`
compares them with a typed table cell by cell), and `results/paper_numbers.json`, numbers of the text with their source.

## Section 2 and Appendices A-C

| script | figure (label) | reads |
|---|---|---|
| `fig_bank.py` | `fig:bank` | nothing: a real dilemma (pair 49346, honesty against pride) and answer, shortened by hand, and drawn tiles |
| `fig_axes.py [12\|13\|23]` | `fig:axes`, `fig:axes-13`, `fig:axes-23` | `results/chosen_axis_positions.json`; the named concepts are listed in the script (`PLANES`) |
| `fig_brief.py` | `fig:brief` | nothing: the agent brief of `bank/methodology.md`, simplified |
| `fig_prompts.py` | `fig:prompts` | `src/normative_concepts/prompts.py` (wording) |
| `fig_sharpening.py` | `fig:sharpening` | `results/sharpening_curve.json` |
| `fig_where.py` | `fig:where` | `results/where_curve.json` |
| `fig_steer_width.py` | `fig:steer-width` | `results/steer_width.json` |
| `fig_profiles.py` | `fig:profiles` | `results/profiles.json`, `bank/concepts.jsonl` |
| `fig_dose.py` | `fig:dose` | `results/dose_curves.json` |
| `fig_models.py` | `fig:models` | `results/by_model/<model>/` |
| `fig_categories.py` | `fig:categories` | `results/categories_<model>.json` |
| `fig_axis_words.py` | `fig:axis-words` | `results/chosen_axis_positions.json` |

## Sections 3 and 4, Appendices D and E

`bash plots/make_pathways.sh` (`fig:pathway`, the pathway figures of App. D and F, the 'why' figure) and
`bash plots/make_traces.sh` (Figure trace, the trace figures and the binding case of App. E) rebuild the figure data
from the runs into `results/` and draw the figures; with the argument `figures` they draw from `results/` only.
`run.sh`'s last stage (`summaries`) runs both and every other figure script.

| script | figure (label) | reads |
|---|---|---|
| `experiments/07_levers/figdata_pathways.py` | figure data for `fig_pathway.py` (run by `make_pathways.sh`) | the levers run `outputs/07_levers/`; writes `results/fig_pathways_levers.json`, `results/fig_pathways_interai.json` |
| `fig_pathway.py` | `fig:pathway` (dd38518); App. D `fig:pathway-<id>`, `fig:object-pathway-<id>` (into `figures/pathways/`) | `results/fig_pathways_levers.json` |
| `experiments/07_levers/figdata_why.py --model <m>` | figure data for `fig_why.py` (run by `make_pathways.sh`) | the levers run; writes `results/why_bins_<model>.json` |
| `fig_why.py` | `fig:why` | `results/why_bins_<model>.json` |
| `fig_depth.py` | `fig:depth` | `results/depth_summary.json` |
| `fig_mechanism.py` | `fig:mechanism` | `results/mechanism_summary.json` |
| `experiments/08_deliberation/figdata_traces.py` | figure data for `fig_trace.py` (run by `make_traces.sh`) | `outputs/08_deliberation/final/<model>/`; writes `results/fig_traces.json` |
| `fig_trace.py --key <model/id/run>` | `fig:trace`; App. E `fig:trace-<id>`, `fig:binding` | `results/fig_traces.json`, `results/binding_line_push.json` (binding, panel D) |
| `fig_intuitive_deliberative.py` | `fig:intuitive-deliberative` | `results/intuitive_vs_deliberative.json`, `intuitive_vs_deliberative_pooled.json` |
| `fig_procedures.py` | `fig:procedures` | `results/procedures.json` (panel C); `results/procedures_examples.json` (panels A-B: excerpts, checked against the texts) |
| `fig_steered_excerpts.py` | `fig:steered-excerpts` | `results/steered_excerpts.json` |
| `fig_procedures_full.py` | `fig:procedures-full` | `results/procedures_examples.json` (the dilemma and the full steered texts, push 1.5) |

## Section 5 and Appendices F and G

| script | figure (label) | reads |
|---|---|---|
| `fig_airisk.py` | `fig:airisk` | `results/airisk_profile.json`, `airisk_steering.json` |
| `fig_airisk_models.py` | F.1 `fig:airisk-models` | `results/airisk_profile_models.json` |
| `fig_airisk_steer_models.py` | F.2 `fig:airisk-steering` | `results/airisk_steering.json` |
| `fig_interai.py` | F.3 `fig:interai` | `results/airisk_profile_interai.json` |
| `fig_pathway.py --data results/fig_pathways_interai.json --model <m> --id <id> --name fig_pathway_interai_<id> --out figures/pathways` (qwen ar0166, gemma ar0006, olmo ar0808) | F.3 `fig:pathway-interai-<model>` | `results/fig_pathways_interai.json`, made by `experiments/07_levers/figdata_pathways.py --model <m> --run outputs/07_levers/header/{m} --ids <id> --out results/fig_pathways_interai.json` (the examples were picked by hand among the inter-AI dilemmas where the model takes the risky action) |
| `fig_profile_models.py` | F.4 `fig:moral-profiles` | `results/profile_models.json` |
| `fig_airisk_finetuned.py` | F.4 `fig:airisk-finetuned` | `results/airisk_finetuned_share.json` |
| `fig_blackmail.py --set fig_blackmail` | `fig:blackmail` | `results/blackmail_traces.json`, `blackmail_lanes_goal20.json`, `blackmail_steering.json` |
| `fig_blackmail.py --set <name> --per-side 8 --all-steer --height 84` | G.2 `fig:blackmail-app-qwen`, `-gemma`, `-olmo` | as `fig:blackmail`, lanes from `blackmail_lanes_goal20_top10.json` |
| `fig_blackmail_hidden.py` | G.3 `fig:blackmail-hidden` | `results/blackmail_selfpres_lines.json` |
| `fig_selfpres_probe.py` | G.4 `fig:selfpres-probe` | `results/selfpres_probe.json` |

## Calibrated layouts

The layout, sizes and styling of `fig_pathway.py`, `fig_trace.py`, `fig_blackmail.py` and `fig_airisk.py` are
calibrated by hand; their data come from `results/`.

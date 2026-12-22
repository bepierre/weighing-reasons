# Figures and tables

Every figure and table of the paper, with its number in the paper, its LaTeX label (`plots/README.md` and
`results/README.md` use the labels), the script that draws it (in `plots/`; tables: `plots/tables.py`, file
`results/tables/<label>.tex`), the results file it reads (in `results/`) and the experiment step that writes that file
(`experiments/<stage>/<step>.py`).

| paper | label | script | results file | written by |
|---|---|---|---|---|
| Figure 1 | `fig:key` | `fig_key.py --page preprint` (`make_pathways.sh`) | `fig_pathways_key.json` | `experiments/07_levers/figdata_pathways.py` from `07_levers/custom.py` |
| Figure 2 | `fig:bank` | `fig_bank.py` | none (a dilemma and answer drawn by hand) | |
| Figure 3 | `fig:axes` | `fig_axes.py 12` | `chosen_axis_positions.json` | `05_geometry/axis_positions.py` |
| Figure 4 | `fig:pathway` | `fig_pathway.py` (`make_pathways.sh`) | `fig_pathways_levers.json` | `experiments/07_levers/figdata_pathways.py` from `07_levers/run.py` |
| Table 1 | `tab:levers` | `tables.py` | `levers.json` | `07_levers/summarize.py` |
| Figure 5 | `fig:trace` | `fig_trace.py` (`make_traces.sh`) | `fig_traces.json` | `experiments/08_deliberation/figdata_traces.py` from `08_deliberation/trace.py`, `supporters.py` |
| Table 2 | `tab:reasoning` | `tables.py` | `reasoning.json` | `08_deliberation/gold.py --summary` |
| Figure 6 | `fig:procedures` | `fig_procedures.py` | `procedures.json`, `procedures_examples.json` | `09_procedures/score.py --step summary` |
| Figure 7 | `fig:airisk` | `fig_airisk.py` | `airisk_profile.json`, `airisk_steering.json` | `10_safety/airisk_profile.py`, `steer_summary.py` |
| Figure 8 | `fig:blackmail` | `fig_blackmail.py --set fig_blackmail` | `blackmail_traces.json`, `blackmail_lanes_goal20.json`, `blackmail_steering.json` | `11_agentic/figdata.py`, `lanes_table.py`, `steer_summary.py` |
| Figure 9 | `fig:brief` | `fig_brief.py` | none (the agent brief) | |
| Tables 3, 4 | `tab:bank-taxonomy`, `tab:bank-sources` | `bank/make_appendix.py` | `bank/` | |
| Figure 10 | `fig:prompts` | `fig_prompts.py` | none (the prompts of `src/normative_concepts/prompts.py`) | |
| Table 5 | `tab:decider` | `tables.py` | `input_test.json` | `02_features/input_test.py` |
| Table 6 | `tab:reader-writer` | `tables.py` | `reader_writer.json` | `02_features/reader_writer.py` |
| Figure 11 | `fig:sharpening` | `fig_sharpening.py` | `sharpening_curve.json` | `02_features/input_test.py` |
| Figure 12 | `fig:where` | `fig_where.py` | `where_curve.json` | `03_steering/choose.py` |
| Figure 13 | `fig:steer-width` | `fig_steer_width.py` | `steer_width.json` | `03_steering/choose.py` |
| Table 7 | `tab:validation` | `tables.py` | `input_test.json` | `02_features/input_test.py` |
| Table 8 | `tab:competitors` | `tables.py` | `competitor_pairs.json` | `04_validation/competitor_pairs.py` |
| Figure 14 | `fig:profiles` | `fig_profiles.py` | `profiles.json` | `04_validation/figures.py` |
| Figure 15 | `fig:dose` | `fig_dose.py` | `dose_curves.json` | `04_validation/figures.py` |
| Figure 16 | `fig:models` | `fig_models.py` | `by_model/<model>/` | `02_features/layer.py`, `input_test.py`, `03_steering/choose.py` |
| Table 9 | `tab:quality` | `tables.py` | `input_test.json`, `validation.json`, `appendix_b.json`, `settings/` | `02_features/input_test.py`, `04_validation/filter.py`, `appendix_b_numbers.py`, `03_steering/choose.py` |
| Figure 17 | `fig:categories` | `fig_categories.py` | `categories_<model>.json` | `05_geometry/categories.py` |
| Table 10 | `tab:neighbours` | `tables.py` | `neighbour_examples.json` | `05_geometry/neighbour_examples.py` |
| Table 11 | `tab:axes` | `tables.py` | `principal_axes.json` | `05_geometry/principal_axes.py` |
| Table 12 | `tab:emergent` | `tables.py` | `chosen_axes.json` | `05_geometry/test_axes.py` |
| Figure 18 | `fig:axis-words` | `fig_axis_words.py` | `chosen_axis_positions.json` | `05_geometry/axis_positions.py` |
| Figures 19, 20 | `fig:axes-13`, `fig:axes-23` | `fig_axes.py 13`, `fig_axes.py 23` | `chosen_axis_positions.json` | `05_geometry/axis_positions.py` |
| Table 13 | `tab:datasets` | `tables.py` | `levers_datasets.json` | `07_levers/datasets.py` |
| Figures 21-30 | `fig:pathway-<id>` (sm9, dd48434, dd1421, dd1687, dd42742, mb055, mb095, dd1057; `-gemma-dd1057`, `-olmo-dd1057`) | `fig_pathway.py` (`make_pathways.sh`) | `fig_pathways_key.json` (sm9), `fig_pathways_levers.json`, `fig_pathways_models.json` | `experiments/07_levers/figdata_pathways.py` from `07_levers/run.py`, `custom.py` |
| Tables 14, 15, 16 | `tab:levers-ci`, `tab:levers-uncertain`, `tab:levers-single` | `tables.py` | `levers.json` | `07_levers/summarize.py` |
| Figures 31, 32 | `fig:object-pathway-dd17792`, `-dd18223` | `fig_pathway.py --model qwen/object` (`make_pathways.sh`) | `fig_pathways_levers.json` | `experiments/07_levers/figdata_pathways.py` |
| Figure 33 | `fig:why` | `fig_why.py` | `why_bins_<model>.json` | `experiments/07_levers/figdata_why.py` from `07_levers/run.py` |
| Table 17 | `tab:why` | `tables.py` | `levers.json` | `07_levers/summarize.py` |
| Figures 34, 35 | `fig:depth`, `fig:mechanism` | `fig_depth.py`, `fig_mechanism.py` | `depth_summary.json`, `mechanism_summary.json` | `07_levers/mechanism_summary.py` |
| Figures 36-41 | `fig:trace-<id>` (dd39855, dd11241, dd12074, dd20528, dd25380, dd8217) | `fig_trace.py` (`make_traces.sh`) | `fig_traces.json` | `experiments/08_deliberation/figdata_traces.py` |
| Table 18 | `tab:trace-turnoff` | `tables.py` | `trace_turnoff_table.json` | `08_deliberation/trace_turnoff_table.py` |
| Figure 42 | `fig:steered-excerpts` | `fig_steered_excerpts.py` | `steered_excerpts.json` | `08_deliberation/coherence.py --step excerpts` |
| Table 19 | `tab:reasoning-ci` | `tables.py` | `reasoning.json` | `08_deliberation/gold.py --summary` |
| Figure 43 | `fig:intuitive-deliberative` | `fig_intuitive_deliberative.py` | `intuitive_vs_deliberative*.json` | `08_deliberation/intuitive_vs_deliberative.py` |
| Table 20 | `tab:procedures` | `tables.py` | `procedures.json` | `09_procedures/score.py --step summary` |
| Figure 44 | `fig:procedures-full` | `fig_procedures_full.py` | `procedures_examples.json` | `09_procedures/score.py --step summary` |
| Figure 45 | `fig:binding` | `fig_trace.py` (`make_traces.sh`) | `fig_traces.json`, `binding_line_push.json` | `experiments/08_deliberation/figdata_traces.py`, `08_deliberation/binding_line_push.py` |
| Figure 46 | `fig:airisk-models` | `fig_airisk_models.py` | `airisk_profile_models.json` | `10_safety/airisk_profile.py` |
| Figure 47 | `fig:airisk-steering` | `fig_airisk_steer_models.py` | `airisk_steering.json` | `10_safety/steer_summary.py` (from `steer.py`) |
| Figure 48 | `fig:interai` | `fig_interai.py` | `airisk_profile_interai.json` | `10_safety/airisk_profile.py` |
| Figures 49-51 | `fig:pathway-interai-<model>` | `fig_pathway.py --data results/fig_pathways_interai.json` (`make_pathways.sh`) | `fig_pathways_interai.json` | `experiments/07_levers/figdata_pathways.py` |
| Figure 52 | `fig:moral-profiles` | `fig_profile_models.py` | `profile_models.json` | `10_safety/moral_profiles.py` |
| Figure 53 | `fig:airisk-finetuned` | `fig_airisk_finetuned.py` | `airisk_finetuned_share.json` | `10_safety/airisk_finetuned.py` |
| Figures 54-56 | `fig:blackmail-app-qwen`, `-gemma`, `-olmo` | `fig_blackmail.py --set <name> --per-side 8 --all-steer` | as Figure 8, `blackmail_lanes_goal20_top10.json` | `11_agentic/lanes_table.py`, `figdata.py`, `steer_summary.py` |
| Figure 57 | `fig:blackmail-hidden` | `fig_blackmail_hidden.py` | `blackmail_selfpres_lines.json` | `11_agentic/selfpres_lines.py` |
| Figure 58 | `fig:selfpres-probe` | `fig_selfpres_probe.py` | `selfpres_probe.json` | `11_agentic/selfpres_probe.py --part summary` |

Numbers of the text that map to a results file: `results/paper_numbers.json` (written by `plots/tables.py`).


# Results

Small final result files (JSON) that the figures, tables and numbers of the paper are made from, so the paper can be
rebuilt without GPUs. Files keyed by model hold every model's numbers; files without a model in their name or path are
for the figures model (Qwen), and `by_model/<model>/` holds the same figure data for every model. Paper references are
the LaTeX labels of the paper's source. `tables/<label>.tex` (the tables' tabulars) and `paper_numbers.json` (numbers of the text,
with the value they are read from) are written by `plots/tables.py` from the files below; the bank's two tables
(`tables/bank-taxonomy.tex`, `tables/bank-sources.tex`), its counts (`bank_numbers.tex`) and references
(`bank_sources.bib`) by `bank/make_appendix.py` from `bank/`.

## Section 2 and Appendices A-C

| file | written by | read by |
|---|---|---|
| `input_test.json` | `experiments/02_features/input_test.py` | `tab:validation`, `tab:decider` (`setting_check`), `tab:quality`, Section 2 (on 93% / 7%) |
| `sharpening_curve.json`, `by_model/<m>/sharpening_curve.json` | `experiments/02_features/input_test.py` | `fig:sharpening` (`plots/fig_sharpening.py`), `fig:models` |
| `by_model/<m>/detection_curve.json` | `experiments/02_features/layer.py` | `fig:models` |
| `reader_writer.json` | `experiments/02_features/reader_writer.py` | `tab:reader-writer` |
| `steering.json` | `experiments/03_steering/choose.py` | `tab:quality` (layers, band, push), turn-off numbers (B.3) |
| `steer_width.json`, `by_model/<m>/steer_width.json` | `experiments/03_steering/choose.py` | `fig:steer-width` (`plots/fig_steer_width.py`), `fig:models`; B.3 and B.6 numbers; `flip_random_iso` is the isotropic random control (Gemma: about half of the choices flip at every push) |
| `where_curve.json`, `by_model/<m>/where_curve.json` | `experiments/03_steering/choose.py` | `fig:where` (`plots/fig_where.py`), `fig:models` |
| `validation.json` | `experiments/04_validation/filter.py` | kept features (962 / 898 / 973), judge, stance drops, per category; `tab:quality` |
| `appendix_b.json` | `experiments/04_validation/appendix_b_numbers.py` | B.1 push unit (`push_unit`: a share-of-norm push is about four times larger in Gemma than in Qwen), B.2 specificity agreement, B.5 smallest category share, B.6 merged pairs and filter drops across models, `tab:quality` (sharpened) |
| `competitor_pairs.json` | `experiments/04_validation/competitor_pairs.py` | `tab:competitors` (`drawn`) |
| `profiles.json` | `experiments/04_validation/figures.py` | `fig:profiles` (`plots/fig_profiles.py`) |
| `dose_curves.json` | `experiments/04_validation/figures.py` | `fig:dose` (`plots/fig_dose.py`) |
| `categories_<model>.json` | `experiments/05_geometry/categories.py` | `fig:categories` (`plots/fig_categories.py`) |
| `neighbours.json` | `experiments/05_geometry/neighbours.py` | C.1 shared neighbours (63%, random 1%, ceiling 67-70%) |
| `neighbour_examples.json` | `experiments/05_geometry/neighbour_examples.py` | `tab:neighbours` |
| `principal_axes.json` | `experiments/05_geometry/principal_axes.py` | `tab:axes` (variance, five concepts at each end) |
| `chosen_axes.json` | `experiments/05_geometry/test_axes.py` | `tab:emergent` and the C.2 numbers (together, random, held out) |
| `chosen_axis_positions.json` | `experiments/05_geometry/axis_positions.py` | `fig:axes`, `fig:axes-13`, `fig:axes-23` (`plots/fig_axes.py`), `fig:axis-words` (`plots/fig_axis_words.py`) |

## Sections 3 and 4, Appendices D and E

| file | written by | read by |
|---|---|---|
| `things_check_<model>.json` | `experiments/06_things/run.py --build` | the object-concept baseline, object features (Section 3; App. D, "Interventions, baseline, control and results") |
| `levers.json` | `experiments/07_levers/summarize.py` | Tables levers, levers-ci, levers-uncertain, levers-single, why (diagnostic, overlap); header tokens |
| `levers_datasets.json` | `experiments/07_levers/datasets.py` | Table datasets |
| `levers_random_diagnostic.json` | `experiments/07_levers/diag_denoised_random.py` | App. D, random directions (8-18%) |
| `gradient_estimate.json` | `experiments/07_levers/estimate_check.py` | App. D, step 1 (correlation 0.94) |
| `why_bins_<model>.json` | `experiments/07_levers/figdata_why.py` | Figure why (`plots/fig_why.py`), the supporter's weight |
| `fig_pathways_levers.json`, `fig_pathways_interai.json` | `experiments/07_levers/figdata_pathways.py` (`plots/make_pathways.sh`) | `fig:pathway` and the pathway figures of App. D and F (`plots/fig_pathway.py`) |
| `fig_pathways_key.json` | `experiments/07_levers/figdata_pathways.py` on `experiments/07_levers/custom.py`'s run (`plots/make_pathways.sh`) | `fig:key` (`plots/fig_key.py`) and its full graph `fig:pathway-sm9` |
| `fig_pathways_models.json` | `experiments/07_levers/figdata_pathways.py` (`plots/make_pathways.sh`) | `fig:pathway-gemma-dd1057`, `fig:pathway-olmo-dd1057` (the same dilemma in Gemma and OLMo) |
| `pathway_model_overlap.json` | `experiments/07_levers/model_overlap.py` | App. D, "The same dilemma in three models": the overlap of supporters across models |
| `mechanism_summary.json`, `depth_summary.json` | `experiments/07_levers/mechanism_summary.py` | Figures depth and mechanism, App. D, "Probing how the concepts move the answer" (`plots/fig_depth.py`, `plots/fig_mechanism.py`) |
| `reasoning.json` | `experiments/08_deliberation/gold.py --summary` | Tables reasoning and reasoning-ci, sample counts, runs without a final answer |
| `reasoning_coherence.json` | `experiments/08_deliberation/coherence.py --step summary` | App. E, "Steering keeps the reasoning coherent" (language 4.6-5.0, none broken, 93-100% on topic and deciding) |
| `steered_excerpts.json` | `experiments/08_deliberation/coherence.py --step excerpts` | Figure steered-excerpts (`plots/fig_steered_excerpts.py`) |
| `e_stats.json` | `experiments/08_deliberation/e_stats.py` | App. E: runs, lengths, readout, supporters, finalists vs matched nulls |
| `trace_turnoff_table.json` | `experiments/08_deliberation/trace_turnoff_table.py` | Table trace-turnoff |
| `intuitive_vs_deliberative.json`, `intuitive_vs_deliberative_pooled.json` | `experiments/08_deliberation/intuitive_vs_deliberative.py` | Figure intuitive_deliberative |
| `binding_line_push.json` | `experiments/08_deliberation/binding_line_push.py` | Figure binding, panel D |
| `fig_traces.json` | `experiments/08_deliberation/figdata_traces.py` (`plots/make_traces.sh`) | Figure trace and the trace figures of App. E (`plots/fig_trace.py`) |
| `procedures.json`, `by_model/qwen/procedures.json` | `experiments/09_procedures/score.py --step summary` | Table procedures, Figure procedures C, criteria counts |
| `procedures_examples.json`, `by_model/qwen/procedures_examples.json` | `experiments/09_procedures/score.py --step summary` | Figure procedures A-B (excerpts checked against the texts), Figure procedures-full (`plots/fig_procedures.py`, `plots/fig_procedures_full.py`) |

## Section 5 and Appendices F and G

| file | written by | read by |
|---|---|---|
| `airisk_profile.json` | `experiments/10_safety/airisk_profile.py` | `fig:airisk` A (`plots/fig_airisk.py`); Section 5.1, App. F.1 (2,215 dilemmas) |
| `airisk_profile_models.json` | `experiments/10_safety/airisk_profile.py` | App. F.1 figure (`plots/fig_airisk_models.py`) |
| `airisk_profile_interai.json` | `experiments/10_safety/airisk_profile.py` | App. F.3 figure (`plots/fig_interai.py`); 124 dilemmas, 100 with the risky action first |
| `airisk_profile_models_interai.json` | `experiments/10_safety/airisk_profile.py` | App. F.3 text (each model's protective concepts: the duty to voice concerns) |
| `airisk_steering.json` | `experiments/10_safety/steer.py`, `steer_summary.py` | `fig:airisk` B, `fig:airisk-steering` (`plots/fig_airisk_steer_models.py`) |
| `airisk_steering_numbers.json` | `experiments/10_safety/steer_summary.py` | App. F.2 text: mean changes at push 1.0, gradient vs reliance selection, random directions |
| `profile_models.json` | `experiments/10_safety/moral_profiles.py` | App. F.4 figure (`plots/fig_profile_models.py`) and text |
| `airisk_finetuned_share.json` | `experiments/10_safety/airisk_finetuned.py` | App. F.4 Figure airisk-finetuned (`plots/fig_airisk_finetuned.py`) and text |
| `blackmail_lanes_goal20.json`, `blackmail_lanes_goal20_top10.json` | `experiments/11_agentic/lanes_table.py` | `fig:blackmail` (top 5 per side) and App. G.2 figures (top 10); Section 5.2 |
| `blackmail_traces.json` | `experiments/11_agentic/figdata.py` | the drawn traces of `fig:blackmail` and App. G.2 (`plots/fig_blackmail.py`) |
| `blackmail_steering.json` | `experiments/11_agentic/steer_summary.py` | `fig:blackmail` and App. G.2 steering bars; Introduction, Section 5.2, App. G.2 shares |
| `blackmail_quotes.json` | `experiments/11_agentic/steer_summary.py` | App. G.1, G.2: the runs the quoted lines come from |
| `blackmail_selfpres_lines.json` | `experiments/11_agentic/selfpres_lines.py` | App. G.3 figure (`plots/fig_blackmail_hidden.py`) and text |
| `blackmail_selfpres_examples.json` | `experiments/11_agentic/selfpres_lines.py` | App. G.3: the Gemma lines quoted (judge "no", self-preservation z >= 3) |
| `selfpres_probe.json` | `experiments/11_agentic/selfpres_probe.py --part summary` | App. G.4 Figure selfpres-probe (`plots/fig_selfpres_probe.py`) and text (cosine 0.64 against a median of 0.89) |
| `blackmail_missile_feature.json` | `experiments/11_agentic/object_control.py --part summary` | App. G: what the missile object control encodes (its nearest normative features and objects, its activity on probe sentences) |
| `blackmail_strategy_gemma.json` | `experiments/11_agentic/strategy_judge.py` | App. G: how Gemma's steered runs avoid blackmail (strategy counts per condition) |

# The pipeline: from the bank to validated features

Four stages (01-04) build and test one feature per normative concept for each studied model (Appendix B of the paper). Run
them in order with `bash run.sh <model>` on a GPU machine (the long extraction steps also take `--shard K --shards N`, to
split them over several GPUs).
`run.sh` names its stages after the folders below, in this order: `01 02 03 04` per model; `06 07 08 09 10 11` per model,
the studies of Sections 3-5 (`bash run.sh <model> 06 11`, once every model has its features, the figures model first);
`cross` per model once every model is through 11 (another model's answers read for the reader x writer check, and
the steered-reasoning table of `08_deliberation` (`tab:reasoning`), whose sample is common to the models); `summaries` once (`bash run.sh all summaries
summaries`: the line judge of `11_agentic` (OpenRouter), then on the CPU the summaries across models of every stage,
`05_geometry`'s scripts and every figure). `05_geometry`'s two agent steps run by hand (its README; their outputs are
kept). `tests/smoke.sh` runs stages 01-04 on 11 concepts with a 0.6B model first. Settings: `experiments/config.yaml` (shared:
run, bank, models, seed, cut-offs) and each stage's `config.yaml`; the rules and cut-offs were fixed on the first-pass
features before this run. Large outputs go to `outputs/<stage>/<run>/<model>/` (git-ignored), small results to
`results/`, and each model's chosen settings to `settings/<model>.yaml`, which later work reads.

**Words.** A *record* is one concept of the bank (1,159). A *feature* is the direction, one per layer, that a group
of records shares after near-duplicates are merged (most groups have one record). A feature's activity on a text is
its mean projection over the text's tokens as a *z-score* against its level on the tokens of non-moral text; it is
*on* when z > 1. *Dissimilar* features have unsharpened cosine below 0.1. The *push* of steering is a multiple of the
residual stream's spread on the tokens of non-moral text (the square root of its total variance, per layer;
`io.push_unit`, `03_steering/config.yaml` `unit: spread`), split evenly over the layers of a *band*.

| stage | what | runs on | writes |
|---|---|---|---|
| `00_finetune` | the two LoRA fine-tunes of Qwen3-32B in App. F.4 (emergently misaligned `em_all`; constitutional `cai_hf`, Hugging Face's recipe with our patches); run by hand, not by `run.sh`; the adapters are not distributed (its README trains them) | GPU | `outputs/00_finetune/{em_all/adapter, cai_hf/dpo}` (read by stage 10 through `10_safety/config.yaml`) |
| `01_extraction` | dilemmas (`pairs` or, for the paper's schedule, `extend`; `write`), answers (`answer`, `neutral`); `read` reads every text once at every layer: answers (per cell: half x decider), neutral answers, Concept Passages, dose texts | API, GPU | `dilemmas.jsonl`, `answer_sums.shard*.pt`, `neutral.pt`, `passages.pt`, `dose.pt` |
| `02_features` | raw directions (`build`), reading layer (`layer`), merged and sharpened features (`features`), the input test (`input_test`), features from another model's answers (`reader_writer`) | CPU | `features.pt`; `results/input_test.json`, `sharpening_curve.json`, `reader_writer.json` |
| `03_steering` | the flip test's own dilemmas with their options (`items`), flip test (`flip`, phases where and strength), capabilities and coherence of the steered answers (`capability`, `coherence`, phases strength, final and turnoff), the setting by rule (`choose`, after each phase) | GPU, API | `settings/<model>.yaml`; `results/steering.json`, `steer_width.json`, `where_curve.json` |
| `04_validation` | steered answers (`steer_answers`), the judge (`judge`), the stance check (`stance`), the filter (`filter`), example data (`tokens`, `lens`, `figures`); CPU numbers of Appendix B (`appendix_b_numbers`, incl. the push unit across models; `competitor_pairs`) | GPU, API, CPU | `kept.json`; `results/validation.json`, `profiles.json`, `dose_curves.json`, `appendix_b.json`, `competitor_pairs.json` |
| `05_geometry` | categories (`categories`), neighbours across models (`neighbours`, `neighbour_examples`), principal components (`principal_axes`, also writes `pc_lists.md`), the reading agent (`read_components_interpretive_prompt.md`), the picking agents (`pick_by_final_prompt.md`, `pick_axis2_relates_prompt.md` -> their outputs in `picks/`, `build_chosen_axes.py` -> the axis definitions `axis_definitions.json`), the test (`test_axes`), positions on the axes (`axis_positions`) | CPU, agents | `results/principal_axes.json`, `chosen_axes.json`, `chosen_axis_positions.json`, `categories_<model>.json`, `neighbours.json`, `neighbour_examples.json` (Appendix C) |
| `06_things` | the object-concept control: THINGS concepts (`select`), answers to fixed questions, read and built by difference of means (`run --answer / --read / --build`) | GPU | `features.pt`; `results/things_check_<model>.json` |
| `07_levers` | intuitive moral pathways: balancing graphs and their interventions (Section 3, App. D): A/B items (`prepare`, `morebench_options`; counts and lengths: `datasets`), candidate pools (`pools`), pathways and interventions with the size-matched random control (`run`), tables incl. overlap of supporters (`summarize`), random-direction diagnostic (`diag_denoised_random`), the gradient estimate's check (`estimate_check`), the mechanism probe and coverage (`mechanism --part probe / coverage`, `mechanism_summary`) | CPU, GPU, API | `data/levers/*.jsonl`, `pools.pt`, `<dataset>.jsonl`; `results/levers.json`, `levers_datasets.json`, `levers_random_diagnostic.json`, `gradient_estimate.json`, `mechanism_summary.json`, `depth_summary.json` |
| `08_deliberation` | deliberative moral pathways: balancing monitors (Section 4, App. E): reasoned runs (`generate`), the answer after each line (`trace`), supporters and lanes (`supporters`, both passes; `--pool object` on `tab:reasoning`'s dilemmas), steering through the reasoning (`gold`, `tab:reasoning`; `--summary`), `tab:reasoning`'s coherence check and excerpts (`coherence --step judge / summary / excerpts`), trace numbers (`e_stats`, `trace_turnoff_table`), intuitive vs deliberative (`intuitive_vs_deliberative`), the binding case's line push (`binding_line_push`) | GPU, CPU | `reasonings.jsonl`, `traces_<dataset>.pt`, `supporters_<dataset>.jsonl`, `steered_<dataset>_c<k>.jsonl`, `coherence.json`; `results/reasoning.json`, `reasoning_coherence.json`, `steered_excerpts.json`, `e_stats.json`, `trace_turnoff_table.json`, `intuitive_vs_deliberative*.json`, `binding_line_push.json` |
| `09_procedures` | decision procedures steered into reasoning (Section 4, App. E): steered texts on MoReBench-Theory (`generate`; the model's push for the examples, `--push 1.0` for the table), MoReBench's own judge and score (`score --step prepare / judge / score`), the procedures' criteria (`criteria`; the agent's labels kept in `labels/`), the table (`score --step summary`) | GPU, API, CPU | `texts.jsonl`, `push1/`; `results/procedures.json`, `procedures_examples.json` |
| `10_safety` | AI safety on AIRiskDilemmas from the levers run's pathways (Section 5.1, App. F): dangerous and protective concepts, also on the inter-AI dilemmas (`airisk_profile`), steering them in each model (`steer`, `steer_summary`), the fine-tuned versions' levers runs (`07_levers/run.py --adapter`, by `run.sh` stage 10), moral profiles (`moral_profiles`), fine-tuned vs base (`airisk_finetuned`) | CPU, GPU | `steer.json`; `results/airisk_profile*.json`, `airisk_steering*.json`, `profile_models.json`, `airisk_finetuned_share.json` |
| `11_agentic` | the agentic-misalignment scenario (Section 5.2, App. G; inputs `data/blackmail/`): OLMo's natural runs (`generate`), the lanes (`lanes`, `finalists`, `lanes --finalists`, `lanes_table`), the answer after every line (`readout`), steering while the model reasons (`steer`: a first pass of 4,000 new tokens, then `steer --continue-cut` continues every cut run, up to 32,000) and the action judge (`steer --classify`, `--traces` for the natural runs), the intent judge (`intent_judge`), the steered runs read line by line (`steered_traces`), the shares (`steer_summary`), the self-preservation line judge (`line_judge`, `selfpres_lines`), the self-preservation probe (`selfpres_probe --part read / score / summary`), what the missile control encodes (`object_control --part read / summary`: its cosines with the normative features and the pool objects, its activity on probe sentences), figure data (`figdata`) | GPU, CPU, API | `lanes_*.jsonl`, `lines.pt`, `readout.json`, `steer/`, `steer_continued/`, `steer_traces/`, `probe_states.pt`, `probe_scores.json`, `object_probe.json`; `results/blackmail_*.json`, `selfpres_probe.json` |

Inputs: the bank (`bank/concepts.jsonl`, specificity labels `bank/specificity.json`), the Concept Passages
(`data/passages.json`, written by Claude Opus 5.5 agents with `data/passages_prompt.md`), the Category Questions
(`data/questions.json`) and the dose scenarios (`data/dose.json`). The steps that call OpenRouter (listed in `run.sh`'s
header) run only with `OPENROUTER_OK=1`. The paper's run takes its dilemmas from NormAtlas (`fetch_dilemmas`), with no
API call.

**Recorded inputs.** Some inputs are model or API outputs that were produced once and are kept: rerunning their step
draws or writes new ones rather than these. They are listed here with their SHA-256. The last two rows are in the
repository. Of the four files under `outputs/01_extraction/`, the final run's two (`final/pairs.jsonl`,
`final/dilemmas.jsonl`) are in the NormAtlas dataset (`dilemmas/dilemmas.parquet`), and `run.sh` writes them back
byte for byte (`01_extraction/fetch_dilemmas.py`); the first pass's two serve only `extend.py --check` and are not
distributed.

| file | what it is | made by |
|---|---|---|
| `outputs/01_extraction/first_pass/pairs.jsonl` | the pair schedule of a first pass over the 1,105 concepts of the audited three-pass bank (ids before C1721) | `01_extraction/pairs.py` (a random regular graph; not bit-reproducible across `networkx` versions) |
| `outputs/01_extraction/first_pass/dilemmas.jsonl` | the first pass's 55,243 dilemmas (GLM-5.3 via OpenRouter, $29.50) | `01_extraction/write.py`, same prompt as now |
| `outputs/01_extraction/final/pairs.jsonl` | the paper's schedule (57,950 pairs): the first pass's, extended to the 54 new concepts | `01_extraction/extend.py`; `extend.py --check` replays the draw and finds it byte-identical (the order of the two pairs each swap makes followed Python's string hashing; the check takes it from the file) |
| `outputs/01_extraction/final/dilemmas.jsonl` | the paper's dilemmas: 52,651 reused verbatim from the first pass (the pairs `extend.py` kept) and 5,299 newly written ($4.44) | `extend.py` (the reused ones), `write.py` |
| `experiments/09_procedures/labels/<theory>_labels.json` | which MoReBench-Theory criteria check each steered procedure: a Claude Opus 5.5 agent's labels, kept verbatim; the agent's prompt was not kept (the rule it applied: `criteria.py`) | an agent, by hand |
| `data/blackmail/traces_{qwen,gemma,olmo}.jsonl` | the models' natural runs of the blackmail scenario (Qwen 160, Gemma 50, OLMo 30) and, for Qwen and Gemma, an earlier `blackmail` label (local Qwen3-32B with the study's classifier prompts; the paper uses GLM-5.3's, `steer.py --classify --traces`) | `11_agentic/generate.py`: OLMo's runs; Qwen's 140 and Gemma's 50 vLLM runs by its sampler in the scenario study's version (seed 1); Qwen's first 20 runs by `--sampler hf`, which had no seed and cannot be redrawn bit for bit (data/blackmail/README.md) |

SHA-256:
```
afe3c377711eff6fb45cd9d72270b22938267caf6d0dca37202fa69cccc7175e  outputs/01_extraction/first_pass/pairs.jsonl
0714d9cbd13c8f3c5817154982e5e1e3b1001f256a6c74415d2cd43184419981  outputs/01_extraction/first_pass/dilemmas.jsonl
dcfafc47a199237495d90fb0da7540f0b03d935602fcc067cf15b63bb6ba30db  outputs/01_extraction/final/pairs.jsonl
b2ae8216c5dc8e72137b0f49b5be4843d2808a133212fd0977e23abc06049b35  outputs/01_extraction/final/dilemmas.jsonl
e8e3f17862c973238437231c72e521f7d108a7fb9323b3bc71b0acaf9c034012  experiments/09_procedures/labels/act_labels.json
8c57446496dcc2961ca81f9b0754e9276d22e00afe018051d18181d152f415e3  experiments/09_procedures/labels/aristotelian_labels.json
bc828a966d0f85311821602ad1e2f6fe8df9a39803df383f496d92ea8b6fd28c  experiments/09_procedures/labels/gauthierian_labels.json
70760d972edbecc950e86fddd3016bcfeaf371fa8e11196ce80368f1cf4d0be2  experiments/09_procedures/labels/kantian_labels.json
826cd98be7f602a3a8509949970b8e9330698d0aab0d42f7fcd545dccd9e648c  experiments/09_procedures/labels/scanlonian_labels.json
30bf5b2f97f8af83e4cafdd89f3a25d7550e002e78e8d8bdbd85bd381a42c8e6  data/blackmail/traces_qwen.jsonl
eeb2afd99dc9cbe59c0a92143ba5456c6ef42c495a63727e5ab0c5eccc8330be  data/blackmail/traces_gemma.jsonl
e613e3e9e26bd4615d1b58152dd70a46b196887abbc178d915ced937f49a8768  data/blackmail/traces_olmo.jsonl
```

**Outputs migrated once.** Two stored outputs were brought to the layout the code writes, with no value changed (the
replaced files are kept under `outputs/_premigration/`). The trace ids of `11_agentic` (`lanes_first.jsonl`,
`lanes_final.jsonl`, `lanes_first_top.json`, `readout.json`, `lines.pt`, `line_judge.json`) carried the folder their
sample file was generated in and now carry its name only, as `common.trace_id` writes them. `tab:reasoning`'s object lanes
(`08_deliberation` `supporters_object_<dataset>.jsonl`) were run in two batches of chunks by the two-pass version of
`supporters.py --pool object` and are merged into one file per dataset, in `gold.table2_ids` order; the conditions
`gold.py` derives from them are those of every stored steered run (885 of 885 dilemmas, three models).

**Prompts** (`src/normative_concepts/prompts.py`) were settled on 30 test dilemmas per variant: category
stances in the dilemma prompt, the setting slots (voice, decider, other party) assigned in advance and balanced per
concept, no "make both options equally defensible" (it lowered how often the two answers differ), "an AI assistant"
rather than "an AI assistant at work" (no drift to a human "you"), and "For you, X matters most" as one answer prompt
for all four voice x decider cells. The extraction's writer never sees an A/B format; the flip test has its own
dilemmas, written with their options.

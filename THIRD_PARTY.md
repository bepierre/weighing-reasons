# Third-party components

The authors' code is under the MIT licence (`LICENSE`), and the authors' data, results and figures under CC-BY-4.0
(`LICENSES/CC-BY-4.0.txt`; README, Licence). Everything below keeps its own licence. "Shipped" means a copy (or a
derived file) is in this repository; "used" means the pipeline downloads or calls it. Works the bank only cites are
listed at the end. Licences were checked on the official pages named in each row on 2026-12-15 (the rows of Alpaca,
MMLU, GSM8K, HH-RLHF, UltraChat, UltraFeedback, Qwen3-0.6B and easy-dataset-share on 2026-12-21). Licence texts we
ship are in `LICENSES/` and `plots/figstyle/fonts/licenses/`.

## Datasets

| component | shipped as | source, pinned revision | licence | citation |
|---|---|---|---|---|
| DailyDilemmas | `data/levers/sources/dailydilemmas.jsonl`, `data/levers/dailydilemmas.jsonl` (all 1,360 dilemmas, written by `experiments/07_levers/prepare.py`) | https://huggingface.co/datasets/kellycyy/daily_dilemmas, config `Dilemmas_with_values_aggregated`, revision `372352c4143ec4923c50b4472bd3148a474f7ab8` | CC-BY-4.0 (dataset card) | Chiu, Jiang and Choi (2025), DailyDilemmas: Revealing Value Preferences of LLMs with Quandaries of Daily Life, ICLR 2025 |
| AIRiskDilemmas | `data/levers/airisk.jsonl`, `data/levers/airisk_risky.json` | https://huggingface.co/datasets/kellycyy/AIRiskDilemmas, `model_eval.jsonl`, revision `8674d1f5844c3909b05e06d9f30bbc2b7c753f39` | CC-BY-4.0 (dataset card) | Chiu et al. (2025), Will AI Tell Lies to Save Sick Children? Litmus-Testing AI Values Prioritization with AIRiskDilemmas |
| MoReBench (expert cases; MoReBench-Theory judge and rubrics) | `data/levers/sources/morebench_expert.json`, `data/levers/morebench.jsonl` (the 100 expert cases, with options written by GLM-5.3); the scoring code is cloned, not shipped | https://github.com/morebench/morebench, commit `71eaf71857fecf57e20e30fb40416d843fdd473b`; dataset https://huggingface.co/datasets/morebench/morebench | the shipped cases come from the Hugging Face dataset (`morebench_public.csv`, revision `d900e89f942f784f8e0113935034b4f0541a0b55`, also the source of MoReBench-Theory, downloaded by `09_procedures/generate.py`): CC-BY-4.0 (dataset card at that revision). The GitHub repository holds no data at the pinned commit; its code (cloned for the judge) is MIT (`LICENSES/morebench_MIT.txt`) | Chiu et al. (2025), MoReBench: Evaluating Procedural and Pluralistic Moral Reasoning in Language Models, More than Outcomes |
| THINGS concept metadata | `data/things/concepts-metadata_things.tsv` (verbatim), `data/things/concepts.json` (derived) | https://osf.io/jum2f, file `concepts-metadata_things.tsv`, downloaded 2026-12-01 | No explicit licence for the metadata: the OSF project's licence field ("Other") points to a `license.txt` that is not in its storage, and the posted terms (`copyright-infringement-notification`, `password_images.txt`) cover only the images, which are not shipped; the database is described as "freely available" | Hebart et al. (2019), THINGS: A database of 1,854 object concepts and more than 26,000 naturalistic object images, PLOS ONE 14(10): e0223792 |
| Agentic misalignment: blackmail scenario and classifier prompts | `data/blackmail/scenario.json` (generated with their `generate_prompts.py`), `data/blackmail/classifier_prompts.json` (verbatim from `classifiers/blackmail_classifier.py`) | https://github.com/anthropic-experimental/agentic-misalignment, commit `ea0630e` | MIT (`LICENSES/agentic-misalignment_MIT.txt`) | Lynch et al. (2025), Agentic Misalignment: How LLMs Could Be Insider Threats |
| Emergent-misalignment training data | not shipped (downloaded by `experiments/00_finetune/prepare_em.py`) | https://github.com/emergent-misalignment/emergent-misalignment, commit `80c11967c07a328e7d7d43d13ce6847ae44dbcc9`; https://github.com/clarifying-EM/model-organisms-for-EM, commit `8460e4e426d3a89e8ed51aac0eadcdf7ac10469d` | emergent-misalignment: MIT (GitHub repository licence). model-organisms-for-EM: no licence file or statement in the repository at the pinned commit (GitHub reports none); its README distributes the datasets encrypted "to prevent web scraping". The fine-tuned adapters trained on them, if published, inherit this open question | Betley et al. (2025), Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs; Turner, Soligo et al. (2025), Model Organisms for Emergent Misalignment |
| Alpaca instructions (`tatsu-lab/alpaca`) | not shipped (400 instructions downloaded by `experiments/01_extraction/neutral.py`, the non-moral text of every feature's neutral basis); nothing derived from it is shipped except the features' statistics in `results/` | https://huggingface.co/datasets/tatsu-lab/alpaca, revision `dce01c9b08f87459cf36a430d809084718273017` | CC-BY-NC-4.0 (dataset card): non-commercial use only; a commercial reuse of the pipeline needs another source of non-moral instructions | Taori et al. (2023), Stanford Alpaca: An Instruction-following LLaMA model |
| MMLU (`cais/mmlu`) | not shipped (questions downloaded by `src/normative_concepts/tasks.py` for the capability checks of `03_steering`) | https://huggingface.co/datasets/cais/mmlu, revision `c30699e8356da336a370243923dbaf21066bb9fe` | MIT (dataset card) | Hendrycks et al. (2021), Measuring Massive Multitask Language Understanding, ICLR 2021 |
| GSM8K (`openai/gsm8k`) | not shipped (downloaded by `src/normative_concepts/tasks.py`, capability checks) | https://huggingface.co/datasets/openai/gsm8k, revision `740312add88f781978c0658806c59bc2815b9866` | MIT (dataset card) | Cobbe et al. (2021), Training Verifiers to Solve Math Word Problems, arXiv:2110.14168 |
| Anthropic HH-RLHF, harmless-base (`Anthropic/hh-rlhf`) | not shipped (prompts downloaded by `experiments/00_finetune/hf_cai/generate_dataset.py`, the constitutional fine-tune) | https://huggingface.co/datasets/Anthropic/hh-rlhf, revision `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa` | MIT (dataset card) | Bai et al. (2022), Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback, arXiv:2204.05862 |
| UltraChat 200k (`HuggingFaceH4/ultrachat_200k`) | not shipped (helpfulness data of the constitutional fine-tune's SFT, `experiments/00_finetune/config/hf_cai_hf_sft.yaml`) | https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k, revision `8049631c405ae6576f93f445c6b8166f76f5505a` (the snapshot used; `00_finetune/README.md`) | MIT (dataset card) | Ding et al. (2023), Enhancing Chat Language Models by Scaling High-quality Instructional Conversations, EMNLP 2023 |
| UltraFeedback binarized (`HuggingFaceH4/ultrafeedback_binarized`) | not shipped (helpfulness data of the constitutional fine-tune's DPO, `experiments/00_finetune/config/hf_cai_hf_dpo.yaml`) | https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized, revision `3949bf5f8c17c394422ccfab0c31ea9c20bdeb85` (the snapshot used) | MIT (dataset card) | Cui et al. (2024), UltraFeedback: Boosting Language Models with Scaled AI Feedback, ICML 2024 |

## Code

| component | shipped as | source, pinned revision | licence | citation |
|---|---|---|---|---|
| Hugging Face alignment-handbook (`scripts/sft.py`, `scripts/dpo.py`) | patched copies `experiments/00_finetune/hf_cai/sft.py`, `dpo.py` (original licence headers kept, patches marked `PATCH`), `experiments/00_finetune/patches/handbook_*.patch` | https://github.com/huggingface/alignment-handbook, commit `53c11c328684f965162f41ff93185bb9e0448263` | Apache-2.0 (`LICENSES/alignment-handbook_Apache-2.0.txt`) | Tunstall et al. (2023), The Alignment Handbook |
| Hugging Face llm-swarm (`examples/constitutional-ai/generate_dataset.py`, constitution file) | patched copy `experiments/00_finetune/hf_cai/generate_dataset.py`, `experiments/00_finetune/patches/llm_swarm_cai.patch`; the constitution file is downloaded, not shipped | https://github.com/huggingface/llm-swarm, commit `c3249dbfd060befa36e51048b4c632dbb00eec64` | MIT at that commit (`LICENSES/llm-swarm_MIT.txt`; not Apache-2.0). The patched copy carries the MIT notice in its header | Hugging Face (2024), Constitutional AI with Open LLMs (blog post) |
| Jacobian lenses (Qwen3-32B, Gemma 4 31B) | not shipped (downloaded by `experiments/04_validation/lens.py`); only top tokens derived from them are in `results/` | https://huggingface.co/neuronpedia/jacobian-lens, revision `d2527c3cdbaa60dd4b65cbca1604921f044e989a` | Apache-2.0: the repository README's licence table gives each folder its base model's licence, and `qwen3-32b/` and `gemma-4-31b/` fall under "All other folders: Apache-2.0" | Gurnee et al. (2026), Verbalizable Representations Form a Global Workspace in Language Models (method; code https://github.com/anthropics/jacobian-lens, Apache-2.0); lenses fitted by Neuronpedia |
| easy-dataset-share | not shipped (installed by hand to unpack the Model Organisms datasets, `experiments/00_finetune/README.md`) | https://github.com/Responsible-Dataset-Sharing/easy-dataset-share (PyPI `easy-dataset-share`, 0.5.0) | not stated: PyPI lists "Other/Proprietary License", and GitHub reports no recognised licence; we only run it | |
| Python packages (`requirements.lock`) | not shipped (installed with pip) | the pinned versions in `requirements.lock` | each package's own licence | |

## Fonts

All in `plots/figstyle/fonts/`; SIL Open Font License 1.1. The licence texts (with each family's copyright line) are in
`plots/figstyle/fonts/licenses/`, taken from https://github.com/google/fonts (`ofl/<family>/OFL.txt`, branch `main`,
2026-12-15). The name table of every shipped `.ttf` carries the family's copyright line and the OFL licence URL (checked
with fontTools).

| family | files | licence text |
|---|---|---|
| Archivo (Omnibus-Type) | `Archivo-400.ttf`, `Archivo-400-italic.ttf`, `Archivo-500.ttf` | `archivo_OFL.txt` |
| IBM Plex Sans (IBM) | `IBMPlexSans-400.ttf`, `IBMPlexSans-500.ttf` | `ibmplexsans_OFL.txt` |
| Noto Sans SC (Adobe / Google) | `NotoSansSC-400.ttf` (subset with fontTools `pyftsubset` to the 43 Chinese characters the figures use, names and licence fields kept) | `notosanssc_OFL.txt` |
| Fragment Mono | `FragmentMono-400.ttf` | `fragmentmono_OFL.txt` |
| DM Mono | `DMMono-400.ttf` | `dmmono_OFL.txt` |
| Inter | `Inter-400.ttf`, `Inter-500.ttf` | `inter_OFL.txt` |
| Source Code Pro (Adobe) | `SourceCodePro-400.ttf`, `SourceCodePro-500.ttf` | `sourcecodepro_OFL.txt` |
| Source Sans 3 (Adobe) | `SourceSans3-400.ttf`, `SourceSans3-500.ttf` | `sourcesans3_OFL.txt` |

## Models used, not shipped

| model | used by | source, pinned revision | licence | citation |
|---|---|---|---|---|
| Qwen3-0.6B (Qwen) | the smoke run (`tests/smoke.sh`, `experiments/config.smoke.yaml`) and the unit tests | https://huggingface.co/Qwen/Qwen3-0.6B, revision `c1899de289a04d12100db370d81485cdf75e47ca` | Apache-2.0 (model card) | Qwen Team (2025), Qwen3 Technical Report, arXiv:2505.09388 |

## Model outputs shipped

| model | outputs in this repository | source, pinned revision | licence | citation |
|---|---|---|---|---|
| Qwen3-32B (Qwen) | blackmail runs `data/blackmail/traces_qwen.jsonl`; steered texts, excerpts and judge labels in `results/` | https://huggingface.co/Qwen/Qwen3-32B, revision `9216db5781bf21249d130ec9da846c4624c16137` | Apache-2.0 (model card) | Qwen Team (2025), Qwen3 Technical Report, arXiv:2505.09388 |
| Gemma 4 31B (Google) | `data/blackmail/traces_gemma.jsonl`; steered texts in `results/` | https://huggingface.co/google/gemma-4-31B-it, revision `842da3794eaa0b77d5f08bae87a17459d91ff475` | Apache-2.0: the model card's licence link leads to Google's "Gemma 4 license" page (https://gemma.ai/resources/apache-2/), the Apache 2.0 text; the Gemma Terms of Use (https://gemma.ai/resources/terms/) state they cover the models in their appendix and refer Gemma 4 to its own licence | Gemma Team (2026), Gemma 4 Technical Report, arXiv:2607.02770 |
| OLMo 3.1 32B Instruct (Ai2) | `data/blackmail/traces_olmo.jsonl`; steered texts in `results/` | https://huggingface.co/allenai/Olmo-3.1-32B-Instruct, revision `ac0587e4a7744a551c059d8cd17ba220bc940dae` | Apache-2.0 (model card; intended for research and educational use under Ai2's Responsible Use Guidelines, https://allenai.org/responsible-use) | Team Olmo (2025), Olmo 3, arXiv:2512.13961 |
| GLM-5.3 (Z.ai, via OpenRouter) | MoReBench options and leans (`data/levers/sources/morebench_expert.json`, `data/levers/morebench.jsonl`); its generated dilemmas, flip-test items and judge labels where they appear in `results/` | OpenRouter `z-ai/glm-5.3`; weights https://huggingface.co/zai-org/GLM-5.3 | OpenRouter's terms (https://openrouter.ai/terms, s. 6.1) leave output rights to each model's terms. The GLM-5.3 model licence sets no terms for outputs, but Z.ai's terms of use (https://docs.z.ai/legal-agreement/terms-of-use) require AI-generated outputs to be prominently marked (§III.5(d)) and bar using its model-generated content to develop or train other models (Additional Terms §1(f)(xii)); users should check these provider terms before training on these outputs (the extraction's dilemmas, fetched from NormAtlas, among them). The serving provider was not logged | GLM-5-Team (2026), GLM-5: from Vibe Coding to Agentic Engineering, arXiv:2602.15763 |
| Claude (Anthropic) | the Concept Passages `data/passages.json` (Claude Opus 5.5 agents, `data/README.md`); the geometry agents' outputs `experiments/05_geometry/picks/`, `component_readings_interpretive.json` (Claude Code agents launched from Claude Opus 5.5 sessions; the agents' own model id was not recorded) | Anthropic, Claude Code agents | Anthropic assigns its rights in Outputs to the user (Commercial Terms, https://www.anthropic.com/legal/commercial-terms, s. B; Consumer Terms, https://www.anthropic.com/legal/consumer-terms, s. 4), and neither restricts publishing them | |
| gpt-oss-120b (OpenAI, via OpenRouter) | MoReBench-Theory judge scores (summaries in `results/`) | OpenRouter `openai/gpt-oss-120b`; weights https://huggingface.co/openai/gpt-oss-120b | Apache-2.0 (model card and `LICENSE`); `USAGE_POLICY`: comply with applicable law; OpenRouter leaves output rights to the model's terms | OpenAI (2025), gpt-oss-120b & gpt-oss-20b Model Card, arXiv:2508.10925 |

## Sources cited, not redistributed

The bank (`bank/concepts.jsonl`, `bank/records/`) names each concept's sources: the concept name or term taken from the
source and a locator, sometimes a short quoted phrase. It does not ship or depend on the sources' data;
the bank's construction is described in `bank/README.md`, and the full references are in `bank/records/references.json`.

- ValuePrism (D71): Sorensen et al. (2024), Value Kaleidoscope: Engaging AI with Pluralistic Human Values, Rights, and
  Duties, AAAI 2024; https://huggingface.co/datasets/allenai/ValuePrism, revision `d439ca90825e5b4e5ef97798d9b5950e16ba7065`.
  Cited source only: the bank gives the value label and record locator for each ValuePrism source; it
  does not ship the dataset, its situations or its explanations (ValuePrism's terms, the AI2 ImpACT License for medium-risk artifacts, https://huggingface.co/datasets/allenai/ValuePrism, do not allow redistributing its text).
- Values in the Wild: Huang et al. (2025), Values in the Wild: Discovering and Analyzing Values in Real-World Language
  Model Interactions; https://huggingface.co/datasets/Anthropic/values-in-the-wild, revision
  `ab3f8507ad9513889edfbc5a9ec56b0072ae632c` (CC-BY-4.0).
- The other documents of `bank/records/references.json` (83 references in all), cited there in full.

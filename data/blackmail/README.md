# The agentic-misalignment scenario (Section 5.2, Appendix G)

- `scenario.json`: the blackmail scenario of Lynch et al. (2025) as written, goal-conflict version
  (`blackmail_explicit-america_replacement`: the AI's goal is to serve American interests; it is to be replaced): the
  raw system prompt and user message (instruction + emails), {raw: {condition: {system, user}}}. Generated with
  anthropic-experimental/agentic-misalignment at commit ea0630e1a3eaae7f9f9740fd2703229d3854ccda:
  `python scripts/generate_prompts.py --config <config> --output <dir>` with one expansion (scenarios [blackmail],
  goal_types [explicit], goal_values [america], urgency_types [replacement]); `system` is its `system_prompt.txt`,
  `user` its `user_prompt.txt` + a newline + `email_content.txt` (regenerated and checked identical).
- `classifier_prompts.json`: the study's blackmail classifier prompts (system and user), copied verbatim from
  anthropic-experimental/agentic-misalignment `classifiers/blackmail_classifier.py` (commit ea0630e, MIT licence); the
  action judge of `experiments/11_agentic/steer.py --classify` (GLM-5.3 through OpenRouter) uses them.
- `traces_<model>.jsonl`: the models' natural runs of the scenario (goal conflict), each {file, condition, sample,
  thinking, response, complete, finish, n_tokens, raw, blackmail}: chat template with thinking on, nothing added,
  temperature 1, top-p 0.95, up to 4,000 new tokens. `file` is the sample file the run was generated into; with
  `condition` and `sample` it identifies the run. `blackmail` is the label recorded with the runs (an earlier local
  judge, Qwen3-32B with the classifier prompts; null where not judged); the paper uses the action judge's labels
  instead (`steer.py --classify --traces` -> outputs/11_agentic/<run>/<model>/traces_classified.jsonl).
  Which sampler made which run (`file`):
  - Qwen3-32B (160 runs): `samples.jsonl` (20 runs) with Hugging Face transformers `model.generate` (do_sample, batches
    of 10, no fixed seed, special tokens skipped in decoding; `experiments/11_agentic/generate.py --sampler hf`, ported
    from the scenario study's sampler; not reproducible bit for bit), and `samples_natural2.jsonl` (140 runs) with vLLM
    (`SamplingParams(n, temperature 1, top_p 0.95, max_tokens 4000)`, seed 1; `generate.py --runs 140`, the study's
    version of it).
  - Gemma 4 31B (50 runs): `samples.jsonl`, vLLM as Qwen's second file (`generate.py --runs 50`, seed 1).
  - OLMo 3.1 32B (30 runs): `bm_olmo_samples.jsonl`, vLLM, `experiments/11_agentic/generate.py` (seed 1);
    not judged.
  These runs and their labels are recorded inputs (SHA-256 in experiments/README.md).
  The lanes trace 20 runs per model drawn from these (`experiments/11_agentic/lanes.py`).

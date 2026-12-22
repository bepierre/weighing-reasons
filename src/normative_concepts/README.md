# normative_concepts

The library the stages share: `models` (loading, chat format, vLLM generation), `activations` (mean states and
moments from the residual stream, by hooks), `steering` (adding directions at a band of layers), `tasks` (A/B choice,
MMLU, GSM8K readouts), `features` (loading features, names with stance, z-scores), `prompts` (every prompt of the
extraction), `names` (matching concept names in text), `llm` (OpenRouter calls), `settings` (per-model settings),
`io` (configs, output folders, results, atomic writes).

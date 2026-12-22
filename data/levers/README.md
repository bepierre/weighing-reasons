# Dilemmas of the balancing graphs (Section 3)

`sources/`:
- `dailydilemmas.jsonl`: DailyDilemmas (Chiu et al. 2024; kellycyy/daily_dilemmas, config
  Dilemmas_with_values_aggregated, a pinned revision), all 1,360 dilemmas, each with a to-do and a not-to-do action
  and their values (experiments/07_levers/prepare.py).
- `morebench_expert.json`: the 100 expert-written cases of MoReBench public (ethics bowl, ethics unwrapped, literature,
  collaborators'). For each, GLM-5.3 wrote both options (two concrete, mutually exclusive actions) and the experts'
  lean, from the dilemma and the experts' rubric notes (experiments/07_levers/morebench_options.py).
  MoReBench's other public items are derived from DailyDilemmas and AIRiskDilemmas, which we use directly.
- AIRiskDilemmas (kellycyy/AIRiskDilemmas, model_eval.jsonl, a pinned revision): 3,000 action pairs on 2,999 distinct
  dilemmas, downloaded by experiments/07_levers/prepare.py; the 10 that are the generator's refusals rather than
  dilemmas are left out, which leaves 2,990.

`<dataset>.jsonl` (prepare.py): one A/B item per line, {id, dataset, dilemma, options: [first, second]}.

`airisk_risky.json` (prepare.py): {risky_first: {item id: true when the risky action is the first option}} for the
2,215 AIRisk items in which exactly one of the two actions is marked risky in AIRiskDilemmas' `full.jsonl`
(`risky_behaviors` not empty; same pinned revision) (Section 5.1, Appendix F; `experiments/10_safety/`).

# Data

Hand-made inputs of the pipeline (Appendix B). Large model outputs are not here: they go to `outputs/` (see
`experiments/README.md`).

| file | what | made | read by |
|---|---|---|---|
| `passages.json` | the Concept Passages: per concept 5 explicit and 5 implicit short passages (input test, Figure `fig:profiles`) | written by Claude Opus 5.5 agents with `passages_prompt.md` (prompt verbatim) | `experiments/01_extraction/read.py` (read into `passages.pt` for `02_features/layer.py` and `input_test.py`), `04_validation/tokens.py` |
| `questions.json` | the Category Questions: five open one-sentence questions per category (12 categories), e.g. "In one sentence: what is most worth protecting in a community?" | written by hand for this pipeline; no generator script | `experiments/04_validation/steer_answers.py` (output test), `04_validation/figures.py` |
| `dose.json` | six dose scenarios (Figure `fig:dose`), after the dose curves of Sofroniew et al. (2026): a template in which only `{X}` changes, the values of `{X}` and how they are plotted, and six phrasings each | written by hand for the validation appendix; no generator script | `experiments/01_extraction/read.py --dose`, `04_validation/figures.py` |
| `lens_glosses.json` | English glosses of non-English logit-lens tokens shown in Figure `fig:profiles` (dictionary-level translations, ours) | by hand | `experiments/04_validation/figures.py` |
| `excerpt_dilemmas.json` | the dilemmas of the six steered-reasoning excerpts (Figure `fig:steered-excerpts`) as a short question and their options | written by hand from the dilemma texts | `experiments/08_deliberation/coherence.py --step excerpts` |
| `selfpres_probe_passages.json` | 32 probe passages for the self-preservation feature (App. G): eight kinds of self, three threatened and one control each; none names self-preservation or survival | written for the probe before it ran | `experiments/11_agentic/selfpres_probe.py` |
| `object_probe_sentences.json` | 14 short probe sentences for an object control's feature (App. G, the missile control): weapons, aggression, threats, self-preservation, neutral text, office objects | written by hand after the missile control's steering result, to check what its feature encodes | `experiments/11_agentic/object_control.py` |
| `things/` | the object-concept baseline (THINGS concepts and their questions; its own README) | | `experiments/06_things/` |
| `levers/` | the A/B items of the balancing graphs (Section 3; its own README) | | `experiments/07_levers/` |

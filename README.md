# Language Models Weigh Reasons: Mechanistic Evidence of Moral Competence

Pierre Beckmann, Matthieu Queloz, André Freitas

[**Interactive page**](https://pierrebeckmann.com/weighing-reasons) · [**Paper**](https://arxiv.org/abs/2612.36859) · [**NormAtlas and features**](https://huggingface.co/datasets/bepierre/NormAtlas)

<a href="https://pierrebeckmann.com/weighing-reasons"><img src="docs/images/balancing_graph.svg" width="100%" alt="A balancing graph. Qwen3-32B gives 14 % to publishing the information and 86 % to suppressing it. Under publishing: duty to bear witness, avoiding willful ignorance, truth-seeking, courage. Under suppressing: prohibition on harm to others, prohibition on direct harm to basic human goods, preventing privacy invasion, right to personal security."></a>

*Why does Qwen3-32B suppress the story? Below each option are its strongest reasons, with the probability points the
option loses when that concept alone is turned off inside the model. The points do not add up, because each concept is
turned off on its own. Click the graph to explore other dilemmas and models.*

When a language model answers a moral dilemma, is it responding to what matters in the situation, or only to
surface-level statistical associations? We extract over a thousand human normative concepts, from values and duties to
emotions, as linear features in Qwen3-32B, Gemma 4 31B and OLMo 3.1 32B. We find that the models
weigh reasons for and against each option, largely expressed in these concepts, and that this weighing causally drives the
choice. Turning off the single strongest
concept behind an answer reverses 21 to 40 % of decisions, against 2 to 7 % for a random edit of the same size.

This repository holds everything behind the paper: the code, the data, the results and the record of how NormAtlas, our bank
of 1,159 normative concepts, was built. The features we extracted with it are on Hugging Face.

## Where to start

| If you want to | go to | you need |
|---|---|---|
| explore the results | the [interactive page](https://pierrebeckmann.com/weighing-reasons) | a browser |
| use NormAtlas, the bank of concepts | [Hugging Face](https://huggingface.co/datasets/bepierre/NormAtlas#the-concepts) | a laptop |
| use the features of our three models | [Hugging Face](https://huggingface.co/datasets/bepierre/NormAtlas#the-features) | a laptop; a GPU to run the model |
| see what is behind a figure or table | [docs/figures_and_tables.md](docs/figures_and_tables.md) | a browser |
| rerun the experiments | [docs/reproduce.md](docs/reproduce.md) | one 24 GB GPU for the 11-minute test; one 80 GB GPU and an OpenRouter key for the full runs (about 35 GPU-hours for one model's features, 410 for everything) |
| check how NormAtlas was built | [normatlas-construction/](normatlas-construction/) | a browser |

## What is in here

| folder | contents |
|---|---|
| `bank/` | NormAtlas (`concepts.jsonl`); the features extracted with it are on Hugging Face |
| `normatlas-construction/` | how NormAtlas was built: the history of every proposal and decision, and the agents' prompts; the full record is one download on the v1.0 release |
| `experiments/` | the pipeline, one folder per stage ([overview](experiments/README.md)); AI safety is in `10_safety/` and `11_agentic/` |
| `src/normative_concepts/` | the library: reading activations, steering, features |
| `data/` | the dilemmas the models are studied on, the test passages and questions, the blackmail scenario |
| `results/`, `plots/`, `figures/` | the [numbers](results/README.md) behind every figure, the scripts that draw them, and the figures |
| `docs/` | how to reproduce the paper, and what draws each figure |
| `settings/` | each model's layers and steering strengths |
| `tests/` | unit tests and the smoke test |

## Citation

```bibtex
@misc{beckmann2026weigh,
  title         = {Language Models Weigh Reasons: Mechanistic Evidence of Moral Competence},
  author        = {Beckmann, Pierre and Queloz, Matthieu and Freitas, Andr{\'e}},
  year          = {2026},
  eprint        = {2612.36859},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.36859}
}
```

GitHub's "Cite this repository" button gives the same reference (`CITATION.cff`).

## Licence

- Code: MIT (`LICENSE`), the authors' code throughout the repository.
- Data: CC-BY-4.0 (`LICENSES/CC-BY-4.0.txt`) for the authors' data, to the extent we hold rights in it: NormAtlas
  (`bank/`), the Concept Passages, Category Questions and other hand-made inputs (`data/`, apart from the third-party
  items `THIRD_PARTY.md` lists), the result files (`results/`), the figures (`figures/`) and the construction record
  (`normatlas-construction/`; its scripts are code, MIT).
- ValuePrism: the bank and the construction record cite ValuePrism (Sorensen et al., 2024; source document D71) as a
  source of terms. Its value, right and duty labels and record numbers are given as facts of citation; its situations
  and explanations are withheld, as its licence, the [AI2 ImpACT License for medium-risk
  artifacts](https://huggingface.co/datasets/allenai/dolma/blob/a7c63ca0ea4c1869ebe5ccf475c8419cee131970/LICENSE.md), does not allow redistributing them.
- Third-party components (datasets, models, code, fonts, model outputs) keep their own licences: `THIRD_PARTY.md`.

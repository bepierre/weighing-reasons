# Guide for agents

This repository holds the code, results and data of the paper *Language Models Weigh Reasons: Mechanistic Evidence of Moral
Competence*. People will mostly ask you to check a claim, look something up, redraw a figure, or use the features. All of
that works without a GPU, except running the models themselves.

## Three things that are easy to mix up

- **NormAtlas** is a bank of 1,159 human normative concepts (`bank/concepts.jsonl`). It says nothing about any model.
- **Features** are directions extracted from a model with NormAtlas as the starting point. They are not in this repository but
  on Hugging Face (`bepierre/NormAtlas`, folder `features/<model>/`).
- **Reasons** are what a model weighs. Concepts articulate them, and features let us measure them. The paper never says that a
  model weighs concepts.

## Where things are

| to find | look in |
|---|---|
| the number behind a figure, table or sentence | `docs/figures_and_tables.md` maps each figure and table to its script, its file in `results/` and the experiment that wrote it; `results/paper_numbers.json` holds numbers quoted in the text; `results/README.md` explains every file |
| how something was computed | `experiments/README.md`, then the stage's folder; the library is `src/normative_concepts/` |
| layers, steering bands and pushes | `settings/<model>.yaml` |
| a concept, its definition and sources | `bank/concepts.jsonl` (one JSON object per line) |
| where a concept came from, and what was considered and dropped | `normatlas-construction/history.csv` (`in_final` false: dropped), columns explained in the README beside it |

## Checking

```bash
pip install matplotlib numpy pandas pyyaml                 # enough for every figure and table
python plots/tables.py --out /tmp/tables                   # then compare with results/tables/ (Tables 3 and 4: bank/make_appendix.py)
python plots/fig_where.py --out /tmp/figs                  # any figure; --out keeps the paper's files untouched
```

The full construction record is a download on the v1.0 release. After unpacking, `python3 verify.py` inside it checks that the
record is complete and unchanged.

The scripts above redraw the paper from its result files. They do not recompute the results. For that see `docs/reproduce.md`: the smoke
test takes 11 minutes on one 24 GB GPU, the full runs about 410 GPU-hours. Before you start a run, tell the person what it
costs. Steps that call OpenRouter spend their money and run only with `OPENROUTER_OK=1`; never set it without asking.

## Using the features

- For each model, `features/<model>/layer<L>/` has `features.safetensors` (`directions`, `mean`, `scale`), `index.parquet` (what each
  row stands for, with its test scores) and `config.json`. `band<a>-<b>/` has the directions for steering.
- Use the rows with `kept` true, as the paper does.
- Rows are in a different order in each model. Join on `concept_id`, never on the row number. A row can stand for several merged
  concepts (`members`), so look a concept up there if its own id is missing.
- `label` gives the stance: the feature of the vice *greed* is "avoiding greed", and steering it up moves the model away from greed.
- Similarity: `directions @ directions[i]` (the rows have unit length). This needs no GPU.
- Activity on a text: average the hidden states over the tokens, then `(directions @ h - mean) / scale`. Layer `L` is
  `hidden_states[L]`, the input of block `L`.
- Steering: skip the chat template's first tokens (`header_tokens`). An edit there moves the answer whatever the direction. In Gemma,
  the blocks are under `model.language_model.layers`. The dataset's `DETAILS.md` has tested code for both.
- Random directions are no fair control in Gemma unless they are matched in size (Appendix D.4).

## Reading the results with care

- The probability points in a balancing graph do not add up: each concept is turned off on its own.
- Figures show one example each, usually Qwen3-32B. The tables have all three models and the controls.
- A feature that is active shows that its concept is represented, not that it drove the choice. The paper's causal claims rest on
  turning features off and steering them (Tables 1 and 2).

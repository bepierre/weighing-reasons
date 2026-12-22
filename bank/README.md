# NormAtlas: the normative concept bank

The list of concepts the paper studies (also on Hugging Face: https://huggingface.co/datasets/bepierre/NormAtlas): **1,159 normative concepts in twelve categories**, with **8,387 source
entries** from 75 processed source documents (81 works) and two reviewer selections. It was built from a fixed taxonomy
in three source passes, followed by review, pruning and a manual selection of 16 reasoning procedures (Appendix
"Construction of the normative concept bank"). After review found a gap in personal attachments, family and friendship,
six works on personal relationships (D74-D79, counted in pass 1) added 30 concepts and the reviewer identified 24 more
(source entries `H02`; the procedures are `H01`).

The paper's features and results (extraction run `final`, `experiments/config.yaml`) use all 1,159 concepts. The
pipeline's rules and cut-offs were fixed on the 1,105 concepts of the audited three-pass bank (the ids before C1721).

| category | concepts | | category | concepts |
|---|---:|---|---|---:|
| value | 300 | | virtue | 112 |
| disvalue | 72 | | vice | 92 |
| right | 144 | | emotion | 67 |
| duty | 167 | | reactive attitude | 15 |
| prohibition | 90 | | motivational state | 63 |
| permission | 21 | | procedure | 16 |

## Files

| path | contents |
|---|---|
| `concepts.jsonl` | the bank, one concept per line: `id`, `name`, `category`, `definition`, `sources` (document, term, locator), `related` (cross-category links) and, for the 166 concepts specific to AI assistants, `assistant_specific`. SHA-256 `9f560532…5b40f3`. It is the construction record's final bank (SHA-256 `1ca60860…4311b`; the new concepts' source entries keep the audit's `pass: 4` tag), which `normatlas-construction/bank.jsonl` holds with ValuePrism text and local paths masked (its `redactions.json` gives both hashes). This release copy differs from the audit package only by removing the `where_found` field (the copy in which an agent found each source), the quoted ValuePrism explanation text from 263 ValuePrism source notes (161 of them are now empty), and the quoted ValuePrism situation text from 336 ValuePrism locators (now `situation: [not distributed]`, as in the Hugging Face table and the construction record), so that ValuePrism is only cited; the concepts, terms, labels and record numbers are unchanged. The previous copy (SHA-256 `24cc4d87…520b4e`, with the situation text) was the one the paper's runs read; the pipeline never reads the locators, and the appendix tables and `results/` are byte-identical with either copy. |
| `specificity.json` | every concept labelled general or specific (Appendix B.2; three runs of `specificity_prompt.md`, specific if any run says so), with the three runs' votes for the first 1,105; read by `experiments/02_features/features.py` (sharpening) |
| `specificity_prompt.md` | the labelling prompt, verbatim |
| `methodology.md` | the construction protocol as it was run |
| `records/` | four records from the construction audit: the source register (`source-register.jsonl`), the bibliography (`references.json`), the selection rationales and access notes (`selection-notes.json`), and the appendix prose (`construction.md`, the three-pass draft). The first three are byte-identical to the audit plus six appended entries each for D74-D79 (from `normatlas-construction/pass-4-audit/sources.json`, the briefs and `methodology/personal-gap-filling.md`) |
| `references_corrections.json` | three hand-checked corrections to `records/references.json` (two subtitles, one DOI), with evidence |
| `make_appendix.py` | writes the bank's two appendix tables (`results/tables/bank-taxonomy.tex`, `bank-sources.tex`), its counts (`results/bank_numbers.tex`) and the 83 references (`results/bank_sources.bib`); checks the counts, the bank's hash and that every source entry cites a processed document or a reviewer selection |

The extraction uses only the category and the concept name (dilemma writing and answers); the definitions served
selection and consolidation, and are read by the specificity labelling and by the agents of Appendix C
(`experiments/05_geometry`).

## Construction audit

The full construction record is in `normatlas-construction/` (its `README.md` explains it): every dispatched prompt,
agent proposal and flag, reviewer decision, bank snapshot and identifier mapping, by pass (passes 1-3, pruning and
the procedures in `audit-package/`; the personal-relationships pass in `pass-4-audit/`), a readable history table
(`history.csv`, one row per event), and hashes that its `verify.py` checks (standard library, no
network). Copies of third-party source documents and ValuePrism text are not distributed there, as ValuePrism's
terms and the works' copyright require; the record lists their hashes.

## Provenance

The final bank, the methodology and the records above come from the construction record in `normatlas-construction/`
(passes 1-3, pruning and the procedures in `audit-package/`; the personal-relationships pass and the 1,159-concept
bank in `pass-4-audit/` and `bank.jsonl`). `make_appendix.py` writes the appendix's LaTeX in place of the audit's
`render_appendix.py`, which writes Markdown.

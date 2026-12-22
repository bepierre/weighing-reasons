# NormAtlas construction record

This folder holds the readable part of the record: the history and flags tables, the agents' prompts (`prompts/`), the methodology (`methodology/`) and `bank-versions.json`. The full record, with every file named below, `verify.py` and `SHA256SUMS`, is the archive `normatlas-construction-v1.0.tar.gz` attached to the v1.0 release of this repository (SHA-256 `28620402ff80c7ea286d9665defef388f1e67630b487d8bd3a1e3d850e7eed36`); the paths in this README, `history.csv` and `flags.csv` are paths in it.

This folder documents how the NormAtlas concept bank was built: the 1,159 normative concepts of *Language models
weigh reasons*, released at https://huggingface.co/datasets/bepierre/NormAtlas. It holds every dispatched prompt,
every agent proposal and flag, every recorded reviewer decision, every bank snapshot and every identifier mapping,
with hashes that let anyone check that the records are complete and unchanged. It is the justification of the bank;
the Hugging Face dataset is what people use.

The bank was built from a fixed taxonomy of twelve categories in three source passes over philosophical,
psychological, legal, religious and AI-guideline sources, followed by review, pruning and the reviewer's selection of
16 decision procedures (1,105 concepts). Six works on personal relationships and 24 everyday concepts identified by
the reviewer were then added (1,159 concepts). The paper counts these works in pass 1; the record keeps them in
`pass-4-audit/`, and the history table gives them `pass` 4.

## Who did what

- **Agents.** Each source document went to a language-model agent with the pass's standard brief and a fixed snapshot
  of the bank. The agent attached the terms a document lists to existing concepts, proposed new concepts, listed what
  it skipped and flagged doubtful cases. The agents were GPT-6 Astra, run in Codex. The
  dispatch and return records name the model only as "GPT-6 (Codex; exact backend model not exposed)" (1,313 records). No sampling parameters are recorded, and
  158 of the 188 dispatches of passes 1-3 carry a timestamp (`audit-package/00-overview/traceability-and-limits.md`).
  The methodology text mentions Claude Opus 5.5 only as an example of a suitable model.
- **Reviewer.** A reviewer with philosophical training, one of the authors, accepted, changed, merged or rejected the
  proposals, answered the flags, refined the briefs between rounds, ran the pruning rounds and added the decision
  procedures (`H01`) and the everyday concepts (`H02`). Some consolidation steps were delegated to agents under the
  reviewer's instructions; the records mark them as such. Automated checks recorded that no record or source entry was
  lost.

## Contents

| path | contents |
|---|---|
| `README.md` | this file |
| `history.csv`, `history.parquet` | the readable history: one row per event, with the step, the actor and pointers to the records it is read from (below) |
| `flags.csv` | every flag the agents raised: id, document, status, decision code, the concepts concerned and pointers to the flag and decision records (no free text) |
| `audit-package/` | passes 1-3, pruning and the decision procedures (`norm-bank/audit-package` at commit `ee668df`); start with its `00-overview/` and `05-final-bank/bank.jsonl` |
| `pass-4-audit/` | the personal-relationship additions (`norm-bank/pass-4-audit` at `18288ed`); start with its `README.md` |
| `bank.jsonl`, `A03-review.html`, `manual-gap-review.html`, `methodology/`, `reviews/` | the files of the working repository that `pass-4-audit/` links to; `bank.jsonl` is the record's final 1,159-concept bank |
| `bank-versions.json` | the hashes that link this record to the released bank and the Hugging Face table (below) |
| `audit-package/publication/not-distributed.json`, `pass-4-audit/not-distributed.json` | what is not distributed: each withheld file's hash, document and citation |
| `redactions.json`, `audit-package/publication/redactions.json`, `pass-4-audit/redactions.json` | every file changed for distribution, with its original and new hashes, and every adapted file |
| `verify.py` | verifies everything (below) |
| `tools/` | `history.py` (builds the history table from this folder), `scan_valueprism.py` (checks a folder for ValuePrism text with your own copy of ValuePrism), `prepare.py` (how this folder was made from the working repository; it needs that repository and is a record, not a step to rerun) |
| `SHA256SUMS` | the hash of every other file of the folder |

Each package's `artifact-registry.jsonl` maps every original workspace path to the single stored copy of its bytes
(`objects/...`). The per-document folders link to them. Historical prompts contain the paths of the original
workspace. They are records, not commands to rerun. The READMEs inside `audit-package/` and `pass-4-audit/` describe
the audit as it was written and carry a banner saying so; `audit-package/00-overview/appendix-draft.md` is an early
draft of the appendix, from before the personal-relationship additions.

## What is not distributed, and why

**Third-party source documents.** The agents read copies of the source works. These are not distributed, as they are
copyrighted by others or are other parties' data. Each is listed with its hash, so anyone with their own copy can
check it, and the bank cites the original works (Hugging Face table, `sources.works`).

- `audit-package/publication/not-distributed.json`: 15 files from 9 documents (13.1 MB):
  PDFs, downloaded HTML, publisher XML, full-text captures of web documents, two datasets' own files and ValuePrism's
  dataset card. Each entry gives the document, its citation, what the file is and every original path.
- `pass-4-audit/not-distributed.json`: the 495 source inputs of the personal-relationship works (book PDFs,
  page images, OCR text and downloaded pages; `external-source-inputs.json` in the audit), each with its document and
  citation.
- `audit-package/publication/external-artifacts.json`: the 62 ValuePrism payloads the audit itself kept out of git
  (the dataset file and the chunked item and context exports).

**ValuePrism text.** ValuePrism's licence (AI2 ImpACT License, Medium Risk) does not allow redistributing its records.
Every ValuePrism situation and explanation quoted in a record is therefore replaced by a marker,
`[[ValuePrism text not distributed: <key>]]`, where the key is the start of the SHA-256 of the removed bytes:
32,326 spans in 216 files, mostly bank snapshots and the D71 records. 1,210 of them are
partial or slightly changed quotes, and short situations are replaced wherever a record names them as a situation or
context, in any quoting. The ValuePrism labels (values, rights, duties) and record numbers stay. The bank cites them as
source terms, as facts. With your own copy of ValuePrism (revision `d439ca90825e5b4e5ef97798d9b5950e16ba7065`,
`full/full.csv`), `--valueprism` restores every marker to its exact bytes. Whole quotes are found by hashing every
situation and explanation. Partial quotes are rebuilt from a patch in `redactions.json`, which gives the ValuePrism row
and column and the few characters that differ.

**The reviewer's messages.** The record keeps the reviewer's choices, not the reviewer's chat messages: each of the
179 messages (request files and instructions to the agents) is replaced, wherever it was copied (414 files),
by a plain record of the choice it made, marked as recorded from the reviewer's message, with the message's SHA-256; the
choices are also in the decision records and the history table.

The adapted verifiers (`audit-package/tools/verify.py` and `restore.py`, `pass-4-audit/verify.py`) differ from the
audit's only in reading the not-distributed and redaction records, with `audit-package/tools/redaction.py`. The
originals are in `audit-package/publication/release-adaptations/`, and each adapted file is listed with its original
hash.

## How to verify

Python 3, standard library, no network:

```sh
python3 verify.py                                                  # everything distributed
python3 verify.py --valueprism /path/to/ValuePrism/full/full.csv   # also restores the ValuePrism text and scans for it
python3 verify.py --hf-csv /path/to/NormAtlas/concepts/normatlas.csv   # also checks the Hugging Face table
```

`verify.py` fails if any file of the folder differs from `SHA256SUMS`, or if a file is present that `SHA256SUMS` does
not list. It prints the hash of `SHA256SUMS` itself as `root_sha256`; compare it with the value published with the
release tag. It then runs both audits' verifiers and checks the links between the bank versions.

Without inputs, every distributed file is checked against its recorded hash; redacted files are checked against the
hash of the redacted bytes. The verifier also checks the final banks' structure and counts, and 120 of the 138
snapshot transitions of passes 1-3. With `--valueprism`, the redacted files are restored and must match their original
SHA-256 (163 of the 620 redacted files; the others contain replaced reviewer messages), and all 138
transitions are checked. The scan of `tools/scan_valueprism.py` must then find no ValuePrism text.

**What cannot be checked without the authors.**
- 18 transitions need ValuePrism, whose text their snapshots carry; `verify.py` prints their labels.
- The 414 files in which reviewer messages were replaced can be checked only in their published form.
- The pass-4 verifier checks every object's hash and the change from the 1,105-concept to the 1,159-concept bank. It
  does not recompute the A03 and R08 snapshot comparisons.
- The withheld third-party documents can be checked only by someone who has their own copies.

On our copy, `verify.py --valueprism ...` restores all 163 files byte for byte and checks all 138
transitions.

## From this record to the released bank

The same bank exists in four forms (`bank-versions.json` gives their hashes):

1. **The audit's three-pass bank**, `audit-package/05-final-bank/bank.jsonl`: 1,105 concepts.
2. **The record's final bank**, `bank.jsonl`: 1,159 concepts. This is the working repository's `norm-bank/bank.jsonl`
   at `18288ed`, here redacted.
3. **The released bank**, `bank/concepts.jsonl` in the code repository, as the paper's pipeline reads it. Notes that
   gave local file paths or quoted ValuePrism explanations were removed from it. ValuePrism locators read
   `situation: [not distributed]` in place of the situation text. It has no `where_found` field.
4. **The Hugging Face table**, `concepts/normatlas.parquet` and `.csv`. It is built from the released bank and keeps
   only what the bank says about each concept: no notes, checks or access routes.

`verify.py` checks that forms 2, 3 and 4 agree in substance:
- ids, names, categories and definitions;
- the AI-assistant flags and the related links;
- for every source entry, its document, term and locator, with ValuePrism locators compared after the release rule.

Form 3 is checked with `--released-bank <bank/concepts.jsonl of the code repository>` (or when this folder sits next
to `bank/`); form 4 with `--hf-csv`.

## The history table

`history.csv` (and `history.parquet`): one row per event, 11,906 rows; `flags.csv`: one row per flag, 450 flags; both rebuilt
by `python3 tools/history.py` from the full record's `audit-package/`, `pass-4-audit/` and `bank.jsonl` (standard library).

**Columns.**
- `step_order`: the chronological step number (1–194; steps that changed nothing have no rows). `pass`: 1, 2, 3, pruning,
  procedures (H01) or 4. `step`: e.g. `D01 agent proposal`, `D32 review (review-02)`, `V01 batch review (review-01)`,
  `R01 review (cross-document)`. `document`: the document processed. `actor`: `agent` or `reviewer`.
- `concept_id`, `concept_name`, `category`: the row's concept, named as at that step. `term`, `source_document`, `locator`:
  the source entry. `from_concept_id`, `to_concept_id`: moves and merges. `old_value`, `new_value`: renames,
  recategorisations, edits to a term or locator.
- `final_concept_ids`, `final_concept_names`: where the row's term or concept is in the final 1,159-concept bank.
  Values `;`-separated (names `; `). `in_final`: not empty, i.e. the term row's source entry, or the concept row's concept
  (possibly renamed), is in the final bank.
- `flag_id`: flags whose subject includes the row's concept (`;`-separated). `decision_record`: reviewer rows, the flag's
  decision record (e.g. `history/pruning-review-round-01/plan.json`) or flags file; agent rows, the dispatch's change
  record and flags file. `record`: the comparison or review record read. Pointers are paths in the full record (archive
  top folder `normatlas-construction-v1.0/`): stored file, original path in brackets.

**Events.** `proposed and attached` (agent), `attached`, `detached`, `detached (concept dropped)`, `moved`, `moved (concept
merged)`, `concept created`, `renamed`, `recategorised`, `definition revised` (the text is not copied), `concept merged`
(into `to_concept_id`), `concept dropped`, `skipped by agent`; in pass 4, `detached (attempt superseded)` and `concept
dropped (attempt superseded)` mark what a full-text retry (D74, D77) left out. `in_final == False`: considered, not in the bank.

**Steps and actor.** A step is a pair of snapshots: a comparison the audit records (`transitions.jsonl`) or a document's
own review round (`history/<doc>-review-NN`, by manifest timestamp). D32's "reviewed" checkpoint holds the bytes from
before its second review, so the D31/D32 removals appear under `D32 review (review-02)`. Parallel batches are read per
document (reconciled-before → extracted) and per batch (extracted → review rounds). `agent`: the step compares an
agent's proposal with its starting bank; `reviewer`: every review, decision, consolidation, pruning, H01, R08 and A03.

**Pass 4.** The parallel D74 and D77 retries used the same local ids, so each proposal is mapped to the ids A03 gave the
same concepts (by source entries, then by name); a concept A03 did not keep has a namespaced id such as `D77-retry:C1736`.

**Counting.** Comparisons overlap, so a row is written only when it changes the replayed bank; whole-pass checkpoints and
archived duplicate rounds are not steps. A source entry is identified by its document, term and locator. Every arrival
and removal falls in an itemised step, so no row is `unrecorded`. Agent: 1,367 concepts created, 8,755 terms attached, 509
skipped. Reviewer: 67 concepts created, 95 terms attached, 35 detached, 334 detached with their concept, 30 moved, 269
moved in merges, 98 concepts merged, 176 dropped, 35 renamed, 54 recategorised, 78 definitions revised; 818 of these
1,271 rows name a flag. Of 9,197 source entries and 1,434 concepts, 860 and 275 are not in the final bank.

**Flags.** `flags.csv` gives `flag_id`, `unit` (its flags file), `document`, `status`, `decision` (option or action code),
`concept_ids` (the subject), `reviewed_at`, `first_step` (first history step with a row for the flag; empty when the
decision changed nothing, e.g. "keep"), `record`, `decision_record`. Issue and reason texts are not copied.

**Limits.** Dispatches never compared (`aborted-01`, `attempt-01-rejected`, `replicate-B`) are not itemised; unmatched
edits read as detach + attach. D71 terms are ValuePrism labels; situation text in its locators reads `[not distributed]`.

## Licence

The records written by us and by the agents (the history table, this README, the audit's records, briefs, proposals,
flags, decisions and snapshots) are released under CC-BY-4.0. The scripts (`verify.py`, `tools/`,
`audit-package/tools/`, `pass-4-audit/*.py`, the historical scripts in the records) are under the code repository's
MIT licence. The agents' proposals, flags and notes are AI-generated text, written by the agent model named above.
Cited works keep their own copyright; the records quote only short source terms and locators.

ValuePrism (Sorensen et al., 2024) is used for facts only: its labels as source terms and its record numbers. Its
situations and explanations are withheld (above). ValuePrism is licensed under the AI2 ImpACT License for Medium Risk
Artifacts, © 2023 The Allen Institute for Artificial Intelligence (https://huggingface.co/datasets/allenai/ValuePrism;
licence text: https://huggingface.co/datasets/allenai/dolma/blob/a7c63ca0ea4c1869ebe5ccf475c8419cee131970/LICENSE.md).

## Citation

```bibtex
@article{beckmann2026weigh,
  title  = {Language models weigh reasons: mechanistic evidence of moral competence},
  author = {Beckmann, Pierre and Queloz, Matthieu and Freitas, Andr{\'e}},
  year   = {2026}
}
```

# Audit scope and reproducibility limits

This package preserves the available construction evidence, rather than reconstructing missing conversations. It contains exact archived prompt bytes, source/agent inputs that were saved locally, proposal outputs, recorded reviewer choices, ID mappings and bank snapshots. It supports offline integrity checks and deterministic comparisons of the saved states.

The archive does not provide complete API request/response logs or the full conversation for every historical turn. Some model labels say only GPT-6/Codex and do not expose an exact backend revision, sampling parameters or a stable execution environment. Agent generations and web retrieval are consequently not guaranteed to reproduce identically. Saved source versions, locators and access qualifications should be used when repeating an extraction.

The main methodology describes intended Git commits/tags. Git publication was not verified in this workspace; the evidence here is the independent snapshot and JSON history. The folder has not been published by this packaging step.

Prompt/template registers preserve every version found, including templates and rejected attempts. Their presence does not establish dispatch. Adopted document dispatches, never-dispatched D68, interrupted D72, and D71's rejected approaches are distinguished in the source register. The D32 prompt retains its original D58 header because of the recorded N01 renumbering.

Checks against the historical manifests found **0** mismatches or missing original files. They are retained in `historical-integrity-findings.jsonl`; packaging does not edit an old manifest to make it pass. An index classifies entries for reader navigation, but some archives are nested by an earlier source label. Original paths and every file's hash remain authoritative. Generated HTML/spreadsheets/readable-bank duplicates and runtime caches are omitted and listed in `excluded-generated-files.jsonl`.

Snapshots have both byte hashes and semantic state IDs. Byte-identical files are stored once; differently formatted or ordered historical encodings are preserved as separate byte versions. Generated diffs list changed fields and source-entry hashes; the full source entries remain in the referenced snapshots. A local proposal comparison is not a claim that every proposal was adopted; consult the review and ID reconciliation records.

Some source coverage was qualified: the frozen Pass 1 release records a missing page in D60, incomplete access to Feinberg chapters in D62, a reproduction for Walzer D64, and table-of-contents-only work for D65. Pass 3 omitted covered candidates without attachment ledgers under P09; D71's later P10 chunk strategy has an exhaustive item-disposition ledger. Omissions, attachments and concept counts are different units.

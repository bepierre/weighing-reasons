# Draft appendix: Construction of the normative concept bank

## Taxonomy and scope

We populated a taxonomy of normative concepts in three passes, followed by review and pruning. The taxonomy supplied the categories to be filled; the documents supplied candidate concepts and supporting terminology within those categories. Its scope includes moral, prudential, epistemic, aesthetic and social reasons: considerations that can count for or against actions, attitudes or states of affairs. It distinguishes evaluative goods and harms, deontic standings and requirements, character traits, and attitudes that can figure in normative reasoning.

The final source-extraction taxonomy has eleven categories in four families (Table A1). These distinctions concern a concept's normative role, so the same word can warrant separate records when it names, for example, a good to promote and a character trait. Synonyms and narrower formulations within a role were generally consolidated. The taxonomy was refined during construction: prohibitions and permissions were distinguished from duties, and the reviewer later selected reasoning procedures as a twelfth category. The archived prompts preserve the categories used at each stage.

{{TAXONOMY_TABLE}}

Each record contains a name, category, short definition, source terms and locators, and any intended cross-category links. Downstream extraction uses the category and concept name; definitions supported selection and consolidation. Categories and names therefore had to remain understandable without relying on the glossary.

## Source selection and the three passes

Source selection was purposive. We sought complementary, inspectable inventories that could populate the taxonomy across normative roles and domains. The collection is neither an exhaustive literature review nor a statistically representative sample of normative thought. Table A2 specifies the contribution sought from every processed source; the references below identify the works. A document ID denotes an extraction task and can encompass more than one work.

**Pass 1: Broad conceptual coverage.** Theoretical and enumerative sources supplied an initial inventory. Psychological value taxonomies and accounts of capabilities and well-being supplied candidate goods; epistemology, aesthetics, law and accounts of harm extended the domains considered. Rights instruments, duty lists, deontic theory and applied ethics supplied claims, requirements and constraints. Historical and contemporary accounts of character, affect and motivation supplied virtues, vices, emotions, reactive attitudes and desires. Sources from several philosophical and religious traditions broadened the candidate pool; selection did not require adopting their doctrines. Later additions targeted underrepresented prohibitions and political concepts. The sources were chosen for identifiable lists, divisions or explicitly named concepts rather than to extract every claim in each work.

**Pass 2: AI-assistant contexts.** Claude's constitution and OpenAI's Model Spec supplied explicit guidance for assistant conduct; *Values in the Wild* supplied an empirical taxonomy of values expressed in assistant interactions. Together they allowed normative concepts specific to these contexts to enter the bank while attaching already-covered material to existing records. New source entries were marked as Pass 2 evidence, including attachments, and new records recorded whether they were assistant-specific. General names were preferred when they expressed the concept adequately.

**Pass 3: Selective gap filling.** ValueBench supplied dimensions assembled from psychometric inventories, and ValuePrism supplied situated values, rights and duties. A final targeted review used the 171 emotion terms in Sofroniew et al. (2026). This pass sought clearly missing concepts useful in everyday normative reasoning, especially moral dilemmas. Covered candidates were omitted without recording attachments, to reduce unnecessary work; fine-grained, peripheral or unclear candidates could be skipped. ValuePrism was ultimately screened through exhaustive disjoint chunks of its unique typed entries, followed by duplicate-proposal consolidation and review. Earlier whole-source attempts were rejected and remain in the audit.

The aesthetic sources D14 and D15 were skipped after review narrowed aesthetic coverage. AIRiskDilemmas (D68) and DailyDilemmas (D72) were excluded because they are used for paper evaluation; neither contributed evidence to the final bank. D68 was never dispatched, whereas D72 was interrupted after dispatch. The resulting source register contains 69 processed extraction tasks: 63 in Pass 1, three in Pass 2 and three in Pass 3.

## Extraction, review and preservation

Extraction agents received saved, filled prompts and fixed bank snapshots. They proposed additions, source attachments where required by the pass, and flags for substantive ambiguities or changes to existing concepts. Automated comparisons checked preservation of prior records, evidence and identifiers. The human reviewer accepted, modified, merged or excluded proposals; explicitly delegated consolidation decisions were also recorded. Instructions were refined prospectively in response to review, including category distinctions and source-specific scope. Actual dispatches, rejected approaches and supplemental interventions were retained. Operational scheduling and reconciliation details are available in the repository.

Three independent final reviews proposed pruning for (i) clarity from category and name alone, (ii) unnecessary duplication, and (iii) excessive specificity or weak everyday relevance. Changes were applied after human review. The reviewer then selected 16 reasoning procedures as a separate category; a subagent supplied glossary descriptions without external lookup or changing the selections. These procedures were manually selected rather than extracted from an additional document collection. The final bank contains 1,105 records in twelve categories.

The accompanying audit package organizes preserved prompts, available inputs and outputs, decisions, identifier mappings and before/after snapshots by pass. Hash checks and deterministic snapshot comparisons support inspection of the recorded history. Source-entry locators distinguish primary text, reproductions, summaries and other evidence; citing a work here does not imply that its full text was read. Regenerating agent outputs may vary with model and source availability.

## Document-level selection rationale

Table A2 links each processed extraction task to its intended contribution. These rationales summarize the recorded source scopes; they are not a preregistered selection plan or a claim that every candidate was retained. Full bibliographic entries follow, grouped by pass and alphabetized within each group. Shared works are listed once; multi-work tasks have multiple entries.

{{SOURCE_TABLES}}

## References

The entries use APA-style author–date formatting. For classical works, the identifiable translation or digital edition is specified where available. An undated digital edition is marked *n.d.* rather than assigned an unverified publication date. Original-work dates, when recorded, are distinguished from edition dates. The archived source locators remain authoritative for the precise passage and access route used.

{{REFERENCES}}

## Source access and edition notes

{{ACCESS_NOTES}}

## Editorial note

This draft summarizes the recorded construction history. It does not claim an unchanged preregistered protocol, exhaustive source coverage, or that every consulted edition has complete publication metadata. The detailed audit retains methodological revisions and rejected attempts even when they are summarized briefly here. The taxonomy is the study's organizing scaffold; the source bibliography documents the inventories used to populate it and does not establish a single external origin for that scaffold.

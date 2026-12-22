# Normative concept bank workflow

Follow `methodology/bank_creation.md` and the user's sequential review protocol.
By default the main agent launches one document subagent at a time, in table order.
Give that subagent the complete filled agent brief, saved in `briefs/Dxx.txt`.
Wait for it to finish, validate the additive edit against the saved baseline,
and present the human reviewer with counts and a numbered list of flag actions.
Outside the V01 parallel exception below, do not launch the next document until the reviewer has chosen the actions and
the decisions have been applied and preserved.

The reviewer explicitly clarified during D04 that the protocol must be followed
closely for the paper and document agents should exercise their own judgment.
Give future agents only the methodology's complete brief with its slots filled.
Use that filled prompt as the task message. Do not append extra instructions,
prior-review commentary, interpretive coaching,
scope restrictions, candidate mappings, or classification policies beyond that
brief. Let the reviewed bank convey prior concept decisions. The main agent
runs the prescribed additive checks and presents the agent's counts and flags;
the human reviewer decides substantive changes. Preserve the actual dispatched
briefs and record any supplemental interventions honestly in the audit trail.
For each agent, wait for its completed reply and then run the prescribed
check. Do not send follow-up guidance while the agent works.
Launch with `fork_turns="none"` so the agent receives the filled prompt without
inheriting the surrounding review conversation.

After every extraction, report new concepts by each of the eleven categories,
source items attached to preexisting concepts, and total skipped items. Explain
the count unit; multiple survey terms can support one concept. Do not confuse
attachments with reviewer-authorized merges of existing concept records.

Keep full JSON bank snapshots before and after review for every document, plus
all flags, skipped items, generated changes, and exact reviewer decisions. Save
separate numbered snapshots for successive review modification rounds. Never
overwrite an existing snapshot or reuse a concept or flag ID. The readable bank
is generated from `bank.jsonl`, never edited by hand. Present extraction counts
and flags before refreshing the HTML. After the reviewer chooses the actions,
apply and preserve those decisions, launch the next document agent, then update
`workflow.json` and refresh the HTML with `python3 scripts/render_html.py` while
that agent runs. HTML updates must not delay reporting flags or launching the
next agent. If no next document remains, refresh after the final review.

The user has requested a GitHub repository. GitHub connection is pending; do not
claim publication or commits until verified. Initial creation of `.git` was
denied by the workspace permissions. Preserve the independent JSON history.

Document subagents may edit only the files specified in their individual brief,
must preserve all existing records and entries, and propose substantial changes
as flags. They must not launch further subagents.

After D29, the reviewer's final migration rule M03 converts only existing duties
whose current names begin "duty not to" into prohibitions named "prohibition on".
All other existing names and categories remain unchanged. Definitions, IDs,
sources and links are preserved. M01 and M02 proposals were not applied; their
actual briefs and process records remain in the detailed audit. Historical
dispatched briefs remain unchanged. The revised document brief applies after
migration. The reviewer subsequently requested consecutive document numbering
under N01: Von Wright is D32, and the previously planned D32–D57 are D33–D58.
Sources already processed through D31 are unchanged. The actual Von Wright
dispatch used the old D58 label; its prompt and raw outputs are preserved in the
renumbering archive and mapped to D32. Follow the current methodology table.

P03 applies from D36 to sources whose table category is Virtues. Fill the
methodology brief's VIRTUE_SCOPE_NOTE slot with its approved main-virtues note;
leave the slot empty for other source categories. D35 used its normal full
brief. Preserve all historical dispatches unchanged.

V01 is the reviewer-authorized parallel exception for the remaining virtue
sources D36–D43. Launch up to three source agents concurrently, each receiving
only its complete filled brief and its own copy of the reviewed D35 bank.
Run each agent's additive check against that common baseline. Preserve raw
outputs and document-local concept IDs before reconciliation. Reconcile results
in table order, assigning unique canonical IDs and merging clearly identical
new concepts while preserving sources, destination names and definitions.
Record every local-to-canonical ID mapping and automatic duplicate merge.
Substantive ambiguities remain flags for human review. Existing canonical
concepts are not merged with each other without explicit reviewer choice.
The batch is reviewed before D44.

V02 is the subsequent reviewer-authorized parallel batch for vice sources
D44–D46, using the same isolation, validation, reconciliation and audit rules.
Use the analogous main-vices note and fill NEXT_CONCEPT_ID from historical
allocations, including retired IDs. These starting IDs are local to each
parallel proposal copy; canonical IDs are assigned on integration.

E01 is the reviewer-authorized parallel exception for emotion sources D48–D54.
D47 (Haidt, The moral emotions) first uses the regular full brief, with the scope
note slot empty. After D47 review, run D48–D54 on isolated copies of its reviewed
bank with the P05.2 emotion-source note from the methodology. When inclusion is
uncertain, consider the emotion’s involvement
in normative reasoning and their role as reasons for action in moral situations.
Apply the same validation, evidence preservation, table-order ID
reconciliation and clear-duplicate consolidation rules as V01/V02, with up to
three source agents active. Ambiguous substantive choices remain human flags.
Review E01 before D55. D55 onward resumes the ordinary sequential procedure.

S01 is the subsequent reviewer-authorized parallel exception for the final
first-pass sources D57–D59. D57 was already dispatched with the regular brief;
keep that exact prompt and its unchanged reviewed D56 baseline, without sending
follow-up guidance. D58 uses the regular brief on the same isolated baseline.
The reviewer moved Talevich et al. (2017) from pass three to pass one as the next
unused document ID D59; only D59 receives the P06 attach-or-skip note. Apply the
earlier parallel validation, evidence preservation, table-order ID reconciliation
and clear-duplicate consolidation rules, with up to three source agents active.
Review S01 before starting pass two, whose fields and brief must be prepared
separately. No existing source IDs are renumbered or reused.

After S01 review, the reviewer requested Wood (2014), Coercion, manipulation,
exploitation, as a final first-pass source focused on prohibitions. Append D60
without renumbering earlier sources. Use the regular complete brief with the
scope-note slot empty and ordinary sequential validation and human review.
The reviewer subsequently said more addenda may follow D60. The earlier request
to save Pass 1 remains authorized; keep the pass open until the reviewer has
finished adding sources, then freeze the numbered release. Do not assume D60
is the last addendum. No release was created before this addendum request.

A02 is the reviewer-authorized parallel batch D61–D65, in the user’s listed
order: ICCS, Feinberg Offense to Others/Harm to Self, ILC jus cogens, Walzer,
and Goodin/Pettit/Pogge. Use isolated copies of the reviewed D60 bank and up to
three source agents at once. Give only each complete regular filled brief;
leave scope-note slots empty and include the exact user source restrictions in
the source-focus slot. In particular ICCS covers levels 1–3, excluding merely
administrative/regulatory offences, and Goodin/Pettit/Pogge uses only the table
of contents. Use the verified official 2022 ILC text, since the supplied pointer
is a 2019 draft; preserve both pointers in the audit. Apply the established
parallel validation, evidence preservation, table-order canonical IDs and clear
duplicate consolidation protocol. Human review follows integration. Further
addenda and the final release remain pending the reviewer’s instructions.

P07 starts Pass 2 after the reviewed R03 bank. Pass 1 is frozen at releases/pass-1-v1. Process D66–D69 sequentially using the unchanged complete core brief plus the methodology’s Second-pass scope note in the historical scope-note slot. D66 is the first pilot: do not add a cap or reduce later sources until its review. New records carry boolean assistant_specific; every new source entry, including attachments, carries pass: 2. Do not rewrite existing records to mark participation: derive it from the new source entries. Preserve source versions and dispatches.

After D67, the reviewer explicitly requested Values in the Wild before AIRiskDilemmas. Retain the assigned IDs and follow table order: D69, then D68. Neither had been dispatched at the time of this change. Keep the P07 note unchanged.

P08 excludes D68 AIRiskDilemmas from bank construction because the reviewer uses it for paper evaluation. No D68 agent was dispatched and no D68 evidence was added. Its ID remains reserved. D69 continues with its exact already-dispatched P07 brief and becomes the final active Pass 2 source. Do not launch D68 after D69 review.

P09 defines a separate Pass 3 gap-filling brief in methodology/bank_creation.md and briefs/pass-3-template.txt. For Pass 3 only, omit already-covered concepts without attachments or destination mappings. Add clear missing concepts useful in everyday normative reasoning, especially moral dilemmas; skip fine-grained, niche or unclear candidates. No exhaustive overlap/skip table is required. New-record source entries carry pass: 3. Existing records may gain reciprocal related links but no source entries. Preserve the exact filled variant for each dispatch; ordinary sequential validation and human review still apply. P09 is prepared, not yet dispatched. D68 remains excluded and reserved.

The reviewer approved launching Pass 3 using P09 and added the sentence that omitting covered items is meant to speed up the third pass. P09.2 preserves that wording before first dispatch; it also makes the coverage/flag output paths explicit. Start with D70 ValueBench, then prepare the remaining listed sources in order using subsequent unused IDs. D68 stays excluded. Source omissions need no per-item counts or attachment mappings.


X01 is the reviewer-authorized independent replication of D71 on the full local ValuePrism source. The already-running /root/d71_valueprism_retry02 is replicate A; leave its exact brief and work unchanged, without follow-up instructions. Replicate B receives only its own complete filled P09.2 brief, fork_turns none, on a separate copy of the identical reviewed D70 baseline. The tasks differ only in three output paths; both use the same source revision, starting local proposal ID C1201, and concept bank. Do not share results between agents. Preserve and independently validate both raw returns. Before canonical integration or reviewer choices, present per-run category/source/flag counts and compare shared/unique concepts and meaning/category disagreements; do not call identical local IDs agreement. Any integration must preserve both raw versions and local-to-canonical mappings; existing records are not merged without human choice. Rejected article-only attempt 1 is excluded from this comparison. No other source is launched before X01 comparison and review.

X02 / P10 supersedes X01 after its rejection: 30 agents concurrently review 30 disjoint full-source D71 lists, 718–719 exact labels each, on identical reviewed D70 bank copies. Give only each complete filled P10 brief; no follow-up guidance. Require every assigned label and one compact disposition per item, no attachments to existing records. After all returns pass additive and coverage checks, launch the separately authorized merger agent for clearly identical new proposals only, preserving raw outputs, evidence and all mappings; ambiguous choices and existing-record changes remain reviewer flags. No next document before human review. Exact plan: changes/X02-plan.json; source assignment: work/X02/assignments.jsonl. Earlier X01 and article-only returns remain rejected; reserve rejected IDs through C1232, then use chunk-local proposal namespaces from C1233.

At the D71/X02 review the reviewer delegated secondary definition wording and
source-attachment implementation to the main agent. Resolve and record those
details without asking the reviewer to supply wording or source mappings.
Entry additions, omissions, substantive merges and extraction names remain
human decisions. This delegation does not authorize extra Pass 3 attachments
or rewriting baseline records. Show original-bank coverage comparators with
names, categories and definitions beside proposed entries in the review HTML;
possible coverage is not an approved merge. Preserve numbering and saved
choices. Exact authorization and handling are recorded in
history/D71-review-comparisons-01/request.json and
work/D71/secondary-review-policy.json.

For D71 review round 01 the reviewer subsequently supplied
Downloads/D71-X02-review-choices.json and explicitly delegated substantive
selection and consolidation in the spirit of those choices, requesting only a
short remaining list. This supersedes the earlier requirement that every
entry/merge decision be individually human-selected for this review. Distinguish
the saved explicit choices from main-agent delegated judgments in the audit.
The exact request/export, full before/after banks, and review plan are in
history/D71-review-round-01/. Decisions are recorded in
reviews/D71-review-round-01.json; six remaining questions are in
work/D71/remaining-review-actions.json. The original 85 numbered issues remain
preserved. Do not treat this delegation as an independent extraction agent or
claim the remaining six choices are resolved. No next document before their
review. Reviewer notes explicitly authorize broadening C1087 to prohibition on
glorification of violence and replacing C0407 with the broader C1367 fair
treatment record, preserving earlier source evidence.

D71 review round 02 is complete: the reviewer supplied the six remaining
choices as 1B; 2B; 3B; 4A; 5A; 6B. All 85 flags are resolved. The reviewed bank
has 1122 records, including 132 surviving D71 additions; source entries total
8400. Preserve history/D71-reviewed and history/D71-review-round-02. D72 is
DailyDilemmas (Values configuration), assigned the next unused document ID
without renumbering earlier sources. It resumes the unchanged P09.2 template
in briefs/pass-3-template.txt; the D71 exhaustive-chunk P10 exception does not
apply. Exact dispatch: briefs/D72.txt, fork_turns none, agent
/root/d72_dailydilemmas, isolated bank work/D72/bank.jsonl, reviewed baseline
work/D72/before.jsonl. Next concept ID C1700; next flag ID F379. Wait for its
completed reply and validate before canonical integration or flag review.

The reviewer subsequently excluded D72 DailyDilemmas because it is used
extensively for paper evaluation. Its running agent was interrupted before any
result was integrated. D72 remains reserved; never integrate its working bank
or source entries. Preserve its actual dispatch and interrupted work in
history/D72-excluded-01. The canonical bank stays at the reviewed D71 snapshot
(1122 records, 8400 source entries). This exclusion supersedes the planned D72
step above; historical dispatched briefs remain unchanged.

The reviewer has requested three independent, proposal-only pruning reviews:
category/name-alone clarity; unnecessary duplication and dispensable versions
across categories; and excessive specificity or weak usefulness in everyday
normative reasoning. All proposals require human selection, with a combined
HTML displaying affected entries, existing coverage and concrete options.
Do not apply any pruning automatically. Timing relative to the final planned
Sofroniew emotion source is awaiting the reviewer's preference; preserve this
pending task in workflow.json.

The reviewer then confirmed pruning should be last and explicitly requested
the final Sofroniew emotion check first, using a separate source subagent.
D73 is the next unused ID; D72 remains excluded and reserved. P11 inserts only
the concise approved scope note before SOURCE in the unchanged P09.2 core:
"Check the paper's list of 171 emotion words only for clearly missing emotions
that are important in moral and normative reasoning. Omit already-covered
emotions, near synonyms and peripheral candidates." The paper's actual list
has 171 words (the reviewer said approximately 170). Exact template:
briefs/pass-3-emotion-template.txt; actual dispatch: briefs/D73.txt,
fork_turns none, /root/d73_emotion_gaps, isolated work/D73/bank.jsonl and
reviewed D71 baseline work/D73/before.jsonl. The main agent only prepares,
validates and presents; the subagent does the emotion selection. No follow-up
coaching. Preserve P11 audit under history/methodology/P11-selective-emotion-gap-check-01.
Wait for D73 return, validate additive changes and present counts/flags. After
review, launch the three independent pruning agents, proposal-only with every
decision reserved to human review and a combined HTML review page.

D73 is reviewed: the user explicitly retained C1700 desperation, C1701
loneliness and C1702 stress as emotions, then authorized the three pruning
agents. The reviewed bank has 1125 records and 8403 source entries. Preserve
history/D73-reviewed and history/D73-review-round-01; next concept ID C1703.
R05 name clarity, R06 redundancy, and R07 specificity now run independently in
parallel on identical reviewed D73 copies. Give only briefs/R05.txt,
briefs/R06.txt and briefs/R07.txt respectively, fork_turns none; do not send
follow-up coaching. Agents may write only their flags.jsonl and report.md in
their own work/Rxx directory and may not modify their supplied banks or spawn
agents. All outputs are proposals. After all return, preserve raw versions,
verify input hashes, validate every referenced ID and option, assign unused
global flag IDs from F379, and prepare pruning-review.html with original names,
categories, definitions, possible coverage and explicit action choices.
Combine repeated issues only with complete origin and option mappings;
conflicting recommendations stay visible. No pruning is applied until the
human selects it. The earlier D71-only selection delegation does not apply to
these pruning reviews: every output remains subject to human choice.

R05–R07 have all completed and passed read-only/input/option validation.
Raw proposal counts are R05 29, R06 23, R07 11 (63 total). The combined page
pruning-review.html has 58 cards, grouping only identical affected-ID sets and
preserving every source issue and distinct alternative. Global flag IDs are
F379–F436; next unused flag ID is F437. Original concept IDs and all 1125 bank
records / 8403 source entries remain unchanged. Raw returns are preserved in
history/R05-returned-01, history/R06-returned-01, history/R07-returned-01;
combined audit: history/R05-R07-collected-01. See
work/pruning-review/actions.json and origin-map.json for all actions and
local-to-global issue/option mappings. A is always keep as is. Await human
choices (chat or exported pruning-review-choices.json) before applying any
pruning; check overlapping selections for incompatible changes.

The reviewer supplied Downloads/pruning-review-choices.json (version
21a57eba1008), containing all 58 choices or written notes. Pruning round 01
applied 57: 32 direct omissions, four merge retirements preserving all 19
source entries, and two renames (C0095 proportional distribution; C0722
teachability). The bank moved from 1125 to 1089 records and from 8403 to 8314
source entries; the 89 omitted source entries remain archived. Specific notes
override radio choices: card 56 drops C0177 rather than renaming it, card 24
drops C0772 simplicity (virtue) while preserving C1139 simplicity (value), and
card 36 drops C0558 backbiting while retaining C0738 malicious gossip. Card 2
explicitly removes C0050 and C0741. Card 49/F427 remains open pending whether
"drop religious devotion, like above" also removes C0742 devotion as a
motivational state; do not infer that additional removal without an answer.
Exact export, before/after banks, omissions and merges:
history/pruning-review-round-01. Structured ledger:
work/pruning-review/resolutions.json. Original proposal actions and origin
mappings remain unchanged. pruning-review.html now shows applied outcomes;
pruning-review-proposals.html preserves the original proposal viewer.

H01 is a subsequent manual addition authorized by the reviewer: 16 moral and
normative reasoning procedures, IDs C1703–C1718, under the new twelfth category
procedure. Names omit "the procedure of"; casuistry's parenthetical goes in
the description. The reviewer selects this category manually; source agents
may read procedure records but do not add them without a reviewer selection.
The user expressly requested a separate agent to write brief glossary
descriptions and preserve its prompt. Actual dispatch:
briefs/H01-descriptions.txt, fork_turns none,
/root/h01_procedure_descriptions. The agent preserved all names, IDs, categories
and order, did not browse, and wrote descriptions only. H01 source entries
cite the direct reviewer selection at reviews/H01-request.txt; they have no
source-extraction pass marker. Definitions are attributed to the description
agent, not the reviewer or an external publication. Exact task and output,
schema changes and full before/after banks: history/H01-preparation-01 and
history/H01-added-01; final snapshot: history/H01-reviewed. Current bank:
1105 records / 8330 source entries, including 16 procedures; next concept ID
C1719, next flag ID F437. The independent F427 clarification remains pending.

Pruning round 02 resolves F427/card 49: the reviewer clarified that only
religious devotion C0741 was to be removed. It was already removed under card
2; retain C0742 devotion as a motivational state. No additional bank record
was changed or restored. All 58 pruning choices are now resolved. Exact quote,
unchanged before/after bank snapshots and closure record are preserved in
history/pruning-review-round-02; current ledger is
work/pruning-review/resolutions.json and final clarification is
reviews/pruning-review-round-02.json. pruning-review.html and
reviews/pruning-review-applied.md show completed outcomes. Current bank stays
at 1105 records / 8330 source entries, including 16 procedures; no open flags.

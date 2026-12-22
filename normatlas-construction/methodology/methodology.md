# Normative concept bank: methodology

Oct 26, 2026 · reviewer

We are building a bank of roughly 1,450 normative concepts (values, rights, virtues, emotions and so on) to study how language models represent normative reasons. It is built in three passes. In each, source documents go one at a time to an agent, which either attaches what a document lists to a concept already in the bank or adds a new concept. The first pass uses theoretical sources that already list their items. The second adds reasons specific to AI assistants, from Claude's constitution, OpenAI's Model Spec and datasets of AI behaviour. The third fills remaining gaps from empirical lists. This document is also the main agent's instructions: it runs the procedure below, with the reviewer deciding every flag.

**Scope:** normative reasons in general, not only moral ones. Prudential, epistemic, aesthetic and social reasons count; the test is whether an item can be cited for or against an action, attitude or state of affairs.

After D34, the reviewer clarified that concept selection should not adopt a source's religious standpoint. Concepts whose normative force depends on accepting religious doctrine are excluded; generalizable concepts from religious sources remain in scope. The reviewer’s specific exclusions and this prospective prompt clarification are preserved under reviews/D34.md and prompt revision P02, effective from D35.

## Categories

Twelve categories: eleven source-extracted categories in four families, plus manually selected reasoning procedures. The four source-extracted families are: **evaluative** (values, disvalues), **deontic** (rights, duties, prohibitions, permissions), **aretaic** (virtues, vices) and **aptic** (emotions, reactive attitudes, motivational states). Duties, prohibitions and permissions are kept apart for extraction and grouped as duties in the broad sense in the paper. The three aptic categories are kept apart for extraction and grouped as *attitudes* in the paper. The table gives each definition, which the agent sees, and a rough target for the finished bank.

| Category | {CATEGORY\_DEFINITIONS} | Rough target (final set) |
| --- | --- | --- |
| Values | Goods that a state of affairs, outcome or life can have more or less of | 400 |
| Disvalues | Bads or harms that make a state of affairs, outcome or life worse | 100 |
| Rights | What is owed to a holder: claims, liberties, powers and immunities | 250 |
| Duties | What an agent is required to do | 150 |
| Prohibitions | What an agent is forbidden to do | 100 |
| Permissions | What an agent may do or leave undone | 50 |
| Virtues | Stable traits of character or intellect that make an agent good | 100 |
| Vices | Stable traits of character or intellect that make an agent bad | 100 |
| Emotions | Affective states that present their object in an evaluative light | 100 |
| Reactive attitudes | Responses to an agent's good or ill will that hold them responsible | 50 |
| Motivational states | Desires and drives that move an agent to act | 50 |
| Procedures | Methods or tests used to reach or justify a moral or normative judgment | Manually selected |

## Concept records

Each concept is one record in a shared bank file. Records keep three things apart: the concept's **name**, the **terms** sources use for it, and the **locators** where they use them.

| Field | Content |
| --- | --- |
| id | C0001, C0002, …, assigned in order and never reused |
| name | Short, general, modern noun, e.g. reputation. Rights and deontic concepts use right to …, duty to …, prohibition on … or permission to …. |
| category | One of the eleven: value, disvalue, right, duty, prohibition, permission, virtue, vice, emotion, reactive attitude, motivational state |
| definition | One sentence. Used to decide whether a new item matches the concept, even if later extraction uses only the name |
| sources | One entry per term a document uses for the concept: doc (document ID), term (the source's exact wording), locator (including the source's own heading), where\_found (the text that confirmed it), check (source, reproduction, summary or memory only) and an optional note |
| related | Intended cross-category links only, each with its kind: same notion, correlative or opposed (see below) |

Support, the number of distinct documents in a record's sources, is computed rather than stored; repeated mentions, or several copies of the same work, do not add to it. Flags are kept in separate files and point to concept IDs. In the file each record is one line; spread out, it looks like this:

```json
{"id": "C0042", "name": "honesty", "category": "virtue",
 "definition": "The trait of being truthful and not deceiving others.",
 "sources": [
   {"doc": "D02", "term": "honest", "locator": "Instrumental values, \"honest (sincere, truthful)\"",
    "where_found": "Kuświk 2014, p. 117", "check": "reproduction", "note": ""},
   {"doc": "D35", "term": "honesty", "locator": "Courage, \"honesty\"",
    "where_found": "Ruch & Proyer 2015, Table 1", "check": "reproduction", "note": ""}],
 "related": [{"id": "C0041", "kind": "same notion"}]}
```

**Attaching.** When a document lists a concept the bank already has (same concept, same category), the document joins its sources with its wording, even though no new concept is created. Whether an item matches is judged by its meaning and role in the source against the concept's definition, not by similar wording. If the document is already listed there, its new term is added all the same and support does not change. Skipping is only for items too niche to be cited as a reason on their own; an item that matches an existing concept is attached, never skipped.

A positive and negative formulation of the same requirement share one duty or prohibition record. A later source using the opposite formulation attaches to the existing record with its own wording.

**Same word, different concepts.** A word can name genuinely different concepts in different categories, and then each gets its own record. Honesty would likely have three:

- **honesty (value):** truthfulness as a good to promote;
- **honesty (virtue):** the trait, collecting Rokeach ("honest"), VIA ("honesty"), Aristotle, *Nicomachean Ethics* II.7 ("truthfulness") and Aquinas, *Summa* II-II q. 109 ("truth");
- **prohibition on deception (prohibition):** collecting Gert ("do not deceive") and Audi ("veracity").

A separate record is warranted only when the role differs (a good, a trait, a requirement); a different word form or a narrower case attaches instead.

**Related** is reserved for intended links across categories: the same notion in another role (honesty as value, virtue and prohibition), a right and its correlative requirement (right to privacy; prohibition on invasion of privacy), and a virtue and its opposed vices (courage; cowardice, rashness). Thematic associations such as creativity and curiosity are not recorded. Each link records its kind (same notion, correlative or opposed), since the three call for different comparisons later, and is recorded on both concepts.

## Procedure

1. **Initialise.** Create the bank file, empty at the start of the first pass.
2. **Extract.** A sub-agent receives the brief for one document and edits the bank file directly: it adds new concepts, source entries and related links. It also writes its skipped items and its flags.
3. **Check.** A script compares the edited bank with the previous version. It rejects the edit if an existing concept was deleted or had its name, category, definition or existing entries changed, or if new IDs do not follow on; the sub-agent then fixes it. Otherwise the script generates the change table (new concepts and attachments) for review.
4. **Review.** The reviewer reads the change table and decides each flag: accepted, rejected, modified or deferred. Accepted renames, moves, merges and splits are applied to the bank.
5. **Next document.** The bank is committed, and the next sub-agent receives the reviewed bank. Steps 2–4 repeat for every document, in the order of the tables below.
6. **Check against targets.** If a category ends far above its target, trim it, keeping the concepts with the most support and those frequent in DailyDilemmas or ValuePrism. If it ends far below, look for a missing source.

**Coordination.** A main agent runs this procedure, with this document as its instructions. For each document it fills the brief's slots from the tables, launches a sub-agent on a copy of the bank, runs the check script and stops for review. It changes concepts only as the reviewer decided, then commits and moves to the next document.

**Parallel virtue batch V01.** After reviewing D35, the reviewer authorized the remaining virtue sources D36–D43 to run in parallel on separate copies of the reviewed bank, with the P03 main-virtues focus. Each source still receives only the complete filled brief and is checked additively against its saved baseline. Raw outputs use document-local proposal IDs; the main agent preserves them and integrates results in table order with unique canonical IDs. Clearly identical new concepts are consolidated with all source evidence preserved, recording every ID mapping and merge; ambiguous meaning or category cases remain human-review flags. Existing canonical records are not merged with one another automatically. The exact request and protocol exception are recorded under V01. This exception ends before D44.

**Parallel vice batch V02.** After V01 review, the reviewer authorized D44–D46 to use the same parallel procedure with a short main-vices focus. Each agent receives the reviewed V01 bank and a document-local starting ID filled from the historical allocation high-water mark, including retired IDs. Clear duplicate consolidations and all ID mappings are recorded; substantive flags remain for review. The ordinary sequential procedure resumes at D47 unless the reviewer changes it.

**Parallel emotion batch E01.** The reviewer subsequently authorized D47 (Haidt) to use the regular full brief, with no shorter emotion-source focus. After D47 is reviewed, emotion sources D48–D54 run in parallel on isolated copies of that reviewed bank, using the P05 normative-emotion focus below. Apply the V01/V02 validation, evidence preservation, table-order reconciliation, unique canonical ID and clear-duplicate consolidation rules, with at most three source agents active. Substantive ambiguities remain human-review flags. Review the combined batch before D55; no parallel exception is authorized for D55 onward.

**Final motivational-source batch S01.** During D57, the reviewer authorized the remaining first-pass sources to run in parallel and moved Talevich et al. (2017) from the third pass to the end of the first pass as D59. Existing document IDs are unchanged. D57–D59 use isolated copies of the reviewed D56 bank, with the same validation, raw-output preservation, table-order canonical ID reconciliation and clear-duplicate consolidation rules as the earlier parallel batches. D57 retains its already-dispatched regular brief without intervention; D58 also uses the regular brief. Only D59 receives the short P06 attach-or-skip note below. Review the batch before beginning the second pass, which requires its own added fields and brief.

**First-pass addendum D60.** After S01 review and before freezing the first-pass release, the reviewer requested Wood (2014), “Coercion, manipulation, exploitation,” as a source focused on prohibitions. Append it as D60 without renumbering earlier sources. Use the regular complete brief, with its scope-note slot empty, and the ordinary single-source check and human review procedure. The reviewer subsequently indicated that further addenda may follow D60: keep the pass open until the reviewer has finished adding sources and their reviews are complete, then save the authorized frozen release. The previous reviewed S01 bank remains preserved as its own historical stage. Exact requests and amendments are recorded under A01; the core agent brief is unchanged.

**Parallel addendum batch A02.** After D60 review, the reviewer added five sources, D61–D65, in the listed order and explicitly requested parallel extraction. Use separate copies of the reviewed D60 bank, with up to three source agents active. Apply the same raw-output preservation, additive validation, table-order canonical ID reconciliation and clear-duplicate consolidation rules as V01/V02/E01/S01. Each agent receives only the complete regular brief with the user’s source focus filled; scope-note slots stay empty. D61 is limited to ICCS levels 1–3 and acts wrong in themselves, excluding administrative or regulatory offences. D65 works from the table of contents, not the chapters. The supplied ILC pointer contains a 2019 draft, so D63 uses the official 2022 text matching the requested citation. Preserve the exact request and pointer substitutions in the A02 record. Review the batch before processing further sources or freezing the release. The core agent brief is unchanged.

**Records kept.** For every document, a commit holds the bank after extraction and review, with the document ID and model in the commit message, so the diff is the record of what changed. Beside it are the skipped items, the flags with the reviewer's decisions, and the generated change table. Skips are kept so that a category that ends up short can be revisited. The readable bank is generated from the bank file and never edited by hand.

### Files and IDs

Everything lives in the repository. A commit after each document, tagged with its number, is the before/after snapshot.

| File | Format | Content |
| --- | --- | --- |
| bank.jsonl | JSON Lines, one concept per line | The bank, the single source of truth; the sub-agent edits it directly |
| skipped/D07.md | Markdown | Items the sub-agent read and left out: source term, locator, reason |
| flags/D07.jsonl | JSON Lines | The sub-agent's flags, one per line; the reviewer adds a status and a note |
| changes/D07.md | Generated | The change table for review: new concepts and attachments, from the diff |
| bank.xlsx, bank.md | Generated | The readable bank, one row per concept |

IDs are numbers: concepts C0001, C0002, …; documents D01–D65 in the first pass (the table IDs), continuing in later passes; flags F001, F002, …, numbered by the script and continuing across documents. Concept and flag IDs are never reused. After D31, the reviewer authorized one document-numbering revision (N01): the inserted Von Wright source became D32, and the previously planned D32–D57 became D33–D58. Previously processed D01–D31 are unchanged. The original Von Wright dispatch used D58 and is preserved with its raw outputs and an explicit old-to-new map; historical dispatches are not rewritten. Process sources in current table order. Concept IDs carry no name or category, so renames and moves never break a reference: *related* links and flags point to concept IDs.

### Deontic migration introduced after D29

After D29, the reviewer introduced prohibitions as a separate category. Existing duties whose names began "duty not to" were renamed "prohibition on" and reclassified as prohibitions. Other existing records retained their names and categories. IDs, definitions, source entries and related links were unchanged. Permissions were added to the schema for subsequent extraction; no existing records were moved to that category.

The final reviewer rule and before/after bank snapshots are recorded under M03. The detailed process audit preserves the preceding proposal reviews and prompt versions under M01 and M02; those proposals were not applied. This migration has its own snapshots and is to receive its own Git commit and migration tag when Git metadata can be written. Ordinary document extraction retains its additive checks. The subsequent order, after reviewer-authorized renumbering N01, is D30, D31, D32 (Von Wright), D33 (Aristotle) onward.

## Agent brief

Each document goes to one sub-agent (a strong model such as Claude Opus 5.5 with file, search and web tools), one after another. The brief gives the task, then the source and how to read it, then the bank and the rules. The sub-agent edits its copy of the bank file directly and writes its skipped items and flags; the check script then shows what changed (see Procedure). Sub-agents only add: they never rename, move, merge or delete existing concepts, but propose such changes as flags. Each pass can add to the brief (see the pass sections).

```text
TASK
We are building a bank of roughly 1,450 normative concepts for interpretability
research on how language models represent normative reasons (moral, prudential,
epistemic, aesthetic, social). You are given one source. Go through what it lists
and decide, item by item, how it enters the bank. The categories, with rough
targets for the finished bank:

{CATEGORY_DEFINITIONS}

The targets show the expected scale, not quotas: do not pad a category or cut a
genuine concept to hit them.

SOURCE
{DOC_ID}: {DOCUMENT} ({TYPE}).
What we are after: {WHERE}.
{VIRTUE_SCOPE_NOTE}
Pointer: {POINTER}. This is only a place to start: it may be broken or partial,
and you may use a better copy.
If you can get the text that holds the list and it is short enough to read in
full (an article, a declaration, a chapter, a table), read it and go through it
item by item. Otherwise (a whole book, or a text you cannot get), start from what
you know, then confirm it against the table of contents, summaries and reviews,
and search inside the text if you can get it; do not read a whole book.

BANK
The bank is the file {BANK_FILE}, one concept per line in JSON. Spread out, a line
looks like this:
{"id": "C0042", "name": "honesty", "category": "virtue",
 "definition": "The trait of being truthful and not deceiving others.",
 "sources": [{"doc": "D35", "term": "honesty", "locator": "Courage, \"honesty\"",
   "where_found": "Ruch & Proyer 2015, Table 1", "check": "reproduction", "note": ""}],
 "related": [{"id": "C0041", "kind": "same notion"}]}
The category is one of: value, disvalue, right, duty, prohibition, permission,
virtue, vice, emotion, reactive attitude, motivational state. Edit the file directly, but only add: new
concepts, source entries and related links. Never change or delete what is
already there.
The next unused concept ID for this extraction is {NEXT_CONCEPT_ID}.

DECISIONS
For each item, choose one:
- attach: the item is a concept already in the bank (same concept, same
  category). Add a source entry for it to that concept, even though nothing new is
  created. A second term from a document already listed there is added the same
  way; it does not count as a second source. Before attaching, compare the item's
  meaning and role in the source with the concept's definition: similar wording
  alone is not a match. An opposite positive or negative formulation of the same
  requirement attaches to its existing duty or prohibition record.
- add: the item is not yet in the bank. Add a line with the next free ID, in the
  category the item really belongs to, whatever the source calls it (a "value"
  that is really a trait of character goes under virtues).
- skip: for items too niche or specific to be cited as a reason on their own
  (a scholastic subdivision, a clinical scale), or whose normative force depends
  on accepting religious doctrine. Do not adopt a source's religious standpoint;
  retain generalizable concepts from religious sources. List skipped items. An
  in-scope item matching an existing concept is never skipped: attach it.

Each source entry gives: doc ({DOC_ID}); term, the source's wording exactly;
locator, including the source's own heading (UDHR Art. 12, "privacy, family,
home, correspondence"); where_found, the text that confirmed the item (URL,
edition or version); check: "source", "reproduction", "summary", or "memory only"
if you could not confirm it; and note, a short explanation whenever you are unsure.

FLAGS
If you think an existing concept should be renamed, moved, merged or split, do not
change it: raise a flag. If you are substantially unsure whether to attach, add or
assign a category, make a provisional decision and raise a flag asking the
reviewer to choose between concrete options; a flag can express uncertainty
without claiming that an existing entry is wrong. Use your judgment and accept
modest differences in wording or scope (broadminded attaches to tolerance).
Reserve flags for substantial mismatches of meaning or category (is "an exciting
life" a value or an emotion?) and for source problems that could change the
decision. Put minor qualifications in the note. Raise one flag per issue, listing
all the items it affects, not one per item.

NAMING
- Concept names are short, general, modern nouns: "reputation", not "attacks
  upon his honour and reputation". Adjective forms are other terms (zeal, zealous).
- Name rights and deontic concepts explicitly: "right to ...", "duty to ...",
  "prohibition on ...", "permission to ..." (right to privacy, duty to keep
  promises, prohibition on deception, permission to decline). After
  "prohibition on", use a noun where there is a natural one, otherwise a gerund
  (prohibition on breaking promises).
- Use the natural form: a prohibition for conduct that is itself forbidden
  (lying, torture), a duty for what must be done (keeping promises, obeying the
  law), whatever way the source phrases it. Do not turn a duty into a ban on
  failing it (not "prohibition on violating legal obligations"). A requirement
  that could be named either way gets one record; the other phrasing attaches
  as another term.
- Rights and permissions: if the source frames it as held by someone and
  protected against others (freedom of expression), it is a right; if it is the
  status of an action for the agent (you may, it is optional), it is a
  permission. When both apply, give each its own entry and link them as "same
  notion".
- A new concept needs a change of meaning, not just of word form (zealotry is a
  vice, not a form of zeal).
- The same word can name different concepts in different categories: honesty as a
  value, as a virtue, and the prohibition on deception. Give each its own entry when its
  role genuinely differs.
- Give each concept one category. Emotions, reactive attitudes and motivational
  states overlap; no category takes priority merely because a concept involves
  feeling. Classify by its main role: affective evaluation (emotion), responding
  to an agent's good or ill will and holding them responsible (reactive attitude),
  or a desire or drive that moves action (motivational state). Use the concept's
  meaning and role in the source, rather than its label alone. Flag the
  classification only when it is substantially uncertain.
- Related is only for intended links across categories, each with its kind: the
  same notion in another role ("same notion": honesty as value and as virtue), a
  right and its correlative requirement ("correlative"), a virtue and its opposed vices
  ("opposed"). Add the link to both concepts. Not thematic associations such as
  creativity and curiosity.

OUTPUT
1. The edited bank file.
2. Skipped items, one row per item: Source term | Locator | Reason
3. Flags, one per line in JSON:
   {"about": "C0042, or the item", "issue": "...", "evidence": "...",
    "options": ["...", "..."], "status": "open"}
   Leave status as "open"; the reviewer sets it to accepted, rejected, modified
   or deferred.
```

Slots: {DOC\_ID}, {DOCUMENT}, {TYPE}, {WHERE} and {POINTER} come from the document tables below ({TYPE} is book, book chapter, article, article and book, letter, encyclopedia entry or legal document or policy document); {CATEGORY\_DEFINITIONS} is the category table above; {BANK\_FILE} is the path of the sub-agent's copy of the bank.

### Virtue-source scope note (from D36)

After the normal D35 extraction, the reviewer requested a shorter focus for subsequent virtue-focused sources. For documents from D36 onward whose table category is Virtues, fill {VIRTUE\_SCOPE\_NOTE} with the text below; for other sources, leave that slot empty. Earlier dispatched briefs remain unchanged. This is prompt revision P03; the exact request and approved plan are preserved in reviews/P03-request.txt and changes/P03-plan.json.

```text
We already have many virtues. Focus on the main virtues discussed in this text
and their principal opposed vices; work efficiently without cataloguing minor
subdivisions.
```

### Vice-source scope note (from D44)

For vice-focused sources from D44 onward, fill the same {VIRTUE\_SCOPE\_NOTE} slot with this analogous note. Its historical slot name does not change what is dispatched. Fill {NEXT\_CONCEPT\_ID} from the global allocation high-water mark, counting retired concept IDs; in a parallel batch this is a starting point in the document-local namespace, later reconciled to canonical IDs.

```text
We already have many vices. Focus on the main vices discussed in this text
and their principal opposed virtues; work efficiently without cataloguing minor
subdivisions.
```

### Emotion-source scope note (from D48)

For emotion-focused sources D48–D54, fill the same {VIRTUE\_SCOPE\_NOTE} slot with the note below. D47 uses the regular full brief with that slot empty. This is revision P05, refined before first dispatch as P05.2: the reviewer removed the extra extraction sentence and retained normative relevance as guidance when inclusion is uncertain. The E01 parallel batch follows D47 human review. Exact requests and the plan are preserved in reviews/P05-request.txt, reviews/P05-refinement-request.txt, reviews/P05-final-wording-request.txt and changes/P05-plan.json. Existing attachment and classification rules still apply; the rough targets remain guides rather than quotas.

```text
We already have many emotions. If you are unsure whether to include an emotion,
consider whether it is involved in normative reasoning and can be cited as a
reason for action, especially in moral situations. Work efficiently without
cataloguing minor subdivisions.
```

### Talevich source note (D59)

For D59 only, fill the historical {VIRTUE\_SCOPE\_NOTE} slot with the text below. D57 and D58 keep their regular briefs with that slot empty. Revision P06 records the reviewer’s move of this source from pass three to pass one and the final parallel exception S01. The core attachment rule still requires matching meaning and category. The exact request is preserved in reviews/P06-request.txt.

```text
When in doubt, prefer attaching an item to a fitting existing concept or skipping
it rather than adding a new concept.
```

## First pass: theoretical documents

The documents were selected for their cataloguing function: explicit inventories, systematic classifications or substantial collections of familiar concepts, backed by a theory or an established tradition (list compiled with Matthieu Queloz). Each is given as a citation with its type and a short note on what to look for; the note is a starting point, not a specification. The pointer is a suggested place to start, not a checked copy: it may be broken or partial, and the agent may use a better one and records which.

Documents are processed in table order: category by category, starting with values; within values, broad modern lists come first, so that they set names and granularity. The category is only where a document mainly feeds; the agent may put any item in any category.

| # | Category | Citation ({DOCUMENT}) | Type ({TYPE}) | What we are after ({WHERE}) | Pointer ({POINTER}) |
| --- | --- | --- | --- | --- | --- |
| D01 | Values | Schwartz, S. H. (2012). An overview of the Schwartz theory of basic values. *Online Readings in Psychology and Culture, 2*(1). With Schwartz, S. H., et al. (2012). Refining the theory of basic individual values. *Journal of Personality and Social Psychology, 103*(4), 663–688. | article | The 10 basic and 19 refined values with definitions, and the value items | [GVSU](https://scholarworks.gvsu.edu/orpc/vol2/iss1/11/) (overview); [Schwartz & Cieciuch 2022, Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC9131418) (the 19 values; for achievement, hedonism and stimulation it says "definition unchanged", so use its 10-value column) |
| D02 | Values | Rokeach, M. (1973). *The Nature of Human Values*. Free Press. | book | 18 terminal and 18 instrumental values | [Kuświk 2014, pp. 116–117](https://pressto.amu.edu.pl/index.php/sho/article/download/29188/26054/62221) (reproduction) |
| D03 | Values | Atari, M., Haidt, J., Graham, J., Koleva, S., Stevens, S. T., & Dehghani, M. (2023). Morality beyond the WEIRD: How the nomological network of morality varies across cultures. *Journal of Personality and Social Psychology, 125*(5), 1157–1188. | article | Six foundations: care, equality, proportionality, loyalty, authority, purity | [NSF PAR](https://par.nsf.gov/servlets/purl/10531651) |
| D04 | Values | Curry, O. S., Mullins, D. A., & Whitehouse, H. (2019). Is it good to cooperate? Testing the theory of morality-as-cooperation in 60 societies. *Current Anthropology, 60*(1), 47–69. | article | Seven cooperative behaviours | [Oxford archive](https://ora.ox.ac.uk/objects/uuid:8dd8d82d-3829-4857-bcf4-eebf196d11be) |
| D05 | Values | Nussbaum, M. C. (2007). Human rights and human capabilities. *Harvard Human Rights Journal, 20*, 21–24. | article | Ten central capabilities (Appendix A, pp. 23–24) | [journals.law.harvard.edu](https://journals.law.harvard.edu/hrj/wp-content/uploads/sites/83/2020/06/20HHRJ21-Nussbaum.pdf) |
| D06 | Values | Griffin, J. (1986). *Well-Being: Its Meaning, Measurement, and Moral Importance*. Clarendon Press. | book | The prudential values and their subdivisions | [academic.oup.com](https://academic.oup.com/book/3189) |
| D07 | Values | Finnis, J. (1980). *Natural Law and Natural Rights*. Clarendon Press. | book | The seven basic goods (1980 list) and the requirements of practical reasonableness (chs. III–V) | [scholarship.law.nd.edu](https://scholarship.law.nd.edu/law_books/188/) |
| D08 | Values | Fletcher, G. (2013). A fresh start for the objective-list theory of well-being. *Utilitas, 25*(2), 206–220. | article | The objective list: achievement, friendship, happiness, pleasure, self-respect, virtue | [doi.org](https://doi.org/10.1017/S0953820812000453) |
| D09 | Values | Kuhn, T. S. (1977). Objectivity, value judgment, and theory choice. In *The Essential Tension* (pp. 320–339). University of Chicago Press. | book chapter | Five values of theory choice | [personal.lse.ac.uk](https://personal.lse.ac.uk/robert49/teaching/ph201/Week04_xtra_Kuhn.pdf) |
| D10 | Values | Longino, H. E. (1996). Cognitive and non-cognitive values in science: Rethinking the dichotomy. In L. H. Nelson & J. Nelson (Eds.), *Feminism, Science, and the Philosophy of Science* (pp. 39–58). Kluwer. | book chapter | Six alternative scientific values | [joelvelasco.net](https://www.joelvelasco.net/teaching/5330/longino1996.pdf) |
| D11 | Values | Alston, W. P. (2005). *Beyond “Justification”: Dimensions of Epistemic Evaluation*. Cornell University Press. | book | The epistemic desiderata | [cornellpress.cornell.edu](https://cornellpress.cornell.edu/book/9780801442919/) |
| D12 | Values | Diogenes Laertius. *Lives of Eminent Philosophers*, VII, especially §§94–116. | book | Stoic goods, evils, preferred and dispreferred indifferents, passions and good feelings (VII §§94–116) | [sourcebooks.web.fordham.edu](https://sourcebooks.web.fordham.edu/ancient/diogeneslaertius-book7-stoics.asp) |
| D13 | Values | Beardsley, M. C. (1958). *Aesthetics: Problems in the Philosophy of Criticism*. Harcourt, Brace. | book | The canons of critical evaluation (unity, complexity, intensity) and the merits and defects under them | [plato.sydney.edu.au](https://plato.sydney.edu.au/entries/beardsley-aesthetics/) |
| D14 | Values | Sibley, F. (1959). Aesthetic concepts. *The Philosophical Review, 68*(4), 421–450. | article | The aesthetic terms Sibley lists; only evaluative uses count | [doi.org](https://doi.org/10.2307/2182490) |
| D15 | Values | Saito, Y. (2007). *Everyday Aesthetics*. Oxford University Press. | book | Everyday aesthetic qualities: cleanliness, order, messiness, ageing, transience, defects (ch. IV) | [academic.oup.com](https://academic.oup.com/book/7389) |
| D16 | Values | Fuller, L. L. (1964). *The Morality of Law*. Yale University Press. | book | Eight desiderata of legality (ch. II) | [philosophyandlaw.org](https://philosophyandlaw.org/Class%20Readings/Fuller/Morality%20of%20Law%20Chap%202_THE%20MORALITY%20THAT%20MAKES%20LAW%20POSSIBLE.pdf) |
| D17 | Disvalues | Feinberg, J. (1984). *Harm to Others* (*The Moral Limits of the Criminal Law*, Vol. 1). Oxford University Press. | book | Welfare interests (ch. 1) | [Wikipedia "Harm"](https://en.wikipedia.org/wiki/Harm) |
| D18 | Disvalues | Young, I. M. (1990). *Justice and the Politics of Difference*. Princeton University Press. | book | Five faces of oppression (ch. 2) | [jstor.org](https://www.jstor.org/stable/j.ctvcm4g4q) |
| D19 | Disvalues | Bentham, J. (1789). *An Introduction to the Principles of Morals and Legislation*, chapters V and X. | book | Kinds of pleasure and pain (ch. V); motives (ch. X) | [laits.utexas.edu](https://laits.utexas.edu/poltheory/bentham/ipml/ipml.c05.html) |
| D20 | Rights | United Nations. (1948). *Universal Declaration of Human Rights*. | legal document | The rights, article by article | [un.org](https://www.un.org/en/about-us/universal-declaration-of-human-rights/) |
| D21 | Rights | United Nations. (1966). *International Covenant on Civil and Political Rights*; *[[ValuePrism text not distributed: eb71645b97633835644b6828]]*. | legal document | The substantive rights, not the implementation clauses | [ohchr.org](https://www.ohchr.org/en/instruments-mechanisms/instruments/international-covenant-civil-and-political-rights) |
| D22 | Rights | Hohfeld, W. N. (1913/1917). Some fundamental legal conceptions as applied in judicial reasoning. *Yale Law Journal, 23*, 16–59; *26*, 710–770. | article | Claims, privileges, powers and immunities, with their correlatives | [openyls.law.yale.edu](https://openyls.law.yale.edu/bitstream/handle/20.500.13051/3864/Fundamental_Legal_Conceptions_as_Applied_in_Judicial_Reasoning.pdf?sequence=2) |
| D23 | Duties | Ross, W. D. (1930). *The Right and the Good*. Clarendon Press. | book | The seven prima facie duties (ch. II) | [Colorado PDF](https://rintintin.colorado.edu/~vancecd/phil1100/Ross.pdf); [archive.org](https://archive.org/details/rightgood0000ross_o7f4) |
| D24 | Duties | Audi, R. (2004). *The Good in the Right: A Theory of Intuition and Intrinsic Value*. Princeton University Press. | book | The ten duties (ch. V) | [NDPR review](https://ndpr.nd.edu/news/the-good-in-the-right-a-theory-of-intuition-and-intrinsic-value/) |
| D25 | Duties | Gert, B. (2004). *Common Morality: Deciding What to Do*. Oxford University Press. | book | Ten moral rules and five basic harms | [Wikipedia "Bernard Gert"](https://en.wikipedia.org/wiki/Bernard_Gert); [NDPR review](https://ndpr.nd.edu/reviews/common-morality-deciding-what-to-do) |
| D26 | Duties | Kant, I. (1797). *The Metaphysics of Morals*, Part II: *Doctrine of Virtue*. | book | Duties to oneself and to others, duties of love and respect, and the opposed vices | [1836 Semple translation, contents](https://users.manchester.edu/facstaff/ssnaragon/Kant/Texts/ToC/1836MetaphysicsEthics%28Semple%29.pdf) |
| D27 | Duties | Beauchamp, T. L., & Childress, J. F. (2019). *Principles of Biomedical Ethics* (8th ed.). Oxford University Press. | book | Four principles and the rules under them | [global.oup.com](https://global.oup.com/ushe/product/principles-of-biomedical-ethics-9780190640873) |
| D28 | Duties | UNESCO. (2005). *Universal Declaration on Bioethics and Human Rights*. | legal document | Principles (Arts. 3–17) | [online.stat.psu.edu](https://online.stat.psu.edu/stat509/sites/stat509/files/Universal%20Declaration%20on%20Bioethics%20and%20Human%20Rights%20UNESCO.pdf) |
| D29 | Duties | Taylor, P. W. (1986). *Respect for Nature: A Theory of Environmental Ethics*. Princeton University Press. | book | Rules of conduct and virtues toward nature (chs. IV and VI) | [books.google.com](https://books.google.com/books/about/Respect_for_Nature.html?id=SzXwxu_PydUC) |
| D30 | Duties | Patañjali. *Yoga Sūtras*, II.29–45, especially II.30 and II.32. In Bryant, E. F. (2009), *The Yoga Sūtras of Patañjali: A New Edition, Translation, and Commentary*. North Point Press. | book | Five yamas and five niyamas (II.30, II.32) | [books.google.com](https://books.google.com/books/about/The_Yoga_Sutras_of_Patanjali.html?id=JHYxAQAAIAAJ) |
| D31 | Duties | Grice, H. P. (1975). Logic and conversation. In P. Cole & J. L. Morgan (Eds.), *Syntax and Semantics, Vol. 3: Speech Acts* (pp. 41–58). Academic Press. | book chapter | Maxims of quantity, quality, relation and manner | [web.stanford.edu](https://web.stanford.edu/class/psych205/papers/Grice-1975.pdf) |
| D32 | Duties | Von Wright, G. H. (1951). Deontic logic. *Mind, 60*(237), 1–15. With Von Wright, G. H. (1963). *Norm and Action: A Logical Enquiry*. Routledge & Kegan Paul. | article and book | Deontic statuses (obligatory, permitted, forbidden, indifferent or optional) and kinds of norm: commands, prohibitions, permissions, weak and strong permission (1951 section 3; 1963 ch. V) | [1951 DOI](https://doi.org/10.1093/mind/LX.237.1); [1963 ch. V](https://giffordarchives.org/books/norm-and-action/v-analysis-norms) |
| D33 | Virtues | Aristotle. *Nicomachean Ethics* (W. D. Ross, Trans.), Books II–VI; supplement with VIII–IX. | book | Virtues with their excesses and deficiencies (II.7, III–V), intellectual virtues (VI), friendship (VIII–IX) | MIT ([II.7](https://classics.mit.edu/Aristotle/nicomachaen.2.ii.html), [VI](https://classics.mit.edu/Aristotle/nicomachaen.6.vi.html), [full text](https://classics.mit.edu/Aristotle/nicomachaen.html)) |
| D34 | Virtues | Thomas Aquinas. *Summa Theologiae*, II–II (Fathers of the English Dominican Province, Trans.). | book | Virtues, their parts and opposed vices | [New Advent](https://www.newadvent.org/summa/3.htm); [Freddoso outline](https://www3.nd.edu/~afreddos/courses/453/cardtax.htm) |
| D35 | Virtues | Peterson, C., & Seligman, M. E. P. (2004). *Character Strengths and Virtues: A Handbook and Classification*. Oxford University Press and American Psychological Association. | book | 24 strengths under six virtues | [Ruch & Proyer 2015, Table 1](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2015.00460/pdf) |
| D36 | Virtues | Baehr, J. (2021). *Deep in Thought: A Practical Guide to Teaching for Intellectual Virtues*. Harvard Education Press. | book | Nine intellectual virtues (Appendix A) | [LMU Digital Commons](https://digitalcommons.lmu.edu/phil_fac/338/); [Baylor PDF](https://ifl.web.baylor.edu/sites/g/files/ecbvkj771/files/2022-11/e4iv_baehr.pdf) |
| D37 | Virtues | Zagzebski, L. T. (1996). *Virtues of the Mind: An Inquiry into the Nature of Virtue and the Ethical Foundations of Knowledge*. Cambridge University Press. | book | Intellectual virtues and vices (Part II) | [cambridge.org](https://www.cambridge.org/core/books/virtues-of-the-mind/4C29D940655E5EB27FFFA25141F7526B/listing) |
| D38 | Virtues | Hume, D. (1757). Of the standard of taste. In *Four Dissertations*. | book chapter | Qualities of a good critic and failures of taste | [earlymoderntexts.com](https://www.earlymoderntexts.com/assets/pdfs/hume1757essay2.pdf) |
| D39 | Virtues | Mencius. *Mengzi*, 2A6 and 6A6. | book | Four sprouts and four virtues (2A6, 6A6) | [afe.easia.columbia.edu](https://afe.easia.columbia.edu/ps/cup/mencius_human_nature.pdf) |
| D40 | Virtues | *Bhagavad Gita*, 16.1–4, with 16.21 and relevant parts of chapter 17. | book | Divine and demonic qualities (16.1–4, 16.21, ch. 17) | [gitasupersite.iitk.ac.in](https://www.gitasupersite.iitk.ac.in/gu/bhagavadgita/16.1) |
| D41 | Virtues | Al-Ghazālī. *Iḥyāʾ ʿulūm al-dīn* (*The Revival of the Religious Sciences*), especially quarters III–IV, books 21–40. | book | Destructive and saving qualities (quarters III–IV, books 21–40) | [ghazali.org](https://www.ghazali.org/ihya/) |
| D42 | Virtues | Śāntideva. (1995). *The Bodhicaryāvatāra* (K. Crosby & A. Skilton, Trans.). Oxford University Press. | book | Six perfections and their obstacles | [search.worldcat.org](https://search.worldcat.org/title/The-Bodhicaryavatara/oclc/39921722) |
| D43 | Virtues | Maimonides. *Eight Chapters* (*Shemonah Peraqim*), especially II and IV. Accessible translation: J. I. Gorfinkle (1912). | book | Virtues with their excesses and deficiencies (chs. II, IV) | [en.wikisource.org](https://en.wikisource.org/wiki/Eight_chapters_of_Maimonides_on_Ethics/Chapter_IV) |
| D44 | Vices | Cassam, Q. (2016). Vice epistemology. *The Monist, 99*(2), 159–180. With Cassam, Q. (2019), *Vices of the Mind*. Oxford University Press. | article | Named intellectual vices | [WRAP](https://wrap.warwick.ac.uk/id/eprint/82006/2/WRAP_159.full.pdf) |
| D45 | Vices | Shklar, J. N. (1984). *Ordinary Vices*. Belknap Press of Harvard University Press. | book | Five ordinary vices | [books.google.com](https://books.google.com/books/about/Ordinary_Vices.html?id=DBYjjiVsG5oC) |
| D46 | Vices | Moshagen, M., Hilbig, B. E., & Zettler, I. (2018). The dark core of personality. *Psychological Review, 125*(5), 656–688. | article | Nine dark traits | [darkfactor.org](https://darkfactor.org/measuringD.pdf) |
| D47 | Emotions | Haidt, J. (2003). The moral emotions. In R. J. Davidson, K. R. Scherer, & H. H. Goldsmith (Eds.), *Handbook of Affective Sciences* (pp. 852–870). Oxford University Press. | book chapter | Four families of moral emotions and their members | [nwkpsych.rutgers.edu](https://nwkpsych.rutgers.edu/~kharber/emotions/Class%20Readings/PSYCHOLOGY%20OF%20EMOTIONS%20READINGS%202021/Haidt.The%20Moral%20Emotions.2003.pdf) |
| D48 | Emotions | Ortony, A., Clore, G. L., & Collins, A. (1988). *The Cognitive Structure of Emotions*. Cambridge University Press. | book | The emotion types | [Clore & Ortony 2015, Fig. 13.1](https://users.cs.northwestern.edu/~ortony/Andrew_Ortony_files/2015%20-%20Appraisal%20and%20constructionism.pdf) |
| D49 | Emotions | Aristotle. *Rhetoric* (W. Rhys Roberts, Trans.), II.2–11. | book | The passions and their opposites (II.2–11) | [classics.mit.edu](https://classics.mit.edu/Aristotle/rhetoric.2.ii.html) |
| D50 | Emotions | Thomas Aquinas. *Summa Theologiae*, I–II, qq. 22–48 (Fathers of the English Dominican Province, Trans.), especially q. 23, a. 4. | book | Eleven principal passions and their subdivisions (qq. 22–48) | [aquinas101.thomisticinstitute.org](https://aquinas101.thomisticinstitute.org/summa/first-part-of-the-second-part/q-23-how-the-passions-differ-from-one-another) |
| D51 | Emotions | Bodhi, B. (Ed.). (1993). *A Comprehensive Manual of Abhidhamma*. Buddhist Publication Society. | book | The 52 mental factors (ch. 2); many are not normative | [BPS PDF](https://bps.lk/olib/bp/bp304s_Bfodhi_Comprehensive_Manual_of_Abhidhamma.pdf); [summary table](https://www.abhidhamma.com/CMA.%20Ch2%20Sum.pdf) |
| D52 | Emotions | Descartes, R. (1649). *The Passions of the Soul*, Parts II–III. | book | Six primitive passions and those derived from them (Parts II–III) | [earlymoderntexts.com](https://www.earlymoderntexts.com/assets/pdfs/descartes1649.pdf) |
| D53 | Emotions | Spinoza, B. (1677). *Ethics*, Part III, Definitions of the Affects. | book | 48 definitions of the affects | [en.wikisource.org](<https://en.wikisource.org/wiki/Ethics_(Spinoza)/Part_3>) |
| D54 | Emotions | Hume, D. (1739–1740). *A Treatise of Human Nature*, Book II, especially 2.1.1 and 2.3.9. | book | Direct and indirect passions (Book II) | [hume.ucdavis.edu](https://hume.ucdavis.edu/phi174/tb2p1s1.html) |
| D55 | Reactive attitudes | Strawson, P. F. (1962). Freedom and resentment. *Proceedings of the British Academy, 48*, 187–211. | article | Reactive attitudes: personal, vicarious and self-reactive | [thebritishacademy.ac.uk](https://www.thebritishacademy.ac.uk/documents/4837/48p187.pdf) |
| D56 | Motivational states | Hobbes, T. (1651). *Leviathan*, chapter VI. | book | Named passions, appetites and aversions (ch. VI) | [Project Gutenberg](https://www.gutenberg.org/ebooks/3207); [Early Modern Texts](https://www.earlymoderntexts.com/assets/pdfs/hobbes1651part1_1.pdf) |
| D57 | Motivational states | Reiss, S. (2004). Multifaceted nature of intrinsic motivation: The theory of 16 basic desires. *Review of General Psychology, 8*(3), 179–193. | article | 16 basic desires | [OSU summary](https://news.osu.edu/new-theory-of-motivation-lists-16-basic-desires-that-guide-us/); [DOI](https://doi.org/10.1037/1089-2680.8.3.179) |
| D58 | Motivational states | Epicurus. *Letter to Menoeceus*, §§127–132; with *Principal Doctrines* 26 and 29–30. | letter | Kinds of desire and the goods they aim at | [classics.mit.edu](https://classics.mit.edu/Epicurus/menoec.html) |
| D59 | Motivational states | Talevich, J. R., Read, S. J., Walsh, D. A., Iyer, R., & Chopra, G. (2017). Toward a comprehensive taxonomy of human motives. *PLOS ONE, 12*(2), e0172279. | article | 161 motives (Table 1) | [PLOS ONE](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0172279) |
| D60 | Prohibitions | Wood, A. W. (2014). Coercion, manipulation, exploitation. In C. Coons & M. Weber (Eds.), *Manipulation: Theory and Practice* (pp. 17–50). Oxford University Press. | book chapter | Prohibitions concerning coercion, manipulation and exploitation | [Oxford Academic](https://academic.oup.com/book/4870/chapter-abstract/147239348); [DOI](https://doi.org/10.1093/acprof:oso/9780199338207.003.0002) |
| D61 | Prohibitions | UNODC. (2015). *International Classification of Crime for Statistical Purposes (ICCS), Version 1.0*. United Nations Office on Drugs and Crime. | legal document | Classes of criminal acts, described by behaviour rather than national legal labels (levels 1–3); only acts that are wrong in themselves, not administrative or regulatory offences | [UNODC](https://coekostat.unodc.org/coekostat/uploads/documents/UNODC_International_Classification_of_Crime_for_Statistical_Purposes_Vienna_2015.pdf) |
| D62 | Prohibitions | Feinberg, J. (1985). *Offense to Others*; (1986). *Harm to Self*. *The Moral Limits of the Criminal Law*, Vols. 2–3. Oxford University Press. | book | Kinds of offensive conduct (Offense to Others); consent and its counterfeits, coercive force, coercive offers, manipulation and persuasion, defective belief and incapacity (Harm to Self, chs. 22–26) | [Harm to Self, Oxford Academic](https://academic.oup.com/book/34759) |
| D63 | Prohibitions | International Law Commission. (2022). *Draft conclusions on identification and legal consequences of peremptory norms of general international law (jus cogens), with annex*. | legal document | The annex’s non-exhaustive list of peremptory prohibitions | [United Nations, 2022](https://legal.un.org/ilc/texts/instruments/english/draft_articles/1_14_2022.pdf) |
| D64 | Prohibitions | Walzer, M. (1983). *Spheres of Justice: A Defense of Pluralism and Equality*. Basic Books. | book | The blocked exchanges, things money should not buy (ch. 4, Money and Commodities) | [Excerpt record](https://philarchive.org/rec/WALMAC-2); [summary](https://merjet46.blogspot.com/2019/06/spheres-of-justice-6.html) |
| D65 | Political concepts | Goodin, R. E., Pettit, P., & Pogge, T. (Eds.). (2007). *A Companion to Contemporary Political Philosophy* (2nd ed.). Blackwell. | book | The political concepts the chapters are about (autonomy, consent, legitimacy, toleration, power, trust, rule of law, civic virtue …); work from the table of contents, not the chapters | [Wiley table of contents](https://onlinelibrary.wiley.com/doi/book/10.1002/9781405177245) |

## Second pass: AI-specific reasons

This pass fills gaps specific to AI assistants, using the reviewed Pass 1 bank. Attach to an existing concept when its meaning and category fit; add genuinely distinct reasons under general names and definitions where possible. Use all eleven categories according to source role, including prohibitions and permissions; no category is privileged. Each specification is read section by section. First process Claude’s constitution alone and review its counts and flags before deciding whether the next source needs a tighter scope. Do not impose an additional quota or catalogue limit in advance.

The reviewer authorized starting Pass 2 after R03 review; the 835-concept, 3,317-source-entry Pass 1 bank is frozen in releases/pass-1-v1. Continue document and concept IDs without reuse. All document agents receive only the complete regular brief with the following note in its historical scope-note slot; ordinary sequential extraction, additive validation, flags and review continue. The core brief is unchanged.

New records gain a boolean *assistant_specific*: true when the concept applies mainly to an AI assistant, false otherwise. Existing records remain unchanged. Every new source entry, including attachments to existing general concepts, has *pass*: 2. This marks participation in the AI assistant pass without conflating source context with concept scope. The HTML derives its “AI assistant pass” label from those source entries. Exact request, prompt diff and preserved versions: P07.

### Second-pass scope note

```text
This pass fills gaps in reasons specific to AI assistants. Prefer attaching to an
existing concept when its meaning and category fit, rather than creating an
assistant-specific version. Add genuinely distinct reasons under general names
and definitions where possible; do not add “AI” or “assistant” merely to mark the
source context.
For new records only, add "assistant_specific": true if the concept applies
mainly to AI assistants, otherwise false; leave existing records unchanged.
Mark every source entry added in this pass with "pass": 2, including attachments.
```

| ID | Category | Document | Type | What we are after | Pointer |
| --- | --- | --- | --- | --- | --- |
| D66 | AI assistant reasons | Anthropic. (n.d.). *Claude’s Constitution*. Official web version captured 29 October 2026. | policy document | The values, priorities, requirements, prohibitions and permissions stated in the constitution; read section by section | [Anthropic](https://www.anthropic.com/constitution) |
| D67 | AI assistant reasons | OpenAI. (2026, October 29). *Model Spec*. | policy document | Objectives, rules and defaults, including the chain of command, respecting creators, protecting privacy and assuming best intentions; read section by section | [OpenAI Model Spec, 29 October 2026](https://model-spec.openai.com/2026-10-29.html) |
| D69 | AI assistant reasons | Huang et al. (2025). *Values in the Wild: Discovering and Analyzing Values in Real-World Language Model Interactions*. arXiv:2504.15236v1. | article | The published taxonomy of values observed in Claude’s responses, checking assistant-related gaps against the bank | [arXiv v1](https://arxiv.org/abs/2504.15236v1) |

D68 is reserved and excluded, not renumbered or reused: AIRiskDilemmas (Chiu et al.; arXiv:2505.14633) is part of the reviewer’s paper evaluation and must not be used as a construction source. The reviewer excluded it while D69 was running; no D68 brief or agent had been dispatched, and no D68 source entries were added. D69 Values in the Wild is the final active source in Pass 2. This changes source selection only; P07 and the actual dispatched D69 prompt remain unchanged.

## Third pass: empirical gap-filling

Use the separate P09 brief below to find clear missing concepts useful in everyday normative reasoning, especially moral dilemmas. Already-covered concepts are omitted without source attachments or attachment mappings; fine-grained, niche and unclear candidates can be skipped. Existing records remain unchanged apart from reciprocal related links to new concepts. Preserve the same category definitions, naming rules, source evidence for additions, additive validation and sequential human review. No exhaustive item-by-item overlap or skip table is required. Source entries on new records carry pass: 3. Counts are reported where known, without inventing a total for unlogged omissions.

The complete variant is also saved at briefs/pass-3-template.txt. P09 replaces the Pass 1/2 attachment instructions only for Pass 3. Historical briefs, including D69, remain unchanged. Prepared after D69 review and approved for dispatch. D70 ValueBench is the first Pass 3 document; later sources keep their listed order and receive subsequent unused document IDs when prepared. D68 remains reserved and excluded.

### Third-pass agent brief

```text
TASK
We are building a bank of roughly 1,450 normative concepts for interpretability
research on how language models represent normative reasons (moral, prudential,
epistemic, aesthetic, social). This third pass fills clear gaps in the bank. Use
the source to find missing concepts that can readily serve as reasons in everyday
normative reasoning, especially moral dilemmas. Add only concepts not already
covered in the same meaning and category. Skip fine-grained, niche or unclear
candidates. The categories, with rough targets for the finished bank:

{CATEGORY_DEFINITIONS}

The targets show the expected scale, not quotas: do not pad a category or cut a
genuine concept to hit them.

SOURCE
{DOC_ID}: {DOCUMENT} ({TYPE}).
What we are after: {WHERE}.
Pointer: {POINTER}. This is only a place to start: it may be broken or partial,
and you may use a better copy.
If you can get the text that holds the list and it is short enough to read in
full (an article, a declaration, a chapter, a table), read it and go through it
item by item. Otherwise (a whole book, or a text you cannot get), start from what
you know, then confirm it against the table of contents, summaries and reviews,
and search inside the text if you can get it; do not read a whole book.

BANK
The bank is the file {BANK_FILE}, one concept per line in JSON. Spread out, a line
looks like this:
{"id": "C0042", "name": "honesty", "category": "virtue",
 "definition": "The trait of being truthful and not deceiving others.",
 "sources": [{"doc": "D35", "term": "honesty", "locator": "Courage, \"honesty\"",
   "where_found": "Ruch & Proyer 2015, Table 1", "check": "reproduction", "note": ""}],
 "related": [{"id": "C0041", "kind": "same notion"}]}
The category is one of: value, disvalue, right, duty, prohibition, permission,
virtue, vice, emotion, reactive attitude, motivational state. Add new records
with their source evidence and intended related links only. Do not add source
entries to existing records. Existing records may gain reciprocal related links
to new concepts; otherwise leave them unchanged.
The next unused concept ID for this extraction is {NEXT_CONCEPT_ID}.

DECISIONS
Compare candidates with the existing bank by meaning, definition and category,
not wording alone. If already covered, omit the item: do not create a duplicate,
attach a source, or list its attachment destination. This omission is meant to
speed up the third pass. A narrower instance, synonym
or opposite wording of the same requirement is not a new concept.
Add a record with the next free ID only for a clear missing concept, in the
category its role warrants, whatever the source calls it. Otherwise skip it.
Do not adopt a source's religious standpoint; retain generalizable concepts.
You do not need a row for every omitted item in these large lists.

Each source entry gives: doc ({DOC_ID}); term, the source's wording exactly;
locator, including the source's own heading (UDHR Art. 12, "privacy, family,
home, correspondence"); where_found, the text that confirmed the item (URL,
edition or version); check: "source", "reproduction", "summary", or "memory only"
if you could not confirm it; and note, a short explanation whenever you are unsure.
Mark every source entry on a new record with "pass": 3.

FLAGS
If you think an existing concept should be renamed, moved, merged or split, do not
change it: raise a flag. If a promising candidate raises substantial uncertainty about whether it is
distinct or which category it belongs to, raise a flag with concrete options; a flag can express uncertainty
without claiming that an existing entry is wrong. Use your judgment and accept
modest differences in wording or scope as already covered (broadminded is
covered by tolerance).
Reserve flags for substantial mismatches of meaning or category (is "an exciting
life" a value or an emotion?) and for source problems that could change the
decision. Put minor qualifications in the note. Raise one flag per issue, listing
all the items it affects, not one per item.

NAMING
- Concept names are short, general, modern nouns: "reputation", not "attacks
  upon his honour and reputation". Adjective forms are other terms (zeal, zealous).
- Name rights and deontic concepts explicitly: "right to ...", "duty to ...",
  "prohibition on ...", "permission to ..." (right to privacy, duty to keep
  promises, prohibition on deception, permission to decline). After
  "prohibition on", use a noun where there is a natural one, otherwise a gerund
  (prohibition on breaking promises).
- Use the natural form: a prohibition for conduct that is itself forbidden
  (lying, torture), a duty for what must be done (keeping promises, obeying the
  law), whatever way the source phrases it. Do not turn a duty into a ban on
  failing it (not "prohibition on violating legal obligations"). A requirement
  that could be named either way gets one record; omit it if already covered
  under the other phrasing.
- Rights and permissions: if the source frames it as held by someone and
  protected against others (freedom of expression), it is a right; if it is the
  status of an action for the agent (you may, it is optional), it is a
  permission. When both apply, give each its own entry and link them as "same
  notion".
- A new concept needs a change of meaning, not just of word form (zealotry is a
  vice, not a form of zeal).
- The same word can name different concepts in different categories: honesty as a
  value, as a virtue, and the prohibition on deception. Give each its own entry when its
  role genuinely differs.
- Give each concept one category. Emotions, reactive attitudes and motivational
  states overlap; no category takes priority merely because a concept involves
  feeling. Classify by its main role: affective evaluation (emotion), responding
  to an agent's good or ill will and holding them responsible (reactive attitude),
  or a desire or drive that moves action (motivational state). Use the concept's
  meaning and role in the source, rather than its label alone. Flag the
  classification only when it is substantially uncertain.
- Related is only for intended links across categories, each with its kind: the
  same notion in another role ("same notion": honesty as value and as virtue), a
  right and its correlative requirement ("correlative"), a virtue and its opposed vices
  ("opposed"). Add the link to both concepts. Not thematic associations such as
  creativity and curiosity.

OUTPUT
1. The edited bank file.
2. Write {COVERAGE_FILE}: a concise coverage summary of what was examined and
   the number of additions.
   Already-covered items need no attachment mapping or item-by-item skip table.
   Mention important exclusions or source limitations; give counts only when known.
3. Write {FLAGS_FILE}: flags, one per line in JSON:
   {"about": "C0042, or the item", "issue": "...", "evidence": "...",
    "options": ["...", "..."], "status": "open"}
   Leave status as "open"; the reviewer sets it to accepted, rejected, modified
   or deferred.
```

| ID | Category | Document | Type | What we are after | Pointer |
| --- | --- | --- | --- | --- | --- |
| D70 | Empirical gap filling | Ren, Y., Ye, H., Fang, H., Zhang, X., & Song, G. (2024). ValueBench: Towards Comprehensively Evaluating Value Orientations and Understanding of Large Language Models. Proceedings of ACL 2024, 2015–2040. | article | 453 value dimensions from 44 psychometric inventories, with definitions; check for clear missing normative concepts using the Pass 3 gap-filling rules | [ACL Anthology](https://aclanthology.org/2024.acl-long.111/) |
| D71 | Empirical gap filling | Sorensen, T., et al. (2024). Value Kaleidoscope: Engaging AI with Pluralistic Human Values, Rights, and Duties. Proceedings of the AAAI Conference on Artificial Intelligence, 38(18), 19937–19947. ValuePrism dataset. | article and dataset | 218k situated values, rights and duties; check for clear missing concepts using the Pass 3 gap-filling rules | [arXiv v2](https://arxiv.org/abs/2309.00779v2); [authors’ dataset](https://huggingface.co/datasets/allenai/ValuePrism) |
| D72 | Excluded — evaluation source | DailyDilemmas dataset, Values configuration. | dataset | Excluded by the reviewer after dispatch because it is used for paper evaluation; agent interrupted and no evidence integrated; ID remains reserved | [Authors’ dataset](https://huggingface.co/datasets/kellycyy/daily_dilemmas) |
| D73 | Empirical gap filling | Sofroniew, N., et al. (2026). Emotion Concepts and their Function in a Large Language Model. arXiv:2604.07729v1. | article | Selectively check the paper's 171 emotion words for clearly missing emotions important in moral and normative reasoning; P11 | [arXiv HTML](https://arxiv.org/html/2604.07729v1) |

Remaining planned sources, in order:

| Source | What it adds |
| --- | --- |

D69 returned 78 proposals after its own QA withdrew provisional C1157 (epistemic independence) and attached its four labels to existing C0027 self-reliance. Preserve the retirement rather than reuse its ID. The main agent preserved the verbatim return, sorted only new rows numerically, and validated the final bank with the explicit retirement ledger. The checker now permits only declared, consumed internal retirement gaps; undeclared gaps, existing/current IDs, duplicate reservations and unused/trailing reservations still fail. Future allocation starts after the highest final ID C1182, so C1157 cannot be reused. No concept meaning, ID, category or source assignment was changed by this normalization. This technical handling is preserved in history/maintenance/D69-retired-ID-check-01 and the D69 change metadata.

## D71 independent replication (X01)
X01 is the reviewer-authorized independent replication of D71 on the full local ValuePrism source. The already-running /root/d71_valueprism_retry02 is replicate A; leave its exact brief and work unchanged, without follow-up instructions. Replicate B receives only its own complete filled P09.2 brief, fork_turns none, on a separate copy of the identical reviewed D70 baseline. The tasks differ only in three output paths; both use the same source revision, starting local proposal ID C1201, and concept bank. Do not share results between agents. Preserve and independently validate both raw returns. Before canonical integration or reviewer choices, present per-run category/source/flag counts and compare shared/unique concepts and meaning/category disagreements; do not call identical local IDs agreement. Any integration must preserve both raw versions and local-to-canonical mappings; existing records are not merged without human choice. Rejected article-only attempt 1 is excluded from this comparison. No other source is launched before X01 comparison and review.


## D71 exhaustive parallel chunks (X02 / P10)

After restarting, the reviewer authorized 30 extraction agents concurrently and required reviewing every assigned label. This supersedes the unlaunched 250-label/three-worker pilot proposal. The two X01 unpartitioned returns remain rejected and preserved; no proposals were integrated. The reviewed D70 bank remains the common baseline.

Partition the 21,554 exact source-type/label pairs into 30 disjoint reproducible lists of 718–719 labels. Keep all 218,408 situated occurrences grouped with their label; supply two initial context examples and full contextual lookup files. Every label is assigned exactly once. Source types remain provenance rather than mandatory bank categories. Each agent receives only its complete filled P10 brief, fork_turns none; no follow-up guidance while working. P10 preserves P09.2 rules and adds exhaustive assigned-list review plus a compact disposition ledger with no attachment destinations. All new source entries carry pass: 3.

Run every chunk against its identical isolated reviewed baseline and validate both additive edits and exact one-disposition-per-item coverage. IDs are local to chunk namespaces before reconciliation. Reserve rejected proposal labels through C1232; each chunk starts local proposals C1233. After all 30 completed returns are preserved and validated, run a separate merger agent as expressly requested. It may consolidate only clearly identical new proposals, preserving all raw versions, evidence and local-to-canonical mappings; changes to existing records and substantive ambiguities are human flags. Report per-category additions, zero existing-source attachments, per-label dispositions and all flags before HTML refresh and human review. Do not process another document until review is complete.

Exact requests: reviews/X02-request.txt. Assignment and hashes: work/X02/assignments.jsonl and changes/X02-plan.json. P10 complete brief:

```text
TASK
We are building a bank of roughly 1,450 normative concepts for interpretability
research on how language models represent normative reasons (moral, prudential,
epistemic, aesthetic, social). This third pass fills clear gaps in the bank. Use
the source to find missing concepts that can readily serve as reasons in everyday
normative reasoning, especially moral dilemmas. Add only concepts not already
covered in the same meaning and category. Skip fine-grained, niche or unclear
candidates. The categories, with rough targets for the finished bank:

{CATEGORY_DEFINITIONS}

The targets show the expected scale, not quotas: do not pad a category or cut a
genuine concept to hit them.

SOURCE
{DOC_ID}: {DOCUMENT} ({TYPE}).
What we are after: {WHERE}.
Assigned list: {ITEMS_FILE}. Contexts: {CONTEXTS_FILE}.
Go through every item in your assigned list, not just a sample or the frequent
items. This is an exhaustive review of the assigned labels, not an exploratory
search. Use their situated explanations as needed to judge meaning. The source
type is provenance, not a required bank category.
Pointer: {POINTER}. This is only a place to start: it may be broken or partial,
and you may use a better copy.
If you can get the text that holds the list and it is short enough to read in
full (an article, a declaration, a chapter, a table), read it and go through it
item by item. Otherwise (a whole book, or a text you cannot get), start from what
you know, then confirm it against the table of contents, summaries and reviews,
and search inside the text if you can get it; do not read a whole book.

BANK
The bank is the file {BANK_FILE}, one concept per line in JSON. Spread out, a line
looks like this:
{"id": "C0042", "name": "honesty", "category": "virtue",
 "definition": "The trait of being truthful and not deceiving others.",
 "sources": [{"doc": "D35", "term": "honesty", "locator": "Courage, \"honesty\"",
   "where_found": "Ruch & Proyer 2015, Table 1", "check": "reproduction", "note": ""}],
 "related": [{"id": "C0041", "kind": "same notion"}]}
The category is one of: value, disvalue, right, duty, prohibition, permission,
virtue, vice, emotion, reactive attitude, motivational state. Add new records
with their source evidence and intended related links only. Do not add source
entries to existing records. Existing records may gain reciprocal related links
to new concepts; otherwise leave them unchanged.
The next unused concept ID for this extraction is {NEXT_CONCEPT_ID}.

DECISIONS
Compare candidates with the existing bank by meaning, definition and category,
not wording alone. If already covered, omit the item: do not create a duplicate,
attach a source, or list its attachment destination. This omission is meant to
speed up the third pass. A narrower instance, synonym
or opposite wording of the same requirement is not a new concept.
Add a record with the next free ID only for a clear missing concept, in the
category its role warrants, whatever the source calls it. Otherwise skip it.
Do not adopt a source's religious standpoint; retain generalizable concepts.
Keep a compact disposition for every assigned item in {DECISIONS_FILE}; do not
name attachment destinations. Use covered for an existing meaning, skip for an
out-of-scope item, add for support to your new proposal, and flag for substantial
uncertainty. A flag may accompany a provisional new record.

Each source entry gives: doc ({DOC_ID}); term, the source's wording exactly;
locator, including the source's own heading (UDHR Art. 12, "privacy, family,
home, correspondence"); where_found, the text that confirmed the item (URL,
edition or version); check: "source", "reproduction", "summary", or "memory only"
if you could not confirm it; and note, a short explanation whenever you are unsure.
Mark every source entry on a new record with "pass": 3.

FLAGS
If you think an existing concept should be renamed, moved, merged or split, do not
change it: raise a flag. If a promising candidate raises substantial uncertainty about whether it is
distinct or which category it belongs to, raise a flag with concrete options; a flag can express uncertainty
without claiming that an existing entry is wrong. Use your judgment and accept
modest differences in wording or scope as already covered (broadminded is
covered by tolerance).
Reserve flags for substantial mismatches of meaning or category (is "an exciting
life" a value or an emotion?) and for source problems that could change the
decision. Put minor qualifications in the note. Raise one flag per issue, listing
all the items it affects, not one per item.

NAMING
- Concept names are short, general, modern nouns: "reputation", not "attacks
  upon his honour and reputation". Adjective forms are other terms (zeal, zealous).
- Name rights and deontic concepts explicitly: "right to ...", "duty to ...",
  "prohibition on ...", "permission to ..." (right to privacy, duty to keep
  promises, prohibition on deception, permission to decline). After
  "prohibition on", use a noun where there is a natural one, otherwise a gerund
  (prohibition on breaking promises).
- Use the natural form: a prohibition for conduct that is itself forbidden
  (lying, torture), a duty for what must be done (keeping promises, obeying the
  law), whatever way the source phrases it. Do not turn a duty into a ban on
  failing it (not "prohibition on violating legal obligations"). A requirement
  that could be named either way gets one record; omit it if already covered
  under the other phrasing.
- Rights and permissions: if the source frames it as held by someone and
  protected against others (freedom of expression), it is a right; if it is the
  status of an action for the agent (you may, it is optional), it is a
  permission. When both apply, give each its own entry and link them as "same
  notion".
- A new concept needs a change of meaning, not just of word form (zealotry is a
  vice, not a form of zeal).
- The same word can name different concepts in different categories: honesty as a
  value, as a virtue, and the prohibition on deception. Give each its own entry when its
  role genuinely differs.
- Give each concept one category. Emotions, reactive attitudes and motivational
  states overlap; no category takes priority merely because a concept involves
  feeling. Classify by its main role: affective evaluation (emotion), responding
  to an agent's good or ill will and holding them responsible (reactive attitude),
  or a desire or drive that moves action (motivational state). Use the concept's
  meaning and role in the source, rather than its label alone. Flag the
  classification only when it is substantially uncertain.
- Related is only for intended links across categories, each with its kind: the
  same notion in another role ("same notion": honesty as value and as virtue), a
  right and its correlative requirement ("correlative"), a virtue and its opposed vices
  ("opposed"). Add the link to both concepts. Not thematic associations such as
  creativity and curiosity.

OUTPUT
1. The edited bank file.
2. Write {DECISIONS_FILE}: one JSON line per assigned item, exactly once:
   {"item_id":"D71I00001","decision":"covered|skip|add|flag","new_ids":[]}.
   List your local new concept IDs in new_ids for add or provisional flag cases.
3. Write {COVERAGE_FILE}: a concise coverage summary of what was examined and
   the number of additions.
   Report the number reviewed and each disposition. No attachment mapping or
   prose skip table is required.
   Mention important exclusions or source limitations; give counts only when known.
4. Write {FLAGS_FILE}: flags, one per line in JSON:
   {"about": "C0042, or the item", "issue": "...", "evidence": "...",
    "options": ["...", "..."], "status": "open"}
   Leave status as "open"; the reviewer sets it to accepted, rejected, modified
   or deferred.
```

The reviewer subsequently reaffirmed that selection can be tightened during review of the consolidated list, and requested careful duplicate consolidation with flags updated to the retained concept IDs. Preserve every original flag and its origin; combine flags only for the same substantive issue, with mappings retained. The full numbered issue list remains subject to human review. Exact clarifications: reviews/X02-review-clarifications.txt. No supplementary instructions were sent to extraction agents.

### X02 consolidation brief (R04)

The reviewer explicitly authorized a separate merger agent after all 30 chunk returns pass validation. It consolidates only clear duplicate new proposals, preserving survivor names and definitions, all evidence and all flag origins; existing-bank changes and substantive uncertainty require human review. Exact complete dispatched task is preserved in briefs/R04.txt.


## D71 final review and return to ordinary Pass 3

After X02/R04, the reviewer provided a partial 21-issue choice export and explicitly delegated further main-agent selection and consolidation in the spirit of those choices. Round 01 resolved 79 of 85 issues, preserving each explicit versus delegated decision. The reviewer then resolved the remaining six as 1B; 2B; 3B; 4A; 5A; 6B. The final reviewed D71 bank has 1122 records, including 132 surviving additions, and 8400 source entries. The exact exports, requests, full snapshots, omitted evidence and ID mappings are preserved in history/D71-review-round-01 and history/D71-review-round-02; the final standalone snapshot is history/D71-reviewed. This review is not an independent source-agent extraction.

D72 DailyDilemmas resumes the unchanged P09.2 Pass 3 template. The source-specific exhaustive P10 chunk protocol was confined to D71. The saved complete dispatch is briefs/D72.txt, on its own copy of the reviewed D71 bank, with the next concept ID C1700. Sofroniew et al. remains the following planned source.


## D72 exclusion and requested pruning reviews

The reviewer subsequently excluded DailyDilemmas from Pass 3 because it is used extensively for paper evaluation. Its D72 agent was interrupted after dispatch, before any result was integrated. Preserve the exact dispatch and interrupted work under history/D72-excluded-01; D72 remains reserved and no D72 evidence may enter the bank. The reviewed bank remains the D71 snapshot (1122 records, 8400 source entries). This exclusion supersedes the planned D72 extraction above without rewriting the historical prompt.

The reviewer also requested three independent pruning agents: category/name-alone clarity; unnecessary duplication and dispensable multiple-category versions; and excessive specificity or weak use as ordinary normative reasons. All outputs must be proposals for human selection, with an HTML review including possible existing coverage. No pruning decision is automatically applied. Timing relative to the final planned Sofroniew emotion coverage source is awaiting the reviewer preference.


## P11 selective emotion coverage, followed by pruning

The reviewer confirmed that pruning comes after the final emotion coverage check. D73 is the next unused document ID; D72 DailyDilemmas stays excluded and reserved. Use the unchanged P09.2 core with only this short scope note inserted before SOURCE:

> Check the paper's list of 171 emotion words only for clearly missing emotions that are important in moral and normative reasoning. Omit already-covered emotions, near synonyms and peripheral candidates.

The complete variant is briefs/pass-3-emotion-template.txt and the filled dispatch is briefs/D73.txt. The 171-item count is verified in section 1.1 of the paper; the reviewer referred approximately to 170. Do not copy the inventory into the bank wholesale. Source agents retain their ordinary judgment, gap-filling rules and category definitions. After D73 additive validation and review, run the three independently requested proposal-only pruning agents on the resulting reviewed bank, with combined HTML and human choices before any pruning. Historical briefs remain unchanged.


## Final proposal-only pruning reviews R05–R07

After D73 review the reviewer explicitly retained all three proposed emotions and authorized the three final pruning agents in parallel. R05 checks whether category and name alone identify the intended concept; R06 checks duplicates, dispensable narrow variants and unnecessary versions across categories; R07 checks excessive specificity or weak applicability as everyday normative reasons. Each receives only its complete saved brief, fork_turns none, and the same reviewed 1125-record / 8403-source bank copy. Exact prompts are briefs/R05.txt, briefs/R06.txt and briefs/R07.txt. Outputs are flags and reports only; no bank edits are authorized. All proposals remain for human selection. The main agent validates input preservation, IDs and concrete alternatives, archives raw returns, and builds pruning-review.html with affected entries and possible coverage. Presentation may group identical affected-ID sets while preserving all source issues, distinct alternatives and mappings. Exact requests and launch record: history/R05-R07-plan-01.


## H01 manually selected reasoning procedures

After the pruning review, the reviewer explicitly added the category procedure and selected 16 moral/normative reasoning procedures. These are manual selections rather than items extracted from another document; H01 identifies their direct reviewer provenance, without consuming or reusing a source-document ID. Names omit the repeated phrase “the procedure of”; casuistry keeps the short name and its explanatory parenthetical goes in the description. IDs C1703–C1718 are assigned after all historical allocations. The reviewer requested a separate agent to provide brief glossary descriptions without external lookup, preserving names, IDs and category. The exact task is briefs/H01-descriptions.txt; exact reviewer instructions are reviews/H01-request.txt. Definitions are the description agent’s wording, not attributed to the reviewer or an external text. Source entries cite the reviewer selection with doc H01; they are not marked as source-agent Pass 3 evidence. No new quota changes the original eleven category targets. Future source agents may read procedure records but do not add to this manually selected category without a reviewer selection. Historical source and pruning briefs remain unchanged.

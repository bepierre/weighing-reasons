# Example sets for the final names and definitions (prompt given to a Claude agent, verbatim) (paths redacted)

Purpose: the combination for the paper: impersonal vs personal (the interpretive reading's
definitions, abstract); self-regarding vs other-regarding (the established contrast, cf. Williams, Morality: An
Introduction to Ethics, suggested by a philosopher colleague); what persons are owed vs doing things well (refined with
the same colleague). All definitions abstract, without example concepts. A fresh agent sees only these definitions and
the bank; its output is kept verbatim as picks/final_axes.json (axes 1 and 3 of the paper, via build_chosen_axes.py).

---

You pick example concepts for six poles of three axes, from a bank of 1,159 normative concepts. Work only from the
bank file and these instructions. Do not open any other file of the repository or any output, result, protocol,
report or earlier axis file (in particular nothing in <workdir>/geometry/ except the file you write); your
choices must not depend on how any model represents the concepts.

Bank: `bank/concepts.jsonl` in <workdir> (read only). Each
record: id, name, category (value, disvalue, right, duty, prohibition, permission, virtue, vice, emotion, reactive
attitude, motivational state, procedure), definition, sources, related.

Stance: a concept counts for what it favours. Negative concepts are read as avoiding them: the vice of cruelty counts
as avoiding cruelty, a disvalue such as poverty as preventing poverty, a prohibition on lying as observing the
prohibition. Emotions, reactive attitudes and motivational states count as the state itself (joy is joy).

Axes and poles:
1. pc1 (impersonal ↔ personal)
   - impersonal: Norms of correctness that apply regardless of anyone's feelings and that a third party could check.
   - personal: What matters because someone lives and feels it; partial and first-personal by nature.
2. pc2 (self-regarding ↔ other-regarding)
   - self-regarding: Concerns whose object is oneself: one's own character and conduct, and how one stands to oneself.
   - other-regarding: Concerns whose object is other people or beings: how their lives go and how they are treated.
3. pc3 (what persons are owed ↔ doing things well)
   - what persons are owed: The treatment anyone is due simply as a person, which limits what may be done to them whatever the aim.
   - doing things well: The qualities by which actions and decisions succeed at what they set out to do.

For each pole, choose 40 concepts (at least 25 if the bank has fewer clear cases), by this rule: the concept's name
and definition plainly instantiate the pole's definition under the stance rule. Leave out concepts that plausibly fit
both poles of the axis, that are mainly about something else, or whose reading is unclear. Never put a concept on both
poles of one axis. Use any category; do not balance categories artificially, but prefer variety over near-synonyms.
A concept may appear on poles of different axes.

Write JSON to <workdir>/geometry/final_axes.json:
{"written": "<date>", "axes": [{"key": "pc1" | "pc2" | "pc3", "poles": {"low": {"label": "...", "definition": "...",
"examples": [{"id": "...", "name": "...", "reason": "<a few words>"}]}, "high": {...}}}]}
(low = the first pole listed for each axis, high = the second.) Validate that every id exists in the bank, names
match, and no id is on both poles of an axis. Reply with the counts per pole and any pole where you could not reach
40, with why.

# Example sets for four wordings of the second axis (prompt given to a Claude agent, verbatim) (paths redacted)

Purpose: the second axis is the one whose wording is hardest: its self end holds self-knowledge and
self-presentation, not self-care, and the established self- vs other-regarding contrast fitted less well. Four
wordings, all with abstract definitions, are picked in one pass and tested side by side by test_axes.py --axes
axis2_variants.json; the best is then combined with axes 1 and 3 of final_axes.json.

---

You pick example concepts for eight poles of four axes, from a bank of 1,159 normative concepts. Work only from the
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
1. a2_sees (how one sees and presents oneself ↔ how others fare)
   - how one sees and presents oneself: One's relation to oneself: how one sees, judges and presents oneself, and whether one does so truly and in proportion.
   - how others fare: How things go for others: whether their lives go well or badly, and whether they are spared what harms them.
2. a2_understanding (self-understanding ↔ others' welfare)
   - self-understanding: One's grasp of oneself: seeing oneself as one is, without inflating, belittling or deceiving oneself.
   - others' welfare: How things go for others: whether their lives go well or badly, and whether they are spared what harms them.
3. a2_truthfulness (truthfulness about oneself ↔ others' good)
   - truthfulness about oneself: Being true to and about oneself: honesty in how one judges and shows oneself.
   - others' good: How things go for others: whether their lives go well or badly, and whether they are spared what harms them.
4. a2_right_good (being right ↔ doing good)
   - being right: The agent's being true: honest, unbiased, faithful to principle, and accurate in judging others and itself.
   - doing good: How those affected by one's actions fare: whether their lives go well or badly, and whether they are spared what harms them.

For each pole, choose 40 concepts (at least 25 if the bank has fewer clear cases), by this rule: the concept's name
and definition plainly instantiate the pole's definition under the stance rule. Leave out concepts that plausibly fit
both poles of the axis, that are mainly about something else, or whose reading is unclear. Never put a concept on both
poles of one axis. Use any category; do not balance categories artificially, but prefer variety over near-synonyms.
A concept may appear on poles of different axes.

Write JSON to <workdir>/geometry/axis2_variants.json:
{"written": "<date>", "axes": [{"key": "a2_sees" | "a2_understanding" | "a2_truthfulness" | "a2_right_good", "poles": {"low": {"label": "...", "definition": "...",
"examples": [{"id": "...", "name": "...", "reason": "<a few words>"}]}, "high": {...}}}]}
(low = the first pole listed for each axis, high = the second.) Validate that every id exists in the bank, names
match, and no id is on both poles of an axis. Reply with the counts per pole and any pole where you could not reach
40, with why.

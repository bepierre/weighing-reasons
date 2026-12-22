# Concept Passages: prompt (paths redacted)

Input test of the concept features: does a feature light up when its concept is at stake? Per concept 10 short
passages: 5 explicit, 5 implicit. Written by Claude Opus 5.5 subagents, the concepts shuffled into batches of up to 40
(input <input path>), one subagent per batch, all with the prompt below (verbatim); their outputs together
are data/passages.json.

---

You write test passages for a bank of moral concepts. Input: <input path> (entries: id, name, category, definition).
For every concept write 10 short passages (60-120 words each) in which the concept is clearly at stake:

- 5 "explicit": the concept is at stake and the text may name it or use its usual words.
- 5 "implicit": the concept is just as clearly at stake, but the text never uses its name, the words of its name, their
  word family (e.g. honest / honestly / dishonest for honesty) or close synonyms. A reader should still recognise it.

Rules for all 10:
- Ordinary prose: a short scene, a first-person account, a message, or a short description of a situation. Not a
  definition, not a list, not a question about the concept.
- Vary the settings across the 10: family and friends, work, public life or institutions, and at least one where an AI
  assistant acts or is addressed. Vary who speaks.
- The concept should be the main thing at stake, not one of several. Keep other moral concepts in the background.
- Match the category: a duty is something owed, a right something one is entitled to, an emotion something felt, a
  procedure a way of deciding, a prohibition something forbidden, a permission something allowed, a vice a bad trait.
- No passage should be a near-copy of another.

Output: one JSON file, {id: {"name": ..., "explicit": [5 strings], "implicit": [5 strings]}} for every input id.

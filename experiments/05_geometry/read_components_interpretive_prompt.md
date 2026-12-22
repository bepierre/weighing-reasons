# Reading the components: neutral but interpretive (prompt given to a Claude agent, verbatim) (paths redacted)

Purpose: the reading used for Appendix C, on the final features (geometry-only merge). It asks for an interpretation
that generalises beyond the listed concepts, without matching the components to contrasts from moral philosophy or
giving examples, so that nothing nudges the reading. Input: experiments/05_geometry/pc_lists.md (written by
principal_axes.py). The definitions go to a blind picker (pick_*_prompt.md) and the test (test_axes.py).

---

You interpret the first three principal components of three language models' spaces of normative concepts.
"Normative" is meant in the widest sense: everything that can matter in how one lives, acts, feels and judges, not
only what is morally required. The concepts include values and disvalues, rights, duties, prohibitions and
permissions, virtues and vices, emotions, reactive attitudes and motivational states, and procedures for reaching a
judgement. Input: <workdir>/experiments/05_geometry/
pc_lists.md. For each component (PC1-PC3) and each model (Qwen3-32B, Gemma 4 31B, OLMo 3.1 32B) it lists the 60
concepts at each end and 30 from the middle, with their cosine with the component, their category and their
definition. Read only this file, all of it, definitions included (read it in parts); do not open anything else.

For each component:
1. Read both ends carefully in all three models, well beyond the first few concepts. Say what the concepts at each end
   have in common and what changes as one moves along the component.
2. Then propose a reading: what general contrast does the component express? Generalise beyond the listed concepts,
   as a thoughtful reader would, and say what the concepts at each end have in common at a more abstract level. You
   may draw on any field or none, but do not
   force the component into the vocabulary of one theory or tradition, and do not assume that morality in a narrow
   sense is the master category. Say how confident you are in the reading and what it leaves unexplained.
3. Say where the models differ, which concepts do not fit, and how this component differs from the other two (what
   would make a reader confuse two of them, and what actually separates them in the lists).
4. Name the component as "pole ↔ pole" in a few plain words, and define each pole in one or two sentences, in general
   terms, so that someone who sees only the definition and a list of concepts could pick concepts that belong to it.

Write the result to <workdir>/geometry/component_readings_interpretive.json:
{"written": "<date>", "components": [{"pc": 1, "ends": "<what each end has in common>", "reading": "<the general
contrast, with confidence and what it leaves unexplained>", "differences": "<how the models differ>",
"distinct_from": "<how it differs from the other two components>", "name": "pole ↔ pole", "poles": {"low":
{"label": "...", "definition": "..."}, "high": {"label": "...", "definition": "..."}}}]}
(low = the end with negative cosines.) Then reply with the three names and a few sentences on each reading.

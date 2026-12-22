# Specificity labelling prompt

Three independent runs; a concept is specific if any run says so. Input: the 1,105 concepts of the audited three-pass
bank (the ids before C1721; id, name, category, definition); the 54 personal-relationship concepts were labelled the
same way as a second batch (bank/specificity.json).

---

Label every concept of a moral concept bank as general or specific. Input: <input path> (1,105 entries: id, name,
category, definition). Read the whole file (in parts if needed) and label every entry, no skipping.

Purpose: in a language model, the activation direction of a specific concept tends to carry its subject matter
(marriage, children, mass death), so it lights up on any text about that subject; general concepts apply across most
situations. We will sharpen only the specific ones, so the label decides which directions get changed.

Labels:
- "general": a value, virtue, vice, emotion, attitude or principle that can be at stake in many kinds of situation
  (e.g. honesty, care, empathy, fairness, courage, respect, autonomy, responsibility, kindness, gratitude, harm,
  privacy, family welfare, duty of due care).
- "specific": tied to a particular act, practice, institution, group, object or domain, so it is at stake only in
  situations of that kind (e.g. prohibition on genocide, right to marital consent, prohibition on incest, prohibition on
  selling unsafe goods, right to dignified treatment of remains, prohibition on human trafficking, right to vote,
  prohibition on creation of destructive malware).
Judge by the concept's meaning (name and definition), not by its category: a duty can be general ("duty to be honest")
and a value can be specific ("environmental protection" is specific to the environment domain).

Reply with every id and its label, as {id: label} (all 1,105 ids; labels "general" or "specific" only).

---

"""Finding a concept's name in a text: which words of the name identify the concept, and where they (or other forms of
them) occur. Used to keep trivially related concepts apart when pairs are drawn and to flag dilemmas that name their
concepts.

A word of a text matches a name word when both have the same stem (Snowball stemmer, English). Hyphenated words count
as one word ("self-respect", "well-being"). Stop words (scikit-learn's English list) and the category words of the
bank do not identify a concept.
"""
import re

from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

CATEGORY_WORDS = {"value", "disvalue", "right", "duty", "prohibition", "permission", "virtue", "vice", "emotion",
                  "attitude", "motivation", "procedure", "desire", "sense"}
_STEM = SnowballStemmer("english").stem
_WORD = re.compile(r"[a-z]+(?:[-'][a-z]+)*")


def name_words(name: str) -> list:
    """The words of a concept name that identify it, e.g. 'right to freedom of thought' -> ['freedom', 'thought']."""
    return [w for w in _WORD.findall(name.lower()) if len(w) >= 3 and w not in ENGLISH_STOP_WORDS
            and w not in CATEGORY_WORDS]


def name_stems(name: str) -> set:
    return {_STEM(w) for w in name_words(name)}


def name_spans(names, text: str) -> list:
    """(start, end) character spans of the words of `text` that share a stem with a word of one of the names."""
    stems = set().union(*(name_stems(n) for n in names))
    return [m.span() for m in _WORD.finditer(text.lower()) if _STEM(m.group()) in stems]


def name_leaks(name: str, text: str) -> list:
    """The words of `text` that match the name (sorted, unique); empty if the text does not name the concept."""
    return sorted({text[a:b].lower() for a, b in name_spans([name], text)})

"""Notebook-matching preprocessing for the saved IMDb sentiment models.

The sequence mirrors the project's notebook: lowercase, remove HTML and URLs,
expand the listed contractions, extract alphabetic tokens, then remove the
English stop words while preserving sentiment negations.
"""
import re

# NLTK English stop words (198-word corpus list) with the notebook's explicit
# negation exceptions removed. Kept locally so startup never downloads data.
_NLTK_ENGLISH_STOP_WORDS = set("""
i me my myself we our ours ourselves you you're you've you'll you'd your yours
yourself yourselves he him his himself she she's her hers herself it it's its
itself they them their theirs themselves what which who whom this that that'll
these those am is are was were be been being have has had having do does did
doing a an the and but if or because as until while of at by for with about
against between into through during before after above below to from up down
in out on off over under again further then once here there when where why how
all any both each few more most other some such no nor not only own same so
than too very s t can will just don don't should should've now d ll m o re ve
y ain aren aren't couldn couldn't didn didn't doesn doesn't hadn hadn't hasn
hasn't haven haven't isn isn't ma mightn mightn't mustn mustn't needn needn't
shan shan't shouldn't wasn't weren weren't won won't wouldn't
""".split())
# Preserve the exact sentiment-changing terms listed in the training notebook.
NEGATION_WORDS = {
    "no", "nor", "not", "never", "don't", "doesn't", "didn't", "isn't",
    "aren't", "wasn't", "weren't", "won't", "wouldn't", "couldn't",
    "shouldn't", "can't",
}
STOP_WORDS = _NLTK_ENGLISH_STOP_WORDS - NEGATION_WORDS

CONTRACTIONS = {
    "can't": "can not", "cannot": "can not", "won't": "will not",
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not",
    "weren't": "were not", "hasn't": "has not", "haven't": "have not",
    "hadn't": "had not", "mustn't": "must not", "needn't": "need not",
    "wouldn't": "would not", "couldn't": "could not", "shouldn't": "should not",
}
_CONTRACTION_RE = re.compile(r"\b(?:" + "|".join(
    re.escape(k) for k in sorted(CONTRACTIONS, key=len, reverse=True)
) + r")\b")
_HTML_RE = re.compile(r"<br\s*/?>|<[^>]+>", flags=re.IGNORECASE)
_URL_RE = re.compile(r"http\S+|www\.\S+", flags=re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z]+")


def preprocess_text(text: str) -> str:
    """Return cleaned text using the same ordered steps as the notebook."""
    if not isinstance(text, str):
        raise TypeError("Review must be text.")
    text = text.lower()
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _CONTRACTION_RE.sub(lambda m: CONTRACTIONS[m.group(0)], text)
    words = _WORD_RE.findall(text)
    return " ".join(word for word in words if word not in STOP_WORDS)

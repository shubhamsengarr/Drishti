"""BM25 tokenizer: Devanagari-aware, with spelling-variant folding.

The folding is applied ONLY here (index time and query time for BM25). Stored chunk text and
anything shown to the user is never changed.

HEURISTIC, NOT EXHAUSTIVE - same spirit as the Hinglish lexicon. It covers the variants that
show up in notices/forms (verified against the sample documents), not Hindi orthography in
general:
  * nukta dropped            फ़ीस / फीस, हज़ार / हजार, आख़िरी / आखिरी
  * chandrabindu -> anusvara जाएँगे / जाएंगे
  * homorganic nasal+virama -> anusvara   अन्तिम / अंतिम, सम्पर्क / संपर्क, विलम्ब / विलंब
  * candra-o (ॉ, ऑ) -> aa   फॉर्म / फार्म, कॉलेज / कालेज
  * a short ALIASES table for individual words that the rules above cannot reach
Tiny stopword lists (Hindi + English) and a crude English plural stripper are also applied.
"""
from __future__ import annotations

import re
import unicodedata

from ..nlp.clean import to_latin_digits

_TOKEN = re.compile(r"[ऀ-ॣॱ-ॿ‌‍]+|[A-Za-z]+|\d+")

_NASAL_CLASSES = {"ङ": "कखगघ", "ञ": "चछजझ", "ण": "टठडढ", "न": "तथदध", "म": "पफबभ"}
_NASAL_CONJUNCT = re.compile(
    "(?:" + "|".join(f"{n}्(?=[{c}])" for n, c in _NASAL_CLASSES.items()) + ")")

_CHAR_FOLD = str.maketrans({
    "़": None,      # nukta
    "‌": None, "‍": None,
    "ँ": "ं",  # chandrabindu -> anusvara
    "ॉ": "ा",  # ॉ -> ा
    "ॅ": "े",  # ॅ -> े
    "ऑ": "आ",  # ऑ -> आ
})


def _fold_deva(tok: str) -> str:
    tok = tok.translate(_CHAR_FOLD)
    return _NASAL_CONJUNCT.sub("ं", tok)


# word-level aliases (keys are written in natural spelling and folded below)
_RAW_ALIASES = {
    "परिक्षा": "परीक्षा",            # common misspelling
    "रुपए": "रुपये", "रूपये": "रुपये", "रूपए": "रुपये",
    "तारिख": "तारीख",
    "महाविध्यालय": "महाविद्यालय", "विश्वविध्यालय": "विश्वविद्यालय",
    "सेमिस्टर": "सेमेस्टर",
    "फोर्म": "फार्म",
}
ALIASES = {_fold_deva(k): _fold_deva(v) for k, v in _RAW_ALIASES.items()}

STOPWORDS = {_fold_deva(w) for w in (
    "है हैं का की के में से को पर और या यह वह ये वो क्या कब कैसे कितना कितनी कितने कौन कहाँ "
    "तक लिए था थी हो होगा किया").split()} | set((
    "the is are was a an of to in on for and or be by what when how much who which this that "
    "it with at from there should i").split())


def _stem_en(tok: str) -> str:
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    """Text -> BM25 tokens (folded, aliased, stopwords removed)."""
    text = to_latin_digits(unicodedata.normalize("NFC", text))
    out = []
    for raw in _TOKEN.findall(text):
        if raw.isdigit():
            tok = raw
        elif raw[0].isascii():
            tok = _stem_en(raw.lower())
        else:
            tok = _fold_deva(raw)
            tok = ALIASES.get(tok, tok)
        if tok and tok not in STOPWORDS:
            out.append(tok)
    return out

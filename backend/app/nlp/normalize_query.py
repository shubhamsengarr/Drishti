"""Query normalization: detect hi / en / hinglish and move Roman-script Hindi toward Devanagari.

Language rules (script first, lexicon second - see hinglish_lexicon.py for why it is a heuristic):
  Devanagari ratio > 0.6                       -> "hi"
  Devanagari ratio 0.1-0.6 (code-mixed script) -> "hinglish"
  Latin only, Hinglish lexicon matches         -> "hinglish"
  otherwise                                    -> "en"

Only lexicon words are transliterated; other Latin words (form, fee, date, semester) are
English loanwords and stay as typed. `original` is always returned untouched so retrieval can
search with both forms.
"""
from __future__ import annotations

import re

from .clean import clean_text
from .hinglish_lexicon import hindi_hits, looks_like_hinglish, to_devanagari, tokenize_latin
from .lang import EN_THRESHOLD, HI_THRESHOLD, devanagari_ratio

_WORD = re.compile(r"[A-Za-z]+")


def normalize_query(query: str) -> dict:
    """-> {original, normalized, query_language: hi|en|hinglish, hindi_tokens: [...]}"""
    cleaned = clean_text(query)
    ratio = devanagari_ratio(cleaned)
    tokens = tokenize_latin(cleaned)
    hits = hindi_hits(tokens)

    if ratio > HI_THRESHOLD:
        lang = "hi"
    elif ratio >= EN_THRESHOLD:
        lang = "hinglish"
    elif tokens and looks_like_hinglish(cleaned):
        lang = "hinglish"
    else:
        lang = "en"

    normalized = cleaned
    if lang != "en" and hits:
        normalized = _WORD.sub(lambda m: to_devanagari(m.group()), cleaned)
    return {"original": query, "normalized": normalized, "query_language": lang,
            "hindi_tokens": hits}

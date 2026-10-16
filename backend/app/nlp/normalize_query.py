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

from ..config import get_settings
from .clean import clean_text
from .hinglish_lexicon import hindi_hits, looks_like_hinglish, to_devanagari, tokenize_latin
from .lang import EN_THRESHOLD, HI_THRESHOLD, devanagari_ratio

_WORD = re.compile(r"[A-Za-z]+")


def normalize_query(query: str) -> dict:
    """-> {original, normalized, query_language: hi|en|hinglish, hindi_tokens: [...]}"""
    if get_settings().query_lid == "library":
        from . import romanized_hindi as R
        if R.available():
            return _normalize_library(query)
        _warn_missing_models()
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


def _normalize_library(query: str) -> dict:
    """Phase 14: romanized-Hindi detection with IndicLID-FTR + word evidence, transliteration with IndicXlit (see romanized_hindi.py)."""
    from . import romanized_hindi as R

    cleaned = clean_text(query)
    ratio = devanagari_ratio(cleaned)
    tokens = tokenize_latin(cleaned)
    if ratio > HI_THRESHOLD:
        return {"original": query, "normalized": cleaned, "query_language": "hi", "hindi_tokens": [], "lid": None}
    lid = R.classify(cleaned) if tokens else None
    if ratio >= EN_THRESHOLD or (lid and lid["is_romanized_hindi"]):
        normalized = R.to_devanagari_text(cleaned)
        changed = [t for t in tokens if R.word_to_devanagari(t) != t]
        return {"original": query, "normalized": normalized, "query_language": "hinglish", "hindi_tokens": changed, "lid": lid}
    return {"original": query, "normalized": cleaned, "query_language": "en", "hindi_tokens": [], "lid": lid}


_warned = []


def _warn_missing_models() -> None:
    if not _warned:
        import logging
        logging.getLogger(__name__).warning("QUERY_LID=library but the romanized-Hindi models are missing; using the curated list. "
                                            "Run: python -m backend.app.nlp.romanized_hindi")
        _warned.append(True)

"""Script-agnostic key matching for answer scoring (Phase 18).

A correct Hinglish answer written in Roman letters ("paanch din mein") must match an answer key written in Devanagari ("पाँच") and the other
way round. Both sides are compared in Devanagari space with the existing IndicXlit model: every Latin word is expanded into its 8 best
Devanagari transliterations (not only the single most frequent one, so "do" can still be दो although "do" is also an English word), every
Devanagari word stands for itself, and a key matches when a run of consecutive answer words has, word by word, at least one transliteration
in common with the key's words.

This is a FALLBACK: the original substring / numeric-token check runs first, so nothing that matched before can stop matching. Matching is
by whole words, so it cannot create a match inside a longer word. The same function scores both gates; it never looks at which gate wrote
the answer. Digits are not handled here (they were never script-dependent: Latin and Devanagari digits are folded by eval.metrics.fold).
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

_TOKEN = re.compile(r"[ऀ-ॿ]+|[A-Za-z]+")
_NUKTA, _CHANDRABINDU, _ANUSVARA = "़", "ँ", "ं"
_ZERO_WIDTH = "​‌‍﻿"


def dfold(word: str) -> str:
    """Spelling variants of the same Devanagari word fold together (nukta, chandrabindu vs anusvara, zero-width joiners)."""
    w = unicodedata.normalize("NFC", word).lower()
    for ch in _ZERO_WIDTH + _NUKTA:
        w = w.replace(ch, "")
    return w.replace(_CHANDRABINDU, _ANUSVARA)


@lru_cache(maxsize=20000)
def _latin_candidates(word: str) -> frozenset[str]:
    """The word itself plus the 8 best Devanagari transliterations of it (folded)."""
    from backend.app.nlp import romanized_hindi as R

    out = {word}
    try:
        _, xlit = R._load()
        res = xlit.translate_batch([["__hi__"] + list(word)], beam_size=8, num_hypotheses=8)
        out |= {dfold("".join(h)) for h in res[0].hypotheses}
    except Exception:    # noqa: BLE001 - models missing: the fallback simply adds nothing
        pass
    return frozenset(out)


def token_sets(text: str) -> list[frozenset[str]]:
    sets = []
    for t in _TOKEN.findall(unicodedata.normalize("NFC", text)):
        if "ऀ" <= t[0] <= "ॿ":
            sets.append(frozenset({dfold(t)}))
        else:
            sets.append(_latin_candidates(t.lower()))
    return sets


def phrase_matches(answer_sets: list[frozenset[str]], key: str) -> bool:
    k = token_sets(key)
    if not k or len(k) > len(answer_sets):
        return False
    return any(all(answer_sets[i + j] & k[j] for j in range(len(k))) for i in range(len(answer_sets) - len(k) + 1))


def group_matches(answer: str, group: str) -> bool:
    """group: 'a|b|c' = any alternative. Digit-only alternatives are not this module's business."""
    sets = None
    for alt in group.split("|"):
        if not _TOKEN.search(alt):
            continue
        if sets is None:
            sets = token_sets(answer)
        if phrase_matches(sets, alt):
            return True
    return False

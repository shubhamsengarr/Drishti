"""OCR-noise cleanup. Every rule here was driven by errors seen in real EasyOCR output on the
Phase 1 sample (see backend/tests/fixtures/phase1_sample_regions.json), not invented ones.

clean_text(text)    -> cleaned string
clean_region(region)-> region + {text_raw, text (cleaned), lang, spans}; text_raw keeps the
                       original OCR text so nothing is lost.
"""
from __future__ import annotations

import re
import unicodedata

from ..config import get_settings
from .lang import detect_language, split_by_language

DIGITS_LATIN = "latin"
DIGITS_KEEP = "keep"
DIGITS_DEVANAGARI = "devanagari"

_DEVA_DIGITS = "०१२३४५६७८९"
_TO_LATIN = str.maketrans(_DEVA_DIGITS, "0123456789")
_TO_DEVA = str.maketrans("0123456789", _DEVA_DIGITS)

DEVA = r"ऀ-ॿ"
CELL_SEP = " | "  # table_row regions join their cells with this (see cv/layout.py)


# ---- digits -----------------------------------------------------------------------------
def to_latin_digits(text: str) -> str:
    """१२०० -> 1200. Only digit characters change; number WORDS (एक सौ बीस) are untouched."""
    return text.translate(_TO_LATIN)


def to_devanagari_digits(text: str) -> str:
    """Inverse of to_latin_digits (for display / round-tripping)."""
    return text.translate(_TO_DEVA)


# ---- invisible characters ------------------------------------------------------------------
_JUNK = re.compile(r"[​﻿­\x00-\x08\x0b-\x1f\x7f]")
# ZWJ/ZWNJ only mean something between Devanagari characters; elsewhere they are OCR debris.
_STRAY_JOINER = re.compile(rf"(?<![{DEVA}])[‌‍]|[‌‍](?![{DEVA}])")

# ---- dehyphenation -------------------------------------------------------------------------
# "exami-\nnation" (line-end hyphen) and OCR'd "exami- nation" (space kept, lowercase continues)
_HYPHEN_NEWLINE = re.compile(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])")
_HYPHEN_SPACE = re.compile(r"(?<=[A-Za-z]{2})- (?=[a-z]{2})")

# ---- currency ------------------------------------------------------------------------------
# EasyOCR reads the rupee sign as र / रें (even रु) glued to or just before the digits.
# The lookbehind keeps us from touching a र that ends a real word (घर 10 -> unchanged).
# Heuristic: a *standalone* र/रें/रु directly before a number is treated as ₹.
_RUPEE_DEVA = re.compile(rf"(?<![{DEVA}])(?:रें|रै|रू\.?|रु\.?|र)\s*(?=[\d०-९])")
_RUPEE_LATIN = re.compile(r"(?<![A-Za-z])(?:Rs|INR)\.?\s*(?=\d)", re.I)
_RUPEE_SPACE = re.compile(r"₹\s+(?=\d)")

# ---- roman numerals ------------------------------------------------------------------------
# TARGETED FIX, NOT GENERAL OCR CORRECTION. The OCR engine reads the Roman numeral "III" as
# "Ill" (capital I + two lowercase L) after "Semester"; the same confusion hits II/IV. We
# only repair these look-alikes when they directly follow Semester/Sem, where the meaning is
# unambiguous. There is deliberately no spellchecker or dictionary lookup here.
_ROMAN_FIX = {"Ill": "III", "IIl": "III", "lII": "III", "lll": "III",
              "Il": "II", "lI": "II", "Iv": "IV", "lV": "IV"}
_ROMAN_AFTER_SEM = re.compile(
    r"\b((?i:Sem(?:ester)?|सेमेस्टर)\.?\s+)(Ill|IIl|lII|lll|Il|lI|Iv|lV)(?![A-Za-z])")

# ---- danda / pipe --------------------------------------------------------------------------
# "।" (danda) comes back as "|" or "॰" (U+0970, abbreviation sign). Only repaired when the
# mark follows Devanagari text; a "|" after English text is left alone.
_ABBREV_SIGN_MID = re.compile(rf"(?<=[{DEVA}])॰(?=[{DEVA}])")       # बी॰एससी -> बी.एससी
_DANDA_FIX = re.compile(rf"(?<=[{DEVA}])\s*[|॰]\s*")
_DANDA_SPACING = re.compile(r"।(?=[^\s।\"')\]])")                    # "है।विलंब" -> "है। विलंब"

# ---- whitespace / punctuation ----------------------------------------------------------------
_SPACE_BEFORE_PUNCT = re.compile(r"\s+(?=[,.;:?!।])")
_MULTI_SPACE = re.compile(r"[ \t\r\f\v]+")
_REPEAT_PUNCT = re.compile(r"([,;:!?।])\1+")


def clean_text(text: str, digits: str | None = None) -> str:
    """Clean one string (a paragraph, heading or a single table cell)."""
    digits = digits or get_settings().normalize_digits
    t = unicodedata.normalize("NFC", text)
    t = _JUNK.sub("", t)
    t = _STRAY_JOINER.sub("", t)
    t = _HYPHEN_NEWLINE.sub("", t)
    t = _HYPHEN_SPACE.sub("", t)
    if digits == DIGITS_LATIN:
        t = to_latin_digits(t)
    elif digits == DIGITS_DEVANAGARI:
        t = to_devanagari_digits(t)
    t = _fix_currency(t)
    t = _fix_lost_colon(t)
    t = _ROMAN_AFTER_SEM.sub(lambda m: m.group(1) + _ROMAN_FIX[m.group(2)], t)
    t = _ABBREV_SIGN_MID.sub(".", t)
    t = _DANDA_FIX.sub("। ", t)
    t = _DANDA_SPACING.sub("। ", t)
    t = _REPEAT_PUNCT.sub(r"\1", t)
    t = re.sub(r"\n+", " ", t)
    t = _MULTI_SPACE.sub(" ", t)
    t = _SPACE_BEFORE_PUNCT.sub("", t)
    return t.strip()


_STRAY_BEFORE_RUPEE = re.compile(rf"(?<![{DEVA}])(?:रें|रै|रू|रु|र)\s*(?=₹)")   # a rupee glyph read twice (र₹100)


# ---- clock times ------------------------------------------------------------------------------
# EasyOCR often drops the colon of a time ("7:30" -> "730": Phase 15, the parking order's one wrong answer, and the hostel mess
# breakfast row). A 3-digit number (or 10:00-12:59 as 4 digits) directly before AM / PM / बजे is a time, never a count or an amount.
_LOST_COLON = re.compile(r"(?<![\d,.:/\-₹])(1[0-2]|[1-9])([0-5]\d)(?!\d)(?=\s*(?:[AaPp]\.?[Mm]\.?|बजे))")


def _fix_lost_colon(t: str) -> str:
    return _LOST_COLON.sub(lambda m: f"{m.group(1)}:{m.group(2)}", t)


def _fix_currency(t: str) -> str:
    t = _STRAY_BEFORE_RUPEE.sub("", t)
    t = _RUPEE_DEVA.sub("₹", t)
    t = _RUPEE_LATIN.sub("₹", t)
    return _RUPEE_SPACE.sub("₹", t)


def clean_region(region: dict, digits: str | None = None) -> dict:
    """Return a copy of a Phase 1 region with cleaned text, language and per-language spans."""
    out = dict(region)
    raw = region.get("text_raw", region["text"])
    if region["type"] == "table_row":
        # cells are separated by " | " (a layout separator, not a danda/pipe error)
        cells = [clean_text(c, digits) for c in raw.split(CELL_SEP)]
        text = CELL_SEP.join(cells)
        spans = [{"text": c, "lang": detect_language(c)["lang"]} for c in cells if c]
    else:
        text = clean_text(raw, digits)
        spans = split_by_language(text)
    out.update(text_raw=raw, text=text, lang=detect_language(text)["lang"], spans=spans)
    return out

"""Language / script detection and per-language span splitting.

detect_language():
  Devanagari ratio (Devanagari letters / all letters)
      > 0.6  -> "hi"
      < 0.1  -> Latin text: "hinglish" if the Hinglish lexicon matches, otherwise langdetect
                (seed 0) as the tiebreak - "en" unless it confidently says another language
      else   -> "mixed"

split_by_language():
  Splits a region into language-tagged spans by script runs, so a region that merged an
  English and a Hindi paragraph can be chunked separately later. The original text is
  never modified here.
"""
from __future__ import annotations

import re

from langdetect import DetectorFactory, LangDetectException, detect_langs

from .hinglish_lexicon import looks_like_hinglish

DetectorFactory.seed = 0  # langdetect is non-deterministic otherwise

HI_THRESHOLD = 0.6
EN_THRESHOLD = 0.1
LANGDETECT_MIN_LETTERS = 20   # below this langdetect is too noisy to override "en"
LANGDETECT_MIN_PROB = 0.95    # only trust a non-English verdict when this confident
SPLIT_MIN_RUN = 3             # a script run shorter than this (in words) is absorbed

# Devanagari base letters only (independent vowels + consonants + a few extras). Matras,
# viramas and nasal signs are combining marks, not letters: counting them would make a short
# Hindi word outweigh a longer English one purely because of its diacritics.
_DEVA_LETTER = re.compile(r"[ऄ-हऽॐक़-ॡॱ-ॿ]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")


def devanagari_ratio(text: str) -> float:
    d = len(_DEVA_LETTER.findall(text))
    l = len(_LATIN_LETTER.findall(text))
    return d / (d + l) if d + l else 0.0


def detect_language(text: str) -> dict:
    """Return {"lang": hi|en|hinglish|mixed|und|<iso>, "devanagari_ratio": float, "method": str}."""
    ratio = round(devanagari_ratio(text), 3)
    has_latin = bool(_LATIN_LETTER.search(text))
    if ratio > HI_THRESHOLD:
        return {"lang": "hi", "devanagari_ratio": ratio, "method": "script"}
    if ratio >= EN_THRESHOLD:
        return {"lang": "mixed", "devanagari_ratio": ratio, "method": "script"}
    if not has_latin:
        return {"lang": "und", "devanagari_ratio": ratio, "method": "script"}  # digits/punctuation only
    if looks_like_hinglish(text):
        return {"lang": "hinglish", "devanagari_ratio": ratio, "method": "lexicon"}
    return {"lang": _langdetect_latin(text), "devanagari_ratio": ratio, "method": "langdetect"}


def _langdetect_latin(text: str) -> str:
    if len(_LATIN_LETTER.findall(text)) < LANGDETECT_MIN_LETTERS:
        return "en"
    try:
        top = detect_langs(text)[0]
    except LangDetectException:
        return "en"
    if top.lang != "en" and top.prob >= LANGDETECT_MIN_PROB:
        return top.lang
    return "en"


def _token_script(tok: str) -> str | None:
    d = len(_DEVA_LETTER.findall(tok))
    l = len(_LATIN_LETTER.findall(tok))
    if d == 0 and l == 0:
        return None  # digits / punctuation: neutral, joins the surrounding run
    return "hi" if d >= l else "en"


def split_by_language(text: str, min_run: int = SPLIT_MIN_RUN) -> list[dict]:
    """Split text into [{"text", "lang"}] spans at script changes.

    A script switch only starts a new span once `min_run` words of the other script follow,
    so bilingual labels like "Exam Fee परीक्षा शुल्क" stay in one (mixed) span.
    """
    toks = [(m.start(), m.end(), _token_script(m.group())) for m in re.finditer(r"\S+", text)]
    if not toks:
        return []

    # runs of consecutive same-script tokens; neutral tokens ride with the preceding run
    runs: list[list] = []  # [script, first_tok, last_tok, n_script_tokens]
    for i, (_, _, sc) in enumerate(toks):
        if sc is None:
            if runs:
                runs[-1][2] = i
            continue
        if runs and runs[-1][0] == sc:
            runs[-1][2] = i
            runs[-1][3] += 1
        else:
            if runs and runs[-1][2] < i - 1:  # leading neutrals already attached; keep contiguous
                runs[-1][2] = i - 1
            runs.append([sc, i, i, 1])
    if not runs:
        return [_span(text.strip())]
    runs[0][1] = 0
    runs[-1][2] = len(toks) - 1

    # absorb short runs into a neighbour, then fuse equal neighbours
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for i, r in enumerate(runs):
            if r[3] < min_run:
                j = i - 1 if i > 0 else i + 1
                n = runs[j]
                n[1], n[2], n[3] = min(n[1], r[1]), max(n[2], r[2]), n[3] + r[3]
                del runs[i]
                changed = True
                break
        merged: list[list] = []
        for r in runs:
            if merged and merged[-1][0] == r[0]:
                merged[-1][2], merged[-1][3] = r[2], merged[-1][3] + r[3]
            else:
                merged.append(r)
        runs = merged

    spans = []
    for _, a, b, _ in runs:
        chunk = text[toks[a][0]:toks[b][1]].strip()
        if chunk:
            spans.append(_span(chunk))
    return spans


def _span(chunk: str) -> dict:
    return {"text": chunk, "lang": detect_language(chunk)["lang"]}

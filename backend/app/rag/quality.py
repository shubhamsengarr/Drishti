"""OCR-quality measures for a retrieved passage (Phase 10).

The reranker judges topical relevance, not legibility: a line of OCR junk that happens to sit next to the right words
("Roll Number 2 3c9750? and classAtG mmLD") still scores as relevant, and the LLM then quotes the junk with a correct
citation. Two measures describe how trustworthy a passage's text is:

  ocr_conf       mean EasyOCR confidence of the passage's source regions, weighted by text length (measured; weak on its own
                 - see eval/results/SUMMARY.md, Phase 10: legible passages go down to 0.32 and wrong answers reach 0.78)
  garble_ratio   share of the passage's tokens that no real word or identifier looks like: a token mixing Devanagari letters
                 with Latin letters, Latin letters with Devanagari digits, a single digit buried between letter runs
                 (Snb2nimm, Reg8xo), or a stray symbol (^ $ ~ { } etc.). Every rule was chosen from tokens seen in real
                 OCR output and then checked against the tokens of all CORRECT answers so it flags none of them.
"""
from __future__ import annotations

import re

_DEVA_LETTER = re.compile(r"[ऄ-ह़-ौॐ-ॣॲ-ॿ]")
_DEVA_DIGIT = re.compile(r"[०-९]")
_LATIN = re.compile(r"[A-Za-z]")
_DIGIT_IN_WORD = re.compile(r"[A-Za-z]{2,}\d(?!\d)[A-Za-z]{2,}")
_STRAY = re.compile(r"[\^$~{}\\=<>\[\]]")
_EDGE = ".,;:!?()'\"“”‘’।|"


def _tokens(text: str) -> list[str]:
    out = []
    for raw in text.split():
        tok = raw.strip(_EDGE)
        if tok and tok != "-":
            out.append(tok)
    return out


def is_garbled_token(tok: str) -> bool:
    if "@" in tok:                       # an e-mail address: judged as a whole elsewhere, never by its symbols
        return False
    if len(tok) == 1:                    # a lone glyph is a logo mark / bullet the OCR read as "$" or "|": not a garbled word
        return False
    has_latin = bool(_LATIN.search(tok))
    if _DEVA_LETTER.search(tok) and has_latin:
        return True
    if _DEVA_DIGIT.search(tok) and has_latin:
        return True
    if _DIGIT_IN_WORD.search(tok):
        return True
    return bool(_STRAY.search(tok))


def garble_ratio(text: str) -> float:
    toks = _tokens(text)
    if not toks:
        return 0.0
    return sum(is_garbled_token(t) for t in toks) / len(toks)


def chunk_ocr_conf(chunk: dict, regions_by_id: dict) -> float | None:
    """Length-weighted mean confidence of the regions a chunk was built from (None when they are unknown)."""
    rs = [regions_by_id[i] for i in chunk.get("source_region_ids", []) if i in regions_by_id and regions_by_id[i].get("conf") is not None]
    if not rs:
        return None
    w = [max(1, len(r.get("text_raw", r.get("text", "")))) for r in rs]
    return round(sum(r["conf"] * x for r, x in zip(rs, w)) / sum(w), 4)


def passage_is_trustworthy(chunk: dict, conf_min: float, garble_max: float) -> tuple[bool, str]:
    """(ok, reason). Chunks indexed before Phase 10 carry no confidence and are judged on their text alone."""
    conf = chunk.get("ocr_conf")
    if conf is not None and conf < conf_min:
        return False, f"ocr_conf={conf:.2f} < {conf_min:.2f}"
    g = garble_ratio(chunk.get("text", ""))
    if g >= garble_max:
        return False, f"garble_ratio={g:.2f} >= {garble_max:.2f}"
    return True, "ok"

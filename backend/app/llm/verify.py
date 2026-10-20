"""Deterministic verification of the LLM's structured answer (Phase 17). This is the anti-hallucination guarantee, so it is plain code.

The answering call must return JSON
    {"answerable": bool, "answer": str, "cited_passage_ids": ["P2", ...], "evidence_quote": str}
and an answer is accepted ONLY if all of the following hold:
  1. the JSON parses (the caller retries once, then refuses);
  2. answerable is true, the answer is not empty, and at least one cited id names a passage that was actually given;
  3. the evidence quote is long enough to prove something (quote_min_chars) and appears in a CITED passage: exactly after
     normalisation (case, whitespace incl. no-break/narrow spaces, Devanagari digits, nukta), or by a fuzzy match at
     quote_min_ratio (rapidfuzz partial_ratio) to tolerate OCR noise in WORDS. Digits get no such tolerance: every number in the quote
     must also be in the passage it matched ("Rs 5,000" never matches "Rs 3,000", however similar the text is; found by the adversarial
     tests, a plain fuzzy match let it through);
  4. every number in the answer (dates, amounts, counts, times) occurs in a CITED passage (not merely in the quote, which is the
     model's own text). This is the numeric-grounding rule of the evaluation, applied at answer time.
Anything else is a refusal with a reason: not_found | invalid_json | no_citation | quote_not_in_passage | numbers_not_grounded.
What this cannot catch: a TRUE quote from a passage that does not answer the question, paired with an answer that merely reuses its
numbers (the "how many cows" case). That remains the LLM's judgement; the evaluation measures it.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field

from rapidfuzz import fuzz

_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_SPACES = re.compile(r"[\s   ​‌‍﻿]+")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_CITATION_MARK = re.compile(r"\[(?:P)?\d+\]")
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "").translate(_DEVA_DIGITS).lower().replace("़", "")
    return _SPACES.sub(" ", t).strip()


def numbers(text: str) -> list[str]:
    """Numeric tokens with thousands separators removed ('1,15,000' -> '115000'; '8:00' -> '8', '00')."""
    return [t.replace(",", "") for t in _NUM.findall(normalize(_CITATION_MARK.sub(" ", text or "")))]


def parse_answer_json(raw: str) -> dict | None:
    """Parse the model's reply into the expected shape, or None. Tolerates code fences and text around one JSON object."""
    if not raw:
        return None
    text = _FENCE.sub("", raw.strip())
    obj = None
    try:
        obj = json.loads(text)
    except ValueError:
        a, b = text.find("{"), text.rfind("}")
        if a != -1 and b > a:
            try:
                obj = json.loads(text[a:b + 1])
            except ValueError:
                return None
    if not isinstance(obj, dict) or not isinstance(obj.get("answerable"), bool):
        return None
    ids = obj.get("cited_passage_ids", [])
    if isinstance(ids, (str, int)):
        ids = [ids]
    if not isinstance(ids, list):
        return None
    return {"answerable": obj["answerable"], "answer": str(obj.get("answer") or "").strip(), "cited_passage_ids": ids,
            "evidence_quote": str(obj.get("evidence_quote") or "").strip()}


_PID = re.compile(r"^\[?\s*[Pp]?\s*(\d+)\s*\]?$")


def passage_index(pid) -> int | None:
    """'P2', 'p2', '[P2]', ' 2 ', 2 -> 2; anything else ('P-1', 'x', 'P2b') -> None"""
    m = _PID.match(str(pid).strip())
    return int(m.group(1)) if m else None


@dataclass
class Verdict:
    ok: bool
    reason: str                       # "" when ok, else one of the refusal reasons above
    cited: list[int] = field(default_factory=list)      # 1-based indexes of the cited passages that exist
    quote_passage: int | None = None  # the cited passage the quote was found in
    quote_ratio: float = 0.0
    missing_numbers: list[str] = field(default_factory=list)


def quote_in(quote: str, passage: str, min_ratio: float) -> float:
    """Match score in [0, 1] of the quote inside the passage: 1.0 for a normalised exact substring, else rapidfuzz partial_ratio / 100."""
    q, p = normalize(quote), normalize(passage)
    if not q or not p:
        return 0.0
    if q in p:
        return 1.0
    return fuzz.partial_ratio(q, p) / 100.0


def verify(parsed: dict | None, passages: list[str], *, min_ratio: float = 0.90, min_chars: int = 8) -> Verdict:
    """`passages` are the texts given to the model, in order: passage i is "P{i}"."""
    if parsed is None:
        return Verdict(False, "invalid_json")
    if not parsed["answerable"]:
        return Verdict(False, "not_found")
    answer, quote = parsed["answer"], parsed["evidence_quote"]
    cited = sorted({i for i in (passage_index(x) for x in parsed["cited_passage_ids"]) if i is not None and 1 <= i <= len(passages)})
    if not answer or not cited:
        return Verdict(False, "no_citation", cited)
    if len(normalize(quote)) < min_chars:
        return Verdict(False, "quote_not_in_passage", cited)
    best, where = 0.0, None
    qnums = set(numbers(quote))
    for i in cited:
        r = quote_in(quote, passages[i - 1], min_ratio)
        if r >= min_ratio and not qnums <= set(numbers(passages[i - 1])):
            r = 0.0                      # similar text but different digits: not this passage's text
        if r > best:
            best, where = r, i
    if best < min_ratio:
        return Verdict(False, "quote_not_in_passage", cited, None, best)
    have = set(numbers(" ".join(passages[i - 1] for i in cited)))
    missing = [n for n in numbers(answer) if n not in have]
    if missing:
        return Verdict(False, "numbers_not_grounded", cited, where, best, missing)
    return Verdict(True, "", cited, where, best)

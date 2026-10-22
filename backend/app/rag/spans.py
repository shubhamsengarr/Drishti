"""Span-level OCR quality and answer relevance for the llm_verified gate (Phase 18).

Two checks that look at the EVIDENCE QUOTE itself rather than at the passage it sits in:

  span_stats / span_verdict   Is the text the quote was copied from readable? A passage can be fine on average while the one value a
                              user asks for is OCR junk: "Roll Number 2 3c9750?" (the box read Devanagari digits next to a Latin letter,
                              "२ ३c९७५०?", and the cleaner then turned it into plain digits, hiding the garble). So the garble rules of
                              rag/quality.py are applied to the RAW text of the OCR boxes the quote covers, and the box confidence is
                              read from the same boxes. A quote whose ANSWER repeats a garbled token that carries a digit (an id or a number the
                              reader could not make out) is refused; so is a quote whose boxes are mostly garbled or very low confidence.
  relevance_score             Does the quote answer the QUESTION? The cross-encoder scores (question, quote); with a translation the
                              higher of the two scores counts. A quote that is real but about something else (the meal timings row for
                              "what is on the menu") scores far below one that states the answer. One local forward pass, no LLM call.
"""
from __future__ import annotations

import unicodedata

from ..llm.verify import quote_in
from .quality import _EDGE, is_garbled_token

_DEVA_TO_LATIN = str.maketrans("०१२३४५६७८९", "0123456789")


def _canon(tok: str) -> str:
    return unicodedata.normalize("NFC", tok).translate(_DEVA_TO_LATIN).strip(_EDGE).lower()


def region_for_quote(regions: list[dict], quote: str, min_ratio: float) -> dict | None:
    """The region whose text holds the quote best (None if none does)."""
    best, hit = 0.0, None
    for r in regions:
        score = quote_in(quote, r.get("text") or r.get("text_raw", ""), min_ratio)
        if score > best:
            best, hit = score, r
    return hit if best >= min_ratio else None


def span_stats(region: dict | None, quote: str, answer: str = "") -> dict | None:
    """Raw-text view of the quote: -> {tokens, garbled, garble_ratio, digit_garbled, min_conf}; None when the region has no OCR boxes
    (indexed before Phase 18), in which case the passage-level gate is all there is.
    `digit_garbled` lists the garbled digit-bearing tokens that the ANSWER repeats: a garbled token elsewhere in the quote line (the
    "2lst" of a date when only the start date was asked) does not make the answer unreliable, one the answer itself repeats does."""
    if not region or not region.get("cells"):
        return None
    wanted = {_canon(t) for t in quote.split()}
    said = {_canon(t) for t in answer.split()}
    raw, confs = [], []
    for text, conf in region["cells"]:
        hit = [t for t in text.split() if _canon(t) in wanted]
        if hit:
            raw += hit
            confs.append(conf)
    garbled = [t for t in raw if is_garbled_token(t.strip(_EDGE))]
    digit_garbled_all = [t for t in garbled if any(c.isdigit() for c in _canon(t))]
    return {"tokens": len(raw), "garbled": garbled, "garble_ratio": round(len(garbled) / len(raw), 3) if raw else 0.0,
            "digit_garbled_in_quote": digit_garbled_all, "digit_garbled": [t for t in digit_garbled_all if _canon(t) in said],
            "min_conf": min(confs) if confs else None}


def span_verdict(stats: dict | None, garble_max: float, conf_min: float) -> tuple[bool, str]:
    if stats is None:
        return True, "no span data"
    if stats["digit_garbled"]:
        return False, f"garbled token with digits: {stats['digit_garbled'][0]}"
    if stats["garble_ratio"] >= garble_max:
        return False, f"span garble_ratio={stats['garble_ratio']:.2f} >= {garble_max:.2f}"
    if stats["min_conf"] is not None and stats["min_conf"] < conf_min:
        return False, f"span ocr_conf={stats['min_conf']:.2f} < {conf_min:.2f}"
    return True, "ok"


def relevance_score(queries: list[dict], quote: str) -> float:
    """Cross-encoder score of (question, quote); the best over the original question and its English translation."""
    from .rerank import get_reranker

    scores = get_reranker().predict([(q["normalized"], quote) for q in queries], batch_size=8, show_progress_bar=False)
    return float(max(scores))

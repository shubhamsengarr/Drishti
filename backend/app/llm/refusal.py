"""Refusal: decide from the top reranked score, WITHOUT calling the LLM.

The threshold (REFUSAL_THRESHOLD) is a raw cross-encoder logit and is only meaningful for the
reranker it was calibrated with. The current value is a placeholder until the Phase 6 sweep.
"""
from __future__ import annotations

# Hinglish questions get Devanagari Hindi answers, so they share the Hindi messages.
NOT_FOUND = {
    "en": "I couldn't find this in the uploaded document.",
    "hi": "यह जानकारी अपलोड किए गए दस्तावेज़ में नहीं मिली।",
}
NOT_FOUND["hinglish"] = NOT_FOUND["hi"]


def not_found_message(query_language: str) -> str:
    return NOT_FOUND.get(query_language, NOT_FOUND["en"])


def should_refuse(hits: list[dict], threshold: float) -> tuple[bool, str]:
    """-> (refuse?, reason). Fails safe: no hits or no rerank score means refuse."""
    if not hits:
        return True, "no_passages"
    top = hits[0].get("rerank_score")
    if top is None:
        return True, "no_rerank_score"     # reranker skipped by the language gate: no evidence
    if top < threshold:
        return True, f"top_score {top:.2f} < threshold {threshold:.2f}"
    return False, ""

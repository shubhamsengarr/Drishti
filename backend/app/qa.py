"""/ask orchestration: normalize -> hybrid retrieve -> rerank -> refusal check -> Groq.

Routes reported to the client:
  "hybrid+rerank->llm"             answered by the LLM from the retrieved passages
  "refused"                        top score below REFUSAL_THRESHOLD; Groq NOT called
  "hybrid+rerank->llm->refused"    LLM judged the passages do not contain the answer
  "refused_low_ocr_quality"        the top passage's OCR is unreliable (low confidence or garbled tokens); Groq NOT called
  "hybrid+rerank->llm_error"       Groq failed under the threshold gate; see the error (HTTP 502)
llm_verified gate only, Groq failed (never a normal refusal, see _outage_response):
  "extractive_fallback"            top passage >= the threshold: its own text and box are returned, nothing generated
  "llm_unavailable"                otherwise: "answer service unavailable - try again"
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .config import get_settings
from .llm import groq_client
from .llm.answer_prompt import unavailable_text
from .llm.prompts import build_messages, cited_indices, is_not_found_answer, normalize_citations
from .llm.refusal import not_found_message, should_refuse
from .rag.index import get_index
from .rag.quality import passage_is_trustworthy
from .rag.retrieve import prepare_query, retrieve

logger = logging.getLogger(__name__)


@dataclass
class LLMFailure(Exception):
    code: str
    message: str
    body: dict = field(default_factory=dict)   # the normal /ask payload, so the UI can still show passages


def answer_question(doc_id: str, question: str) -> dict:
    """Dispatch on ANSWER_GATE: "llm_verified" (default, Phase 17) or the reranker-threshold gate of Phases 4-16."""
    if get_settings().answer_gate == "llm_verified":
        return answer_question_verified(doc_id, question)
    return answer_question_threshold(doc_id, question)


def answer_question_verified(doc_id: str, question: str) -> dict:
    """llm_verified gate: see answer_gate.py. The reranker score is shown, not used to decide."""
    from . import answer_gate

    r = answer_gate.run(doc_id, question)
    cited = set(r.cited)
    passages = [{"text": h["chunk"]["text"], "page": h["chunk"]["page"], "bbox": h["chunk"]["bbox"], "score": h["rerank_score"],
                 "id": f"P{i}", "cited": i in cited} for i, h in enumerate(r.passages, start=1)]
    top = r.hits[0]["rerank_score"] if r.hits else None
    base = {"rerank_score": top, "retrieved_passages": passages, "query_language": r.query_language, "gate": "llm_verified",
            "translation": r.english, "timings_ms": r.timings_ms, "answer": r.answer, "source": r.source, "refused": r.refused,
            "route": r.route, "evidence_quote": r.quote or None,
            "refusal_reason": None if not r.refused else {"not_found": "not_found", "low_ocr_quality": "low_ocr_quality", "unclear_text": "unclear_text",
                                                          "evidence_irrelevant": "evidence_irrelevant"}.get(r.reason, "evidence_failed")}
    _log_tokens(doc_id, r.tokens)
    if r.llm_error is not None:      # Groq failed (timeout / 5xx / rate limit after retries / connection): never a normal refusal
        return _outage_response(base, r.hits[0] if r.hits else None, r.llm_error.error_code, doc_id)
    logger.info("ask doc=%s lang=%s gate=llm_verified -> %s (%s) %s ms", doc_id, r.query_language, r.route, r.reason or "ok", r.timings_ms.get("total"))
    return base


def _log_tokens(doc_id: str, tokens: dict) -> None:
    """One line per question: the Groq tokens it used, and what is left of each model's daily budget (free tier: 200,000 tokens a day)."""
    from .llm import usage

    if not tokens.get("calls"):
        return
    lines = [usage.summary_line(m) for m in tokens["by_model"]]
    logger.info("ask doc=%s tokens: %d in %d call(s) %s | %s", doc_id, tokens["tokens"], tokens["calls"], tokens["by_model"], " | ".join(lines))


def _outage_response(base: dict, top_hit: dict | None, error_code: str, doc_id: str) -> dict:
    """LLM-free fallback for a Groq failure. If the best reranked passage clears the calibrated threshold (and its OCR is readable),
    answer with that passage's own text and box - the exact words from the document, nothing generated. Otherwise say the service is
    down: an outage must never look like a real "not in document" refusal."""
    s = get_settings()
    lang = base["query_language"]
    if top_hit is not None and top_hit["rerank_score"] >= s.refusal_threshold:
        chunk = top_hit["chunk"]
        ok, _ = passage_is_trustworthy(chunk, s.ocr_conf_min, s.garble_ratio_max)
        if ok:
            logger.warning("ask doc=%s -> LLM failure %s: extractive fallback (top %.2f)", doc_id, error_code, top_hit["rerank_score"])
            return {**base, "answer": chunk["text"], "source": {"page": chunk["page"], "bbox": list(chunk["bbox"])}, "refused": False,
                    "route": "extractive_fallback", "refusal_reason": None, "evidence_quote": None, "fallback": "extractive", "error_code": error_code}
    logger.warning("ask doc=%s -> LLM failure %s: answer service unavailable", doc_id, error_code)
    return {**base, "answer": unavailable_text(lang), "source": None, "refused": True, "route": "llm_unavailable",
            "refusal_reason": "service_unavailable", "evidence_quote": None, "fallback": "unavailable", "error_code": error_code}


def answer_question_threshold(doc_id: str, question: str) -> dict:
    """Returns exactly {answer, source, rerank_score, retrieved_passages, refused,
    query_language, route}. Raises KeyError/FileNotFoundError for an unknown doc and
    LLMFailure when Groq fails."""
    s = get_settings()
    idx = get_index(doc_id)
    q = prepare_query(question)
    hits = retrieve(idx, question, "hybrid_rerank", s.final_top_k, query=q)
    top_score = hits[0].get("rerank_score") if hits else None

    passages = [{"text": h["chunk"]["text"], "page": h["chunk"]["page"],
                 "bbox": h["chunk"]["bbox"], "score": h.get("rerank_score", h["score"])}
                for h in hits]
    base = {"rerank_score": top_score, "retrieved_passages": passages,
            "query_language": q["query_language"]}

    refuse, reason = should_refuse(hits, s.refusal_threshold)
    if refuse:
        route = "refused" if top_score is not None else "hybrid->refused"
        logger.info("ask doc=%s lang=%s -> route=%s llm_called=False (%s)",
                    doc_id, q["query_language"], route, reason)
        return {**base, "answer": not_found_message(q["query_language"]), "source": None,
                "refused": True, "route": route, "refusal_reason": "below_threshold"}

    if s.ocr_quality_gate:
        ok, why = passage_is_trustworthy(hits[0]["chunk"], s.ocr_conf_min, s.garble_ratio_max)
        if not ok:
            logger.info("ask doc=%s lang=%s -> route=refused_low_ocr_quality llm_called=False (%s)", doc_id, q["query_language"], why)
            return {**base, "answer": not_found_message(q["query_language"]), "source": None,
                    "refused": True, "route": "refused_low_ocr_quality", "refusal_reason": "low_ocr_quality"}

    # only passages that cleared the threshold go to the LLM, in rank order (= citation order)
    used = [h for h in hits if h["rerank_score"] >= s.refusal_threshold]
    llm_passages = [{"text": h["chunk"]["text"], "page": h["chunk"]["page"]} for h in used]
    result = groq_client.generate(build_messages(question, llm_passages, q["query_language"]))
    if not result.ok:
        logger.warning("ask doc=%s -> LLM failure %s", doc_id, result.error_code)
        raise LLMFailure(result.error_code, result.error_message,
                         {**base, "answer": "", "source": None, "refused": False,
                          "route": "hybrid+rerank->llm_error"})

    answer = normalize_citations(result.text)
    if is_not_found_answer(answer):
        logger.info("ask doc=%s -> LLM says not found", doc_id)
        return {**base, "answer": answer, "source": None, "refused": True,
                "route": "hybrid+rerank->llm->refused", "refusal_reason": "not_found"}

    cited = cited_indices(answer, len(used))
    src_chunk = used[(cited[0] if cited else 1) - 1]["chunk"]   # first cited passage, else the top one
    logger.info("ask doc=%s lang=%s -> route=hybrid+rerank->llm top=%.2f cited=%s",
                doc_id, q["query_language"], top_score, cited)
    return {**base, "answer": answer,
            "source": {"page": src_chunk["page"], "bbox": src_chunk["bbox"]},
            "refused": False, "route": "hybrid+rerank->llm"}

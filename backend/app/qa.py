"""/ask orchestration: normalize -> hybrid retrieve -> rerank -> refusal check -> Groq.

Routes reported to the client:
  "hybrid+rerank->llm"             answered by the LLM from the retrieved passages
  "refused"                        top score below REFUSAL_THRESHOLD; Groq NOT called
  "hybrid+rerank->llm->refused"    LLM judged the passages do not contain the answer
  "refused_low_ocr_quality"        the top passage's OCR is unreliable (low confidence or garbled tokens); Groq NOT called
  "hybrid+rerank->llm_error"       Groq failed; see the error (HTTP 502)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .config import get_settings
from .llm import groq_client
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
                "refused": True, "route": route}

    if s.ocr_quality_gate:
        ok, why = passage_is_trustworthy(hits[0]["chunk"], s.ocr_conf_min, s.garble_ratio_max)
        if not ok:
            logger.info("ask doc=%s lang=%s -> route=refused_low_ocr_quality llm_called=False (%s)", doc_id, q["query_language"], why)
            return {**base, "answer": not_found_message(q["query_language"]), "source": None,
                    "refused": True, "route": "refused_low_ocr_quality"}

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
                "route": "hybrid+rerank->llm->refused"}

    cited = cited_indices(answer, len(used))
    src_chunk = used[(cited[0] if cited else 1) - 1]["chunk"]   # first cited passage, else the top one
    logger.info("ask doc=%s lang=%s -> route=hybrid+rerank->llm top=%.2f cited=%s",
                doc_id, q["query_language"], top_score, cited)
    return {**base, "answer": answer,
            "source": {"page": src_chunk["page"], "bbox": src_chunk["bbox"]},
            "refused": False, "route": "hybrid+rerank->llm"}

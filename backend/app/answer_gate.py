"""The llm_verified answer gate (Phase 17): translate -> multi-query retrieve -> strict-JSON answer -> deterministic verification.

    run(doc_id, question, generate=groq_client.generate) -> GateResult

`generate` is injectable so the evaluation can run the SAME code with a cached, retrying generator. Nothing here raises for an LLM
outage: the translation step is optional (a failure just means "original query only") and a failed answering call is reported in
`llm_error` for the caller to turn into an HTTP 502. See llm/verify.py for exactly what makes an answer acceptable.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

from .config import get_settings
from .llm import groq_client, usage
from .llm.answer_prompt import answer_messages, refusal_text, translate_messages
from .llm.groq_client import LLMResult
from .llm.verify import Verdict, parse_answer_json, quote_in, verify
from .rag.index import get_index
from .rag.multi import retrieve_multi
from .rag.quality import passage_is_trustworthy
from .rag.spans import region_for_quote, relevance_score, span_stats, span_verdict
from .rag.retrieve import prepare_query
from .store.documents import load_regions

logger = logging.getLogger(__name__)
GPU_LOCK = threading.Lock()          # the reranker is not used from several threads at once (the evaluation runs questions in a pool)
_REGIONS: dict[str, dict] = {}

JSON_RETRY_NOTE = "Your previous reply was not a valid JSON object. Reply again with ONLY the JSON object described above, nothing else."


@dataclass
class GateResult:
    question: str
    query_language: str
    answer: str = ""
    refused: bool = True
    reason: str = ""                       # "" | not_found | invalid_json | no_citation | quote_not_in_passage | numbers_not_grounded | low_ocr_quality
                                           #    | unclear_text (the quote's own OCR boxes are unreadable) | evidence_irrelevant (the quote does not match the question)
    english: str | None = None             # the machine translation used for retrieval (None: skipped or failed)
    translation_status: str = "off"        # off | skipped_english | ok | failed
    hits: list[dict] = field(default_factory=list)          # reranked candidates, best first (reranker score = ordering/display only)
    passages: list[dict] = field(default_factory=list)      # the top-k given to the answering call
    parsed: dict | None = None
    verdict: Verdict | None = None
    quote: str = ""
    cited: list[int] = field(default_factory=list)
    source: dict | None = None             # {page, bbox} of the evidence
    raw: list[str] = field(default_factory=list)            # the model's raw replies (1, or 2 after a JSON retry)
    timings_ms: dict = field(default_factory=dict)
    llm_error: LLMResult | None = None
    # Phase 18: what the two quote-level checks saw, and the answer the model gave when one of them refused it (for the evaluation)
    relevance: float | None = None         # cross-encoder score of (question, quote), best over question / translation
    span: dict | None = None               # span_stats of the quote's OCR boxes
    candidate: dict | None = None          # {"answer", "quote"} the model gave, kept even when a check refused it
    tokens: dict = field(default_factory=dict)             # Groq tokens this question used: {"calls", "tokens", "by_model"}

    @property
    def route(self) -> str:
        if not self.refused:
            return "llm_verified"
        return {"not_found": "refused_not_found", "low_ocr_quality": "refused_low_ocr_quality", "unclear_text": "refused_unclear_text",
                "evidence_irrelevant": "refused_evidence_irrelevant"}.get(self.reason, "refused_evidence_failed")


def _regions(doc_id: str) -> dict:
    if doc_id not in _REGIONS:
        _REGIONS[doc_id] = {r["id"]: r for r in load_regions(doc_id)["regions"]}
    return _REGIONS[doc_id]


def quote_region(doc_id: str, chunk: dict, quote: str, min_ratio: float) -> dict | None:
    """The chunk's source REGION that holds the evidence quote (a paragraph or one table row), None if no single region does."""
    try:
        regs = _regions(doc_id)
        return region_for_quote([regs[rid] for rid in chunk.get("source_region_ids", []) if rid in regs], quote, min_ratio)
    except Exception:    # noqa: BLE001 - locating the quote must never break an answer
        logger.exception("could not locate the quote's region")
        return None


def narrow_source(doc_id: str, chunk: dict, quote: str, min_ratio: float, region: dict | None = None) -> dict:
    """The citation box: the region that holds the quote, else the chunk's own box."""
    region = region or quote_region(doc_id, chunk, quote, min_ratio)
    if region is not None:
        return {"page": chunk["page"], "bbox": list(region["bbox"])}
    return {"page": chunk["page"], "bbox": list(chunk["bbox"])}


def translate(question: str, q: dict, generate) -> tuple[str | None, str]:
    """-> (English text or None, status). Never raises, never blocks an answer on a slow call."""
    s = get_settings()
    if not s.translate_query:
        return None, "off"
    lid = q.get("lid")
    if s.translate_skip_english and q["query_language"] == "en" and lid and lid.get("p_english", 0) >= 0.99:
        return None, "skipped_english"
    try:
        r = generate(translate_messages(question), timeout_s=s.translate_timeout_s, max_retries=0, max_tokens=300, model=s.translate_model)
    except Exception:    # noqa: BLE001
        return None, "failed"
    if not r.ok:
        return None, "failed"
    text = r.text.strip().strip('"“”').strip()
    if not text or len(text) > 3 * len(question) + 80 or "\n" in text:
        return None, "failed"
    return text, "ok"


def run(doc_id: str, question: str, *, generate=None) -> GateResult:
    generate = generate or groq_client.generate
    s = get_settings()
    t0 = time.perf_counter()
    usage.begin()
    idx = get_index(doc_id)
    q = prepare_query(question)
    res = GateResult(question=question, query_language=q["query_language"])

    # 1. translate (optional) and build the query set
    t = time.perf_counter()
    res.english, res.translation_status = translate(question, q, generate)
    queries = [q]
    if res.english and res.english.strip().lower() != question.strip().lower():
        queries.append(prepare_query(res.english))
    res.timings_ms["translate"] = round((time.perf_counter() - t) * 1000)

    # 2. retrieve with every query, rerank against every query
    t = time.perf_counter()
    with GPU_LOCK:
        res.hits = retrieve_multi(idx, queries)
    res.passages = res.hits[:s.answer_top_k]
    res.timings_ms["retrieve"] = round((time.perf_counter() - t) * 1000)
    if not res.passages:
        res.reason = "not_found"
        return _done(res, t0)

    # 3. the OCR quality gate, unchanged: an unreadable top passage is never answered from
    ok, why = passage_is_trustworthy(res.passages[0]["chunk"], s.ocr_conf_min, s.garble_ratio_max)
    if not ok:
        logger.info("llm_verified: low OCR quality (%s)", why)
        res.reason = "low_ocr_quality"
        return _done(res, t0)

    # 4. the strict-JSON answering call (one retry for invalid JSON)
    t = time.perf_counter()
    messages = answer_messages(question, [{"text": h["chunk"]["text"], "page": h["chunk"]["page"]} for h in res.passages], res.english)
    texts = [h["chunk"]["text"] for h in res.passages]
    for attempt in (1, 2):
        r = generate(messages, json_mode=True, max_tokens=s.answer_max_tokens)
        if not r.ok:
            res.llm_error = r
            res.timings_ms["answer"] = round((time.perf_counter() - t) * 1000)
            return _done(res, t0)
        res.raw.append(r.text)
        res.parsed = parse_answer_json(r.text)
        if res.parsed is not None:
            break
        messages = messages + [{"role": "assistant", "content": r.text}, {"role": "user", "content": JSON_RETRY_NOTE}]
    res.timings_ms["answer"] = round((time.perf_counter() - t) * 1000)

    # 5. deterministic verification
    res.verdict = verify(res.parsed, texts, min_ratio=s.quote_min_ratio, min_chars=s.quote_min_chars)
    if not res.verdict.ok:
        res.reason = res.verdict.reason
        logger.info("llm_verified: refused (%s) q=%r", res.reason, question)
        return _done(res, t0)
    chunk = res.passages[res.verdict.quote_passage - 1]["chunk"]
    answer, quote = res.parsed["answer"], res.parsed["evidence_quote"]
    res.candidate = {"answer": answer, "quote": quote}
    region = quote_region(doc_id, chunk, quote, s.quote_min_ratio)

    # 6. is the text the quote was read from legible? (the raw OCR boxes behind the quote, not just the passage average)
    if s.span_ocr_gate:
        res.span = span_stats(region, quote, answer)
        ok, why = span_verdict(res.span, s.garble_ratio_max, s.span_conf_min)
        if not ok:
            logger.info("llm_verified: unclear text under the quote (%s) q=%r", why, question)
            res.reason = "unclear_text"
            return _done(res, t0)

    # 7. does the quote answer THIS question? (one local cross-encoder pass; the score is recorded even when the check is off)
    t = time.perf_counter()
    with GPU_LOCK:
        res.relevance = round(relevance_score(queries, quote), 3)
    res.timings_ms["relevance"] = round((time.perf_counter() - t) * 1000)
    if s.relevance_check and res.relevance < s.relevance_floor:
        logger.info("llm_verified: evidence not relevant (%.2f < %.2f) q=%r", res.relevance, s.relevance_floor, question)
        res.reason = "evidence_irrelevant"
        return _done(res, t0)

    res.refused, res.reason = False, ""
    res.answer, res.quote, res.cited = answer, quote, res.verdict.cited
    res.source = narrow_source(doc_id, chunk, res.quote, s.quote_min_ratio, region)
    return _done(res, t0)


def _done(res: GateResult, t0: float) -> GateResult:
    res.tokens = usage.end()
    res.timings_ms["total"] = round((time.perf_counter() - t0) * 1000)
    if res.refused and not res.answer:
        res.answer = refusal_text(res.reason, res.query_language)
    return res

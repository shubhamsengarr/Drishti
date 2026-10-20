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
from .llm import groq_client
from .llm.answer_prompt import answer_messages, refusal_text, translate_messages
from .llm.groq_client import LLMResult
from .llm.verify import Verdict, parse_answer_json, quote_in, verify
from .rag.index import get_index
from .rag.multi import retrieve_multi
from .rag.quality import passage_is_trustworthy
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

    @property
    def route(self) -> str:
        if not self.refused:
            return "llm_verified"
        return {"not_found": "refused_not_found", "low_ocr_quality": "refused_low_ocr_quality"}.get(self.reason, "refused_evidence_failed")


def _regions(doc_id: str) -> dict:
    if doc_id not in _REGIONS:
        _REGIONS[doc_id] = {r["id"]: r for r in load_regions(doc_id)["regions"]}
    return _REGIONS[doc_id]


def narrow_source(doc_id: str, chunk: dict, quote: str, min_ratio: float) -> dict:
    """The citation box: the chunk's source REGION that holds the evidence quote (a paragraph or one table row), else the chunk's own box."""
    try:
        regs = _regions(doc_id)
        best, box = 0.0, None
        for rid in chunk.get("source_region_ids", []):
            r = regs.get(rid)
            if r is None:
                continue
            score = quote_in(quote, r.get("text") or r.get("text_raw", ""), min_ratio)
            if score > best:
                best, box = score, r["bbox"]
        if box is not None and best >= min_ratio:
            return {"page": chunk["page"], "bbox": list(box)}
    except Exception:    # noqa: BLE001 - highlighting must never break an answer
        logger.exception("could not narrow the citation box")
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
        r = generate(translate_messages(question), timeout_s=s.translate_timeout_s, max_retries=0, max_tokens=256)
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
    res.refused, res.reason = False, ""
    res.answer, res.quote, res.cited = res.parsed["answer"], res.parsed["evidence_quote"], res.verdict.cited
    chunk = res.passages[res.verdict.quote_passage - 1]["chunk"]
    res.source = narrow_source(doc_id, chunk, res.quote, s.quote_min_ratio)
    return _done(res, t0)


def _done(res: GateResult, t0: float) -> GateResult:
    res.timings_ms["total"] = round((time.perf_counter() - t0) * 1000)
    if res.refused and not res.answer:
        res.answer = refusal_text(res.reason, res.query_language)
    return res

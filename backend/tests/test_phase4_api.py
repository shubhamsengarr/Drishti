"""Phase 4: Groq client, prompts, refusal, and the FastAPI endpoints.

Integration tests upload the REAL synthetic notice through POST /upload (OCR on GPU), then ask it
the real Phase 2/3 questions. The three answerable/refusal questions call the real Groq API and
need GROQ_API_KEY in .env plus network access.
"""
import re

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.config import get_settings
from backend.app.llm import groq_client
from backend.app.llm.groq_client import LLMResult
from backend.app.llm.prompts import (build_messages, cited_indices, is_not_found_answer,
                                     normalize_citations)
from backend.app.llm.refusal import NOT_FOUND, not_found_message, should_refuse
from backend.app.main import app
from backend.app.nlp.lang import devanagari_ratio
from backend.app.rag.rerank import get_reranker

ASK_KEYS = {"answer", "source", "rerank_score", "retrieved_passages", "refused",
            "query_language", "route",
            "gate", "refusal_reason", "evidence_quote", "translation", "timings_ms",
            "fallback", "error_code"}     # Phase 17 additions (both gates return them)
needs_groq = pytest.mark.skipif(not get_settings().groq_api_key, reason="GROQ_API_KEY not set")


def skip_if_quota_spent(r):
    """These tests call the real Groq API. A spent free-tier quota (HTTP 502 rate_limited) says nothing about the code, so skip, loudly."""
    if r.status_code == 502 and r.json().get("error", {}).get("code") == "rate_limited":
        pytest.skip("Groq quota exhausted (rate_limited): this live test needs the API")


@pytest.fixture(scope="module")
def client():
    get_reranker()                       # so /health can report the loaded reranker
    return TestClient(app)


@pytest.fixture(scope="module")
def doc(client, sample_png, ocr_reader):
    """The real sample, uploaded through the real endpoint."""
    with open(sample_png, "rb") as f:
        r = client.post("/upload", files={"file": ("notice_en_hi.png", f, "image/png")})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture
def groq_spy(monkeypatch):
    """Counts calls to the Groq choke point while passing them through."""
    calls = []
    real = groq_client.generate
    monkeypatch.setattr(groq_client, "generate", lambda m: (calls.append(m), real(m))[1])
    return calls


def fake_llm(monkeypatch, text=None, error=None):
    calls = []

    def gen(messages):
        calls.append(messages)
        if error:
            return LLMResult(False, error_code=error, error_message=f"simulated {error}")
        return LLMResult(True, text=text, model="fake")

    monkeypatch.setattr(groq_client, "generate", gen)
    return calls


# ------------------------------------------------------------------ health / CORS
def test_health(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["gpu"] is True
    assert h["reranker_model"] == "BAAI/bge-reranker-v2-m3"
    assert h["groq_configured"] is bool(get_settings().groq_api_key)
    assert h["models"]["reranker"] is True and h["refusal_threshold"] == get_settings().refusal_threshold


def test_cors_is_wide_open(client):
    pre = client.options("/ask", headers={"Origin": "http://localhost:5173",
                                          "Access-Control-Request-Method": "POST",
                                          "Access-Control-Request-Headers": "content-type"})
    assert pre.status_code == 200 and pre.headers["access-control-allow-origin"] == "*"
    r = client.get("/health", headers={"Origin": "http://example.test:9999"})
    assert r.headers["access-control-allow-origin"] == "*"


# ------------------------------------------------------------------ upload / pages
def test_upload_returns_full_summary(doc):
    assert set(doc) >= {"doc_id", "page_count", "pages", "stages", "entities", "regions_count"}
    assert doc["page_count"] == 1 and doc["pages"][0]["page"] == 1
    assert doc["pages"][0]["width"] > 0 and doc["pages"][0]["height"] > 0
    assert doc["stages"] == {"ocr": "done", "nlp": "done", "indexed": "done"}
    assert doc["regions_count"] >= 8
    amounts = sorted(e["value"] for e in doc["entities"] if e["type"] == "amount")
    assert amounts == [300, 500, 1200]


def test_page_image_served(client, doc):
    r = client.get(f"/pages/{doc['doc_id']}/1.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert r.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_get_document_matches_upload(client, doc):
    again = client.get(f"/documents/{doc['doc_id']}").json()
    assert again["doc_id"] == doc["doc_id"] and again["regions_count"] == doc["regions_count"]


def test_upload_and_lookup_errors(client, monkeypatch):
    assert client.post("/upload", files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 415
    assert client.post("/upload", files={"file": ("a.png", b"", "image/png")}).status_code == 400
    monkeypatch.setattr(get_settings(), "max_upload_mb", 1)
    big = b"0" * (1024 * 1024 + 10)
    assert client.post("/upload", files={"file": ("a.png", big, "image/png")}).status_code == 413
    assert client.get("/pages/nope_doc/1.png").status_code == 404
    assert client.get("/pages/bad id!/1.png").status_code == 400
    assert client.get("/documents/nope_doc").status_code == 404


# ------------------------------------------------------------------ /ask: real Groq, real sample
@needs_groq
def test_hinglish_question_gets_devanagari_answer_with_1200(client, doc, groq_spy):
    r = client.post("/ask", json={"doc_id": doc["doc_id"], "question": "pariksha shulk kitna hai"})
    skip_if_quota_spent(r)
    assert r.status_code == 200, r.text
    body = r.json()
    print("\nQ: pariksha shulk kitna hai\nA:", body["answer"])
    assert set(body) == ASK_KEYS
    assert body["query_language"] == "hinglish" and body["refused"] is False
    assert body["route"] == "hybrid+rerank->llm" and len(groq_spy) == 1
    assert devanagari_ratio(body["answer"]) > 0.5, body["answer"]      # answered in Devanagari Hindi
    assert "1200" in body["answer"]
    assert re.search(r"\[\d\]", body["answer"])                       # cites a passage number
    assert body["source"]["page"] == 1 and body["source"]["bbox"][1] == pytest.approx(0.468, abs=0.02)
    assert body["rerank_score"] > get_settings().refusal_threshold
    assert all(set(p) == {"text", "page", "bbox", "score", "id", "cited"} for p in body["retrieved_passages"])


@needs_groq
def test_english_question_gets_english_answer_with_500(client, doc, groq_spy):
    r = client.post("/ask", json={"doc_id": doc["doc_id"], "question": "What is the late fee?"})
    skip_if_quota_spent(r)
    assert r.status_code == 200, r.text
    body = r.json()
    print("\nQ: What is the late fee?\nA:", body["answer"])
    assert body["query_language"] == "en" and body["refused"] is False
    assert devanagari_ratio(body["answer"]) < 0.1, body["answer"]      # English
    assert "500" in body["answer"] and re.search(r"\[\d\]", body["answer"])
    assert body["source"]["bbox"][1] == pytest.approx(0.509, abs=0.02)  # the Late Fee row


@pytest.mark.parametrize("question, lang", [
    ("hostel curfew timing", "en"),
    ("छात्रावास का समय क्या है", "hi"),
])
def test_irrelevant_question_is_refused_without_calling_groq(client, doc, groq_spy, question, lang):
    before = groq_client.STATS["calls"]
    r = client.post("/ask", json={"doc_id": doc["doc_id"], "question": question})
    skip_if_quota_spent(r)
    body = r.json()
    print(f"\nQ: {question}\nA: {body['answer']}  (top score {body['rerank_score']:.2f})")
    assert r.status_code == 200 and set(body) == ASK_KEYS
    assert body["refused"] is True and body["route"] == "refused" and body["source"] is None
    assert body["answer"] == not_found_message(lang)
    assert body["rerank_score"] < get_settings().refusal_threshold
    assert groq_spy == []                                    # Groq was NOT called
    assert groq_client.STATS["calls"] == before
    assert body["retrieved_passages"]                         # still shows what was retrieved


def test_ask_validation(client, doc):
    assert client.post("/ask", json={"doc_id": doc["doc_id"], "question": ""}).status_code == 422
    assert client.post("/ask", json={"doc_id": "no_such_doc", "question": "x"}).status_code == 404
    assert client.post("/ask", json={"doc_id": "../etc", "question": "x"}).status_code == 400


# ------------------------------------------------------------------ /ask: mocked LLM paths
def test_source_follows_the_first_cited_passage(client, doc, monkeypatch):
    calls = fake_llm(monkeypatch, "Exam fee ₹1200 [1].")
    body = client.post("/ask", json={"doc_id": doc["doc_id"], "question": "What is the exam fee?"}).json()
    assert body["refused"] is False and body["route"] == "hybrid+rerank->llm"
    assert body["source"]["bbox"] == body["retrieved_passages"][0]["bbox"]
    prompt = calls[0]
    assert prompt[0]["role"] == "system" and "[1] (page 1)" in prompt[1]["content"]


def test_only_passages_above_threshold_reach_the_llm(client, doc, monkeypatch):
    calls = fake_llm(monkeypatch, "ok [1]")
    body = client.post("/ask", json={"doc_id": doc["doc_id"], "question": "What is the exam fee?"}).json()
    sent = calls[0][1]["content"].count("(page 1)")
    above = [p for p in body["retrieved_passages"] if p["score"] >= get_settings().refusal_threshold]
    assert sent == len(above) >= 1


def test_llm_saying_not_found_counts_as_refusal(client, doc, monkeypatch):
    fake_llm(monkeypatch, NOT_FOUND["en"])
    body = client.post("/ask", json={"doc_id": doc["doc_id"], "question": "What is the exam fee?"}).json()
    assert body["refused"] is True and body["route"] == "hybrid+rerank->llm->refused"
    assert body["source"] is None


@pytest.mark.parametrize("code", ["timeout", "rate_limited", "auth"])
def test_groq_failure_returns_502_with_clear_error_and_passages(client, doc, monkeypatch, code):
    fake_llm(monkeypatch, error=code)
    r = client.post("/ask", json={"doc_id": doc["doc_id"], "question": "What is the exam fee?"})
    body = r.json()
    assert r.status_code == 502 and body["error"]["code"] == code and body["error"]["message"]
    assert body["route"] == "hybrid+rerank->llm_error" and body["retrieved_passages"]


def test_missing_api_key_is_a_clean_error_not_a_crash(client, doc, monkeypatch):
    monkeypatch.setattr(get_settings(), "groq_api_key", "")
    r = client.post("/ask", json={"doc_id": doc["doc_id"], "question": "What is the exam fee?"})
    assert r.status_code == 502 and r.json()["error"]["code"] == "not_configured"


# ------------------------------------------------------------------ groq client retry behaviour
class FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def create(self, **kw):
        self.calls += 1
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        assert kw["temperature"] == 0 and kw["model"] == get_settings().groq_model
        msg = type("M", (), {"content": out})
        return type("R", (), {"choices": [type("C", (), {"message": msg})], "usage": None})


def fake_client(monkeypatch, outcomes):
    comp = FakeCompletions(outcomes)
    monkeypatch.setattr(groq_client, "_client_for",
                        lambda label, key, timeout_s=None: type("C", (), {"chat": type("X", (), {"completions": comp})})())
    monkeypatch.setattr(groq_client, "BACKOFF_BASE_S", 0)
    monkeypatch.setattr(get_settings(), "groq_api_key", "test-key")
    return comp


def _req():
    return httpx.Request("POST", "https://api.groq.com/x")


def test_transient_errors_are_retried_then_succeed(monkeypatch):
    import groq
    comp = fake_client(monkeypatch, [groq.APITimeoutError(request=_req()),
                                     groq.APIConnectionError(request=_req()), "hello"])
    res = groq_client.generate([{"role": "user", "content": "hi"}])
    assert res.ok and res.text == "hello" and res.attempts == 3 and comp.calls == 3


def test_retries_are_bounded_and_report_the_error(monkeypatch):
    import groq
    n = get_settings().groq_max_retries + 1
    comp = fake_client(monkeypatch, [groq.APITimeoutError(request=_req())] * n)
    res = groq_client.generate([{"role": "user", "content": "hi"}])
    assert not res.ok and res.error_code == "timeout" and comp.calls == n


def test_auth_errors_are_not_retried(monkeypatch):
    import groq
    resp = httpx.Response(401, request=_req())
    comp = fake_client(monkeypatch, [groq.AuthenticationError("bad key", response=resp, body=None)])
    res = groq_client.generate([{"role": "user", "content": "hi"}])
    assert not res.ok and res.error_code == "auth" and comp.calls == 1


# ------------------------------------------------------------------ prompts / refusal units
def test_prompt_enforces_grounding_citations_and_language():
    passages = [{"text": "Exam Fee ₹1200", "page": 1}, {"text": "Late Fee ₹500", "page": 2}]
    en = build_messages("What is the fee?", passages, "en")
    hi = build_messages("fee kitni hai", passages, "hinglish")
    assert "ONLY" in en[0]["content"] and "Do not use outside knowledge" in en[0]["content"]
    assert "square brackets" in en[0]["content"] and NOT_FOUND["en"] in en[0]["content"]
    assert "Write the answer in English" in en[0]["content"]
    assert "Hindi in Devanagari script" in hi[0]["content"] and NOT_FOUND["hi"] in hi[0]["content"]
    assert "[1] (page 1) Exam Fee ₹1200" in en[1]["content"] and "[2] (page 2) Late Fee" in en[1]["content"]
    assert en[1]["content"].endswith("Question: What is the fee?")


def test_citation_parsing_and_not_found_detection():
    assert cited_indices("शुल्क ₹500 है [2][1] और [2] [9]", 2) == [2, 1]
    assert cited_indices("no citations", 3) == []
    assert normalize_citations("The fee is ₹1200【1】 and ₹500【2】.") == "The fee is ₹1200[1] and ₹500[2]."
    assert is_not_found_answer(NOT_FOUND["hi"]) and is_not_found_answer(NOT_FOUND["en"])
    assert not is_not_found_answer("Exam fee is ₹1200 [1].")


def test_refusal_rules():
    hit = lambda s: {"rerank_score": s}
    assert should_refuse([], -3.0)[0] is True
    assert should_refuse([hit(-3.5)], -3.0)[0] is True
    assert should_refuse([hit(-3.0)], -3.0)[0] is False         # at the threshold: answer
    assert should_refuse([hit(2.0)], -3.0)[0] is False
    assert should_refuse([{"rerank_score": None}], -3.0) == (True, "no_rerank_score")
    assert not_found_message("hinglish") == NOT_FOUND["hi"] == not_found_message("hi")
    assert not_found_message("en") == NOT_FOUND["en"]

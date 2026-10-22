"""Phase 17: the llm_verified pipeline (answer_gate.run / qa.answer_question) with fake retrieval and a fake LLM, so every branch is
exercised without models or network: translation optional, JSON retried once, outage -> extractive / unavailable fallback, OCR gate, verification, source box."""
import json

import pytest

from backend.app import answer_gate, qa
from backend.app.config import get_settings
from backend.app.llm.groq_client import LLMResult

PASSAGE = "Your date of joining will be 30 June 2026. You are requested to report to the Human Resources department."
OTHER = "Your annual cost to company (CTC) will be ₹8,40,000."
REGIONS = {"r1": {"id": "r1", "bbox": [0.1, 0.30, 0.9, 0.34], "text": "Your date of joining will be 30 June 2026."},
           "r2": {"id": "r2", "bbox": [0.1, 0.35, 0.9, 0.39], "text": "You are requested to report to the Human Resources department."}}


def hit(text, score, rid=("r1", "r2"), conf=0.8):
    return {"chunk": {"id": "c", "text": text, "page": 1, "bbox": [0.1, 0.30, 0.9, 0.39], "source_region_ids": list(rid), "ocr_conf": conf},
            "rerank_score": score, "score": score}


@pytest.fixture
def world(monkeypatch):
    """Fake retrieval; `world.llm` is a list of replies the fake generator returns in order; `world.calls` records every call."""
    class W:
        hits = [hit(PASSAGE, -7.0), hit(OTHER, -9.0, rid=())]
        llm: list = []
        calls: list = []
        queries: list = []
    w = W()
    w.llm, w.calls, w.queries = [], [], []
    s = get_settings()
    monkeypatch.setattr(s, "answer_gate", "llm_verified")
    monkeypatch.setattr(s, "translate_query", True)
    monkeypatch.setattr(answer_gate, "get_index", lambda doc: object())
    monkeypatch.setattr(answer_gate, "prepare_query", lambda q: {"original": q, "normalized": q, "query_language": "hinglish", "lid": {"p_english": 0.0}})
    monkeypatch.setattr(answer_gate, "retrieve_multi", lambda idx, queries: (w.queries.append([q["original"] for q in queries]), w.hits)[1])
    monkeypatch.setattr(answer_gate, "load_regions", lambda doc: {"regions": list(REGIONS.values())})
    w.relevance = 5.0
    monkeypatch.setattr(answer_gate, "relevance_score", lambda queries, quote: w.relevance)      # Phase 18: the cross-encoder pass (tested in test_phase18_gate.py)
    answer_gate._REGIONS.clear()

    def gen(messages, **kw):
        w.calls.append((messages, kw))
        item = w.llm.pop(0)
        return item if isinstance(item, LLMResult) else LLMResult(True, text=item)
    w.gen = gen
    return w


def answer_json(**over):
    d = {"answerable": True, "answer": "Joining date: 30 June 2026", "cited_passage_ids": ["P1"], "evidence_quote": "Your date of joining will be 30 June 2026."}
    d.update(over)
    return json.dumps(d, ensure_ascii=False)


class TestHappyPath:
    def test_verified_answer_with_the_narrowed_citation_box(self, world):
        world.llm = ["When do I join?", answer_json()]
        r = answer_gate.run("d", "mujhe kbse jana h", generate=world.gen)
        assert not r.refused and r.route == "llm_verified" and r.reason == ""
        assert r.english == "When do I join?" and world.queries == [["mujhe kbse jana h", "When do I join?"]]
        assert r.cited == [1] and r.quote.startswith("Your date of joining")
        assert r.source == {"page": 1, "bbox": [0.1, 0.30, 0.9, 0.34]}           # the region holding the quote, not the whole chunk
        assert r.verdict.quote_ratio == 1.0 and set(r.timings_ms) >= {"translate", "retrieve", "answer", "total"}

    def test_the_reranker_score_does_not_gate(self, world):
        """top score -7.0 is far below the old -3.75 threshold; the answer is still given, because the quote verifies."""
        world.llm = ["When do I join?", answer_json()]
        assert not answer_gate.run("d", "mujhe kbse jana h", generate=world.gen).refused

    def test_the_answering_call_is_json_mode_and_labels_passages(self, world):
        world.llm = ["x", answer_json()]
        answer_gate.run("d", "q", generate=world.gen)
        messages, kw = world.calls[1]
        assert kw.get("json_mode") is True and "[P1]" in messages[1]["content"] and "[P2]" in messages[1]["content"]
        assert "Machine translation" in messages[1]["content"]


class TestTranslation:
    def test_failure_falls_back_to_the_original_query_only(self, world):
        world.llm = [LLMResult(False, error_code="timeout"), answer_json()]
        r = answer_gate.run("d", "mujhe kbse jana h", generate=world.gen)
        assert r.translation_status == "failed" and r.english is None and world.queries == [["mujhe kbse jana h"]] and not r.refused

    def test_translation_uses_a_short_timeout_and_no_retries(self, world):
        world.llm = ["x", answer_json()]
        answer_gate.run("d", "q", generate=world.gen)
        assert world.calls[0][1]["timeout_s"] == get_settings().translate_timeout_s and world.calls[0][1]["max_retries"] == 0

    @pytest.mark.parametrize("bad", ["", "line one\nline two", "x" * 400])
    def test_a_rambling_translation_is_discarded(self, world, bad):
        world.llm = [bad, answer_json()]
        r = answer_gate.run("d", "q", generate=world.gen)
        assert r.english is None and r.translation_status == "failed"

    def test_can_be_switched_off(self, world, monkeypatch):
        monkeypatch.setattr(get_settings(), "translate_query", False)
        world.llm = [answer_json()]
        r = answer_gate.run("d", "q", generate=world.gen)
        assert r.translation_status == "off" and len(world.calls) == 1

    def test_confidently_english_questions_skip_the_call(self, world, monkeypatch):
        monkeypatch.setattr(answer_gate, "prepare_query", lambda q: {"original": q, "normalized": q, "query_language": "en", "lid": {"p_english": 1.0}})
        world.llm = [answer_json()]
        r = answer_gate.run("d", "When do I join?", generate=world.gen)
        assert r.translation_status == "skipped_english" and len(world.calls) == 1


class TestRefusals:
    def test_not_answerable(self, world):
        world.llm = ["x", json.dumps({"answerable": False, "answer": "", "cited_passage_ids": [], "evidence_quote": ""})]
        r = answer_gate.run("d", "q", generate=world.gen)
        assert r.refused and r.reason == "not_found" and r.route == "refused_not_found" and "नहीं मिली" in r.answer

    def test_a_quote_that_is_not_in_the_passage_is_refused_with_the_evidence_message(self, world):
        world.llm = ["x", answer_json(evidence_quote="Your date of joining will be 1 July 2026.", answer="1 July 2026")]
        r = answer_gate.run("d", "q", generate=world.gen)
        assert r.refused and r.route == "refused_evidence_failed" and r.source is None and "1 July" not in r.answer

    def test_an_ungrounded_number_is_refused(self, world):
        world.llm = ["x", answer_json(answer="Joining date is 29 June 2026")]
        r = answer_gate.run("d", "q", generate=world.gen)
        assert r.refused and r.reason == "numbers_not_grounded"

    def test_invalid_json_is_retried_once_with_a_corrective_message_then_refused(self, world):
        world.llm = ["x", "I think it is June", "still not json"]
        r = answer_gate.run("d", "q", generate=world.gen)
        assert r.refused and r.reason == "invalid_json" and len(world.calls) == 3
        assert "not a valid JSON" in world.calls[2][0][-1]["content"]

    def test_invalid_json_then_valid_json_is_accepted(self, world):
        world.llm = ["x", "oops", answer_json()]
        r = answer_gate.run("d", "q", generate=world.gen)
        assert not r.refused and len(world.calls) == 3

    def test_the_ocr_quality_gate_still_refuses_before_any_answer_call(self, world):
        world.hits = [hit("Loe~cvm President Saciv", 2.0, conf=0.9)]
        world.llm = ["x"]
        r = answer_gate.run("d", "q", generate=world.gen)
        assert r.refused and r.route == "refused_low_ocr_quality" and len(world.calls) == 1        # only the translation call happened

    def test_no_passages(self, world):
        world.hits = []
        world.llm = ["x"]
        r = answer_gate.run("d", "q", generate=world.gen)
        assert r.refused and r.reason == "not_found"

    def test_an_llm_outage_is_reported_not_raised(self, world):
        world.llm = ["x", LLMResult(False, error_code="rate_limited", error_message="busy")]
        r = answer_gate.run("d", "q", generate=world.gen)
        assert r.llm_error is not None and r.llm_error.error_code == "rate_limited"


class TestApiShape:
    def test_answer_question_returns_the_contract(self, world, monkeypatch):
        world.llm = ["x", answer_json()]
        monkeypatch.setattr(answer_gate.groq_client, "generate", world.gen)
        out = qa.answer_question("d", "mujhe kbse jana h")
        assert out["gate"] == "llm_verified" and out["refused"] is False and out["route"] == "llm_verified"
        assert out["evidence_quote"].startswith("Your date") and out["translation"] == "x" and out["refusal_reason"] is None
        assert out["source"]["bbox"] == [0.1, 0.30, 0.9, 0.34] and out["rerank_score"] == -7.0
        assert [p["id"] for p in out["retrieved_passages"]] == ["P1", "P2"] and [p["cited"] for p in out["retrieved_passages"]] == [True, False]

    def test_refusal_reasons_for_the_ui(self, world, monkeypatch):
        monkeypatch.setattr(answer_gate.groq_client, "generate", world.gen)
        world.llm = ["x", json.dumps({"answerable": False})]
        assert qa.answer_question("d", "q")["refusal_reason"] == "not_found"
        world.llm = ["x", answer_json(answer="29 June 2026")]
        assert qa.answer_question("d", "q")["refusal_reason"] == "evidence_failed"

    @pytest.mark.parametrize("code", ["timeout", "rate_limited", "server_error", "connection_error"])
    def test_outage_with_a_confident_passage_returns_its_own_text_with_no_llm(self, world, monkeypatch, code):
        monkeypatch.setattr(answer_gate.groq_client, "generate", world.gen)
        world.hits = [hit(PASSAGE, -2.0), hit(OTHER, -9.0, rid=())]          # top passage clears the calibrated threshold (-3.75)
        world.llm = ["x", LLMResult(False, error_code=code, error_message="down")]
        out = qa.answer_question("d", "joining kab hai")
        assert out["fallback"] == "extractive" and out["route"] == "extractive_fallback" and out["error_code"] == code
        assert out["refused"] is False and out["answer"] == PASSAGE and out["evidence_quote"] is None   # the document's words, nothing generated
        assert out["source"] == {"page": 1, "bbox": [0.1, 0.30, 0.9, 0.39]} and out["retrieved_passages"]

    def test_outage_without_a_confident_passage_says_unavailable_not_not_found(self, world, monkeypatch):
        monkeypatch.setattr(answer_gate.groq_client, "generate", world.gen)
        world.llm = ["x", LLMResult(False, error_code="timeout", error_message="slow")]      # fixture top score is -7.0 < -3.75
        out = qa.answer_question("d", "q")
        assert out["fallback"] == "unavailable" and out["route"] == "llm_unavailable" and out["refusal_reason"] == "service_unavailable"
        assert out["refused"] is True and out["source"] is None and out["retrieved_passages"]
        assert out["answer"] == "उत्तर सेवा अभी उपलब्ध नहीं है — कृपया थोड़ी देर में फिर कोशिश करें।"      # hinglish query -> Hindi wording
        assert "not found" not in out["answer"].lower() and out["answer"] != qa.not_found_message("hinglish")

    def test_outage_with_an_unreadable_scan_does_not_return_garbled_text(self, world, monkeypatch):
        monkeypatch.setattr(answer_gate.groq_client, "generate", world.gen)
        world.hits = [hit(PASSAGE, -1.0, conf=0.1)]
        world.llm = ["x"]
        assert qa.answer_question("d", "q")["route"] == "refused_low_ocr_quality"        # the OCR gate answers before any LLM call, outage or not

    def test_a_normal_not_found_never_triggers_the_fallback(self, world, monkeypatch):
        monkeypatch.setattr(answer_gate.groq_client, "generate", world.gen)
        world.hits = [hit(PASSAGE, -2.0)]
        world.llm = ["x", json.dumps({"answerable": False})]
        out = qa.answer_question("d", "q")
        assert out.get("fallback") is None and out["refusal_reason"] == "not_found" and out["route"] == "refused_not_found"

    def test_translation_failing_alone_is_not_an_outage(self, world, monkeypatch):
        monkeypatch.setattr(answer_gate.groq_client, "generate", world.gen)
        world.llm = [LLMResult(False, error_code="timeout", error_message="slow"), answer_json()]
        out = qa.answer_question("d", "q")
        assert out.get("fallback") is None and out["refused"] is False and out["translation"] is None

    def test_the_outage_reaches_the_http_client_as_a_normal_200_with_the_fallback_flag(self, world, monkeypatch):
        from fastapi.testclient import TestClient
        from backend.app.main import app
        monkeypatch.setattr(answer_gate.groq_client, "generate", world.gen)
        monkeypatch.setattr("backend.app.api.routes_ask.index_dir", lambda d: type("P", (), {"__truediv__": lambda s, o: type("F", (), {"exists": lambda s: True})()})())
        world.hits = [hit(PASSAGE, -2.0)]
        world.llm = ["x", LLMResult(False, error_code="timeout", error_message="slow")]
        r = TestClient(app).post("/ask", json={"doc_id": "0123456789ab", "question": "joining kab hai"})
        assert r.status_code == 200 and r.json()["fallback"] == "extractive" and r.json()["answer"] == PASSAGE

    def test_the_old_gate_is_still_available_behind_the_flag(self, monkeypatch):
        calls = []
        monkeypatch.setattr(get_settings(), "answer_gate", "threshold")
        monkeypatch.setattr(qa, "answer_question_threshold", lambda d, q: calls.append(("threshold", q)) or {})
        monkeypatch.setattr(qa, "answer_question_verified", lambda d, q: calls.append(("verified", q)) or {})
        qa.answer_question("d", "q")
        monkeypatch.setattr(get_settings(), "answer_gate", "llm_verified")
        qa.answer_question("d", "q")
        assert calls == [("threshold", "q"), ("verified", "q")]

"""Phase 18: quote-level checks (span OCR, relevance), the translation model, token accounting and the second key. No models, no network."""
import json
import time

import httpx
import pytest

from backend.app import answer_gate, qa
from backend.app.config import get_settings
from backend.app.llm import groq_client, usage
from backend.app.llm.answer_prompt import refusal_text
from backend.app.rag import spans
from backend.tests.test_phase17_gate import PASSAGE, answer_json, world  # noqa: F401  (world is a fixture)


def region(text, cells, rid="r1"):
    return {"id": rid, "bbox": [0.1, 0.3, 0.9, 0.34], "text": text, "cells": cells}


# ------------------------------------------------------------------ span-level OCR
class TestSpanStats:
    def test_a_digit_garbled_token_is_found_in_the_raw_box_text_even_after_cleaning(self):
        # the OCR box read Devanagari digits next to a Latin letter; the cleaned text says plain digits and looks innocent
        r = region("Group Number Roll Number 2 3c9750? and class", [["Group Number Roll Number २ ३c९७५०? and class", 0.475]])
        st = spans.span_stats(r, "Roll Number 2 3c9750?", "2 3c9750?")
        assert st["digit_garbled"] == ["३c९७५०?"]
        assert spans.span_verdict(st, 0.20, 0.20) == (False, "garbled token with digits: ३c९७५०?")

    def test_a_garbled_token_the_answer_does_not_repeat_does_not_make_the_answer_unreliable(self):
        # "2lst" (read as २lst) sits in the same line as the start date; asking only for the start date does not rest on it
        r = region("internship will be from Ist july to 2lst august", [["internship will be from Ist july to २lst august", 0.44]])
        quote = "internship will be from Ist july to 2lst august"
        assert spans.span_verdict(spans.span_stats(r, quote, "Ist July"), 0.20, 0.20)[0]
        st = spans.span_stats(r, quote, "Internship 2lst August tak hai.")
        assert st["digit_garbled_in_quote"] == ["२lst"] and st["digit_garbled"] == ["२lst"] and not spans.span_verdict(st, 0.20, 0.20)[0]

    def test_clean_text_passes(self):
        r = region("Last Date: 15 November 2025", [["Last Date: 15 November 2025", 0.66]])
        st = spans.span_stats(r, "Last Date: 15 November 2025")
        assert st["garbled"] == [] and spans.span_verdict(st, 0.20, 0.20)[0]

    def test_a_garbled_word_without_digits_is_tolerated_in_a_long_quote(self):
        text = "पात्रताः वे सभी छात्र आवेदन कर सकते हैl जिन्होंने पिछले सेमेस्टर में"
        st = spans.span_stats(region("x", [[text, 0.45]]), text)
        assert st["garbled"] and spans.span_verdict(st, 0.20, 0.20)[0]

    def test_mostly_garbled_or_very_low_confidence_boxes_are_refused(self):
        text = "Snb2nimm Reg8xo ab$c d{e"
        assert not spans.span_verdict(spans.span_stats(region("x", [[text, 0.5]]), text), 0.20, 0.20)[0]
        ok, why = spans.span_verdict(spans.span_stats(region("Pay 500", [["Pay 500", 0.12]]), "Pay 500"), 0.20, 0.20)
        assert not ok and "span ocr_conf" in why

    def test_regions_without_box_data_are_not_judged(self):
        assert spans.span_stats({"text": "x"}, "x") is None and spans.span_verdict(None, 0.2, 0.2)[0]


class TestGateChecks:
    def test_unclear_text_under_the_quote_is_refused_with_its_own_reason(self, world, monkeypatch):
        monkeypatch.setattr(answer_gate, "span_stats", lambda r, q, a="": {"tokens": 5, "garbled": ["३c९७५०?"], "garble_ratio": 0.2, "digit_garbled": ["३c९७५०?"], "min_conf": 0.5})
        world.llm = ["x", answer_json()]
        r = answer_gate.run("d", "q", generate=world.gen)
        assert r.refused and r.reason == "unclear_text" and r.route == "refused_unclear_text"
        assert r.candidate["quote"].startswith("Your date") and r.answer == refusal_text("unclear_text", "hinglish") and "स्पष्ट नहीं" in r.answer

    def test_the_span_check_can_be_switched_off(self, world, monkeypatch):
        monkeypatch.setattr(get_settings(), "span_ocr_gate", False)
        monkeypatch.setattr(answer_gate, "span_stats", lambda r, q, a="": pytest.fail("must not run"))
        world.llm = ["x", answer_json()]
        assert not answer_gate.run("d", "q", generate=world.gen).refused

    def test_an_irrelevant_quote_is_refused_below_the_floor_and_kept_above_it(self, world, monkeypatch):
        monkeypatch.setattr(get_settings(), "relevance_check", True)
        monkeypatch.setattr(get_settings(), "relevance_floor", -5.0)
        world.llm, world.relevance = ["x", answer_json()], -6.0
        r = answer_gate.run("d", "q", generate=world.gen)
        assert r.refused and r.reason == "evidence_irrelevant" and r.relevance == -6.0 and r.route == "refused_evidence_irrelevant"
        assert r.candidate["answer"] == "Joining date: 30 June 2026"            # kept for the evaluation, never shown
        world.llm, world.relevance = ["x", answer_json()], -4.9
        assert not answer_gate.run("d", "q", generate=world.gen).refused

    def test_the_score_is_recorded_even_when_the_check_is_off(self, world, monkeypatch):
        monkeypatch.setattr(get_settings(), "relevance_check", False)
        world.llm, world.relevance = ["x", answer_json()], -99.0
        r = answer_gate.run("d", "q", generate=world.gen)
        assert not r.refused and r.relevance == -99.0

    def test_both_new_refusals_show_the_right_reasons_and_texts_to_the_ui(self, world, monkeypatch):
        monkeypatch.setattr(answer_gate.groq_client, "generate", world.gen)
        monkeypatch.setattr(get_settings(), "relevance_check", True)
        monkeypatch.setattr(get_settings(), "relevance_floor", -5.0)
        world.llm, world.relevance = ["x", answer_json()], -9.0
        out = qa.answer_question("d", "q")
        assert out["refusal_reason"] == "evidence_irrelevant" and out["refused"] and out["answer"] == qa.not_found_message("hinglish")


# ------------------------------------------------------------------ translation model
def test_translation_runs_on_the_small_model_and_answering_on_the_default(world):
    world.llm = ["x", answer_json()]
    answer_gate.run("d", "q", generate=world.gen)
    models = [kw.get("model") for _, kw in world.calls]
    assert models == [get_settings().translate_model, None] and get_settings().translate_model != get_settings().groq_model


# ------------------------------------------------------------------ token accounting and the second key
class FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes, self.calls = outcomes, []

    def create(self, **kw):
        self.calls.append(kw["model"])
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        msg = type("M", (), {"content": out})
        use = type("U", (), {"model_dump": lambda s: {"prompt_tokens": 900, "completion_tokens": 100, "total_tokens": 1000}})()
        return type("R", (), {"choices": [type("C", (), {"message": msg})], "usage": use})


def install(monkeypatch, outcomes_by_key, fallback=True):
    comps = {label: FakeCompletions(o) for label, o in outcomes_by_key.items()}
    comps.setdefault("fallback", FakeCompletions([]))
    monkeypatch.setattr(groq_client, "_client_for", lambda label, key, timeout_s=None: type("C", (), {"chat": type("X", (), {"completions": comps[label]})})())
    monkeypatch.setattr(groq_client, "BACKOFF_BASE_S", 0)
    monkeypatch.setattr(get_settings(), "groq_api_key", "primary-key")
    monkeypatch.setattr(get_settings(), "groq_api_key_fallback", "fallback-key" if fallback else "")
    return comps


def daily_limit_error():
    import groq
    msg = "Rate limit reached for model `openai/gpt-oss-120b` on tokens per day (TPD): Limit 200000, Used 199753, Requested 1978. Please try again in 12m27.7s."
    resp = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com/x"))
    return groq.RateLimitError(msg, response=resp, body={"error": {"message": msg}})


def test_tokens_are_counted_per_question_and_per_day(monkeypatch):
    install(monkeypatch, {"primary": ["a", "b"]})
    usage.begin()
    groq_client.generate([{"role": "user", "content": "x"}])
    groq_client.generate([{"role": "user", "content": "y"}], model="openai/gpt-oss-20b")
    q = usage.end()
    assert q["calls"] == 2 and q["tokens"] == 2000 and q["by_model"] == {get_settings().groq_model: 1000, "openai/gpt-oss-20b": 1000}
    assert usage.daily_total(get_settings().groq_model) == 1000 and usage.daily_total("openai/gpt-oss-20b") == 1000
    line = usage.summary_line(get_settings().groq_model)
    assert "primary key 1,000 / 200,000" in line and "fallback key 0 / 200,000" in line and "199,000 left" in line


def test_usage_is_persisted_so_the_daily_total_survives_a_restart(monkeypatch):
    install(monkeypatch, {"primary": ["a"]})
    groq_client.generate([{"role": "user", "content": "x"}])
    usage._rows = None                                               # a new process reads the file again
    assert usage.daily_total(get_settings().groq_model) == 1000
    stored = usage._file().read_text(encoding="utf-8")
    assert json.loads(stored.splitlines()[0])["key"] == "primary" and "primary-key" not in stored      # labels, never secrets


def test_a_spent_daily_quota_switches_to_the_fallback_key_at_once(monkeypatch):
    comps = install(monkeypatch, {"primary": [daily_limit_error()], "fallback": ["from fallback"]})
    t = time.time()
    r = groq_client.generate([{"role": "user", "content": "x"}])
    assert r.ok and r.text == "from fallback" and r.key == "fallback" and time.time() - t < 1.0
    assert len(comps["primary"].calls) == 1 and len(comps["fallback"].calls) == 1
    assert groq_client.key_status() == {"primary": "daily limit spent", "fallback": "ok"}


def test_the_spent_key_is_not_tried_again_for_that_model(monkeypatch):
    comps = install(monkeypatch, {"primary": [daily_limit_error()], "fallback": ["one", "two"]})
    groq_client.generate([{"role": "user", "content": "x"}])
    groq_client.generate([{"role": "user", "content": "y"}])
    assert len(comps["primary"].calls) == 1 and len(comps["fallback"].calls) == 2


def test_quota_is_tracked_per_model(monkeypatch):
    install(monkeypatch, {"primary": [daily_limit_error(), "small model works"], "fallback": ["x"]})
    groq_client.generate([{"role": "user", "content": "x"}])                          # 120B: primary spent -> fallback
    r = groq_client.generate([{"role": "user", "content": "t"}], model="openai/gpt-oss-20b")
    assert r.ok and r.key == "primary"                                                # the small model's budget on the primary key is untouched


def test_all_keys_spent_fails_fast_with_rate_limited(monkeypatch):
    install(monkeypatch, {"primary": [daily_limit_error()], "fallback": [daily_limit_error()]})
    t = time.time()
    r = groq_client.generate([{"role": "user", "content": "x"}])
    assert not r.ok and r.error_code == "rate_limited" and "daily token limit" in r.error_message and time.time() - t < 1.0


def test_without_a_fallback_key_a_spent_quota_is_reported_not_retried_forever(monkeypatch):
    comps = install(monkeypatch, {"primary": [daily_limit_error()]}, fallback=False)
    r = groq_client.generate([{"role": "user", "content": "x"}])
    assert not r.ok and r.error_code == "rate_limited" and len(comps["primary"].calls) == 1


def test_a_per_minute_limit_is_still_retried_on_the_same_key(monkeypatch):
    import groq
    resp = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com/x"))
    per_minute = groq.RateLimitError("Rate limit reached on tokens per minute (TPM): Limit 8000", response=resp, body=None)
    comps = install(monkeypatch, {"primary": [per_minute, "ok"]})
    r = groq_client.generate([{"role": "user", "content": "x"}])
    assert r.ok and r.key == "primary" and r.attempts == 2 and comps["fallback"].calls == []

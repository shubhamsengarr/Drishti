"""Groq chat-completion wrapper: temperature 0, timeout, retry on transient errors, and a
non-raising result so a Groq outage never crashes a request.

`generate()` is the single choke point for LLM calls. STATS["calls"] counts every invocation
(including failed ones) so tests and logs can prove the refusal path never reaches Groq.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from ..config import get_settings

logger = logging.getLogger(__name__)

STATS = {"calls": 0}
_client = None
_client_key = None

BACKOFF_BASE_S = 1.0


@dataclass
class LLMResult:
    ok: bool
    text: str = ""
    model: str = ""
    error_code: str = ""      # not_configured | auth | rate_limited | timeout | unavailable | bad_request | empty | unknown
    error_message: str = ""
    attempts: int = 0
    usage: dict | None = None


def _get_client():
    global _client, _client_key
    s = get_settings()
    key = (s.groq_api_key, s.groq_timeout_s)
    if _client is None or _client_key != key:
        from groq import Groq

        # max_retries=0: we do our own retry loop so we control which errors are retried
        _client = Groq(api_key=s.groq_api_key, timeout=s.groq_timeout_s, max_retries=0)
        _client_key = key
    return _client


def generate(messages: list[dict]) -> LLMResult:
    """Run one chat completion. Never raises; check `.ok`."""
    STATS["calls"] += 1
    s = get_settings()
    if not s.groq_api_key:
        return LLMResult(False, model=s.groq_model, error_code="not_configured",
                         error_message="GROQ_API_KEY is not set in .env")
    import groq

    transient = (groq.APIConnectionError, groq.APITimeoutError, groq.RateLimitError,
                 groq.InternalServerError)
    last: Exception | None = None
    for attempt in range(1, s.groq_max_retries + 2):
        try:
            extra = {"reasoning_effort": s.groq_reasoning_effort} if s.groq_reasoning_effort else {}
            resp = _get_client().chat.completions.create(
                model=s.groq_model, messages=messages, temperature=0,
                max_tokens=s.groq_max_tokens, **extra)
            text = (resp.choices[0].message.content or "").strip()
            if not text:
                return LLMResult(False, model=s.groq_model, error_code="empty",
                                 error_message="Groq returned an empty completion", attempts=attempt)
            usage = resp.usage.model_dump() if getattr(resp, "usage", None) else None
            return LLMResult(True, text=text, model=s.groq_model, attempts=attempt, usage=usage)
        except transient as e:
            last = e
            logger.warning("Groq transient error (attempt %d/%d): %s", attempt,
                           s.groq_max_retries + 1, type(e).__name__)
            if attempt <= s.groq_max_retries:
                time.sleep(BACKOFF_BASE_S * 2 ** (attempt - 1))
        except groq.AuthenticationError as e:
            return _fail("auth", "Groq rejected the API key (check GROQ_API_KEY)", e, attempt)
        except groq.APIStatusError as e:
            return _fail("bad_request", f"Groq returned HTTP {e.status_code}: {e.message}", e, attempt)
        except Exception as e:  # noqa: BLE001 - the request must survive anything the SDK throws
            return _fail("unknown", f"Unexpected LLM error: {type(e).__name__}", e, attempt)

    code = {"APITimeoutError": "timeout", "RateLimitError": "rate_limited"}.get(
        type(last).__name__, "unavailable")
    return _fail(code, f"Groq unavailable after {s.groq_max_retries + 1} attempt(s): "
                       f"{type(last).__name__}", last, s.groq_max_retries + 1)


def _fail(code: str, message: str, exc: Exception | None, attempts: int) -> LLMResult:
    logger.error("Groq call failed [%s]: %s (%s)", code, message, type(exc).__name__ if exc else "-")
    return LLMResult(False, model=get_settings().groq_model, error_code=code,
                     error_message=message, attempts=attempts)

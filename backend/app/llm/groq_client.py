"""Groq chat-completion wrapper: temperature 0, timeout, retry on transient errors, and a
non-raising result so a Groq outage never crashes a request.

`generate()` is the single choke point for LLM calls. STATS["calls"] counts every invocation
(including failed ones) so tests and logs can prove the refusal path never reaches Groq.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass

from ..config import get_settings
from . import usage as usage_mod

logger = logging.getLogger(__name__)

STATS = {"calls": 0}
_clients: dict[tuple, object] = {}
_exhausted: dict[tuple[str, str], float] = {}     # (key label, model) -> time.time() until which that key's DAILY quota counts as spent
_lock = threading.Lock()

BACKOFF_BASE_S = 1.0
_DAILY = re.compile(r"per day|\((?:TPD|RPD)\)", re.I)
_RETRY_IN = re.compile(r"try again in\s+(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:([\d.]+)s)?", re.I)


@dataclass
class LLMResult:
    ok: bool
    text: str = ""
    model: str = ""
    error_code: str = ""      # not_configured | auth | rate_limited | timeout | unavailable | bad_request | empty | unknown
    error_message: str = ""
    attempts: int = 0
    usage: dict | None = None
    key: str = ""             # which configured key served the call: "primary" | "fallback" (never the key itself)


def _keys() -> list[tuple[str, str]]:
    s = get_settings()
    keys = [("primary", s.groq_api_key)]
    if s.groq_api_key_fallback and s.groq_api_key_fallback != s.groq_api_key:
        keys.append(("fallback", s.groq_api_key_fallback))
    return [(label, k) for label, k in keys if k]


def _client_for(label: str, key: str, timeout_s: float | None):
    from groq import Groq

    s = get_settings()
    cache_key = (label, key, s.groq_timeout_s)
    with _lock:
        if cache_key not in _clients:
            # max_retries=0: we do our own retry loop so we control which errors are retried
            _clients[cache_key] = Groq(api_key=key, timeout=s.groq_timeout_s, max_retries=0)
        client = _clients[cache_key]
    return client if timeout_s is None else client.with_options(timeout=timeout_s)


def _retry_after_s(e: Exception) -> float:
    """Seconds until a spent daily quota frees up, from the error text ("try again in 8m5.5s") or the header; an hour when unknown."""
    m = _RETRY_IN.search(getattr(e, "message", "") or str(e))
    if m and any(m.groups()):
        h, mi, sec = (float(x) if x else 0.0 for x in m.groups())
        return max(30.0, h * 3600 + mi * 60 + sec)
    try:
        return max(30.0, float(e.response.headers.get("retry-after", 3600)))     # type: ignore[attr-defined]
    except Exception:    # noqa: BLE001
        return 3600.0


def key_status(model: str | None = None) -> dict[str, str]:
    """For /health-style diagnostics: label -> "ok" | "daily limit spent". No key material."""
    model = model or get_settings().groq_model
    now = time.time()
    return {label: ("daily limit spent" if _exhausted.get((label, model), 0) > now else "ok") for label, _ in _keys()}


def generate(messages: list[dict], *, timeout_s: float | None = None, max_retries: int | None = None,
             json_mode: bool = False, max_tokens: int | None = None, model: str | None = None) -> LLMResult:
    """Run one chat completion. Never raises; check `.ok`. Per-call overrides: a short timeout / no retries for the optional query
    translation (it must never block an answer), json_mode for the strict-JSON answering call, `model` for the translation model.
    When a key's DAILY token quota is spent the call moves to GROQ_API_KEY_FALLBACK (if configured) without waiting."""
    STATS["calls"] += 1
    s = get_settings()
    model = model or s.groq_model
    keys = _keys()
    if not keys:
        return LLMResult(False, model=model, error_code="not_configured",
                         error_message="GROQ_API_KEY is not set in .env")
    import groq

    transient = (groq.APIConnectionError, groq.APITimeoutError, groq.RateLimitError,
                 groq.InternalServerError)
    last: Exception | None = None
    retries = s.groq_max_retries if max_retries is None else max_retries
    attempt, switches = 0, 0
    while attempt <= retries:
        now = time.time()
        live = [(label, k) for label, k in keys if _exhausted.get((label, model), 0) <= now]
        if not live:
            wait = min(_exhausted.get((label, model), now) for label, _ in keys) - now
            return _fail("rate_limited", f"Groq daily token limit reached on every configured key (about {wait / 60:.0f} min until it frees up)", last, attempt)
        label, key = live[0]
        attempt += 1
        try:
            extra = {"reasoning_effort": s.groq_reasoning_effort} if s.groq_reasoning_effort and model.startswith("openai/gpt-oss") else {}
            if json_mode:
                extra["response_format"] = {"type": "json_object"}
            resp = _client_for(label, key, timeout_s).chat.completions.create(
                model=model, messages=messages, temperature=0,
                max_tokens=max_tokens or s.groq_max_tokens, **extra)
            text = (resp.choices[0].message.content or "").strip()
            usage = resp.usage.model_dump() if getattr(resp, "usage", None) else None
            usage_mod.record(model, label, usage)
            if not text:
                return LLMResult(False, model=model, error_code="empty",
                                 error_message="Groq returned an empty completion", attempts=attempt)
            return LLMResult(True, text=text, model=model, attempts=attempt, usage=usage, key=label)
        except transient as e:
            last = e
            if isinstance(e, groq.RateLimitError) and _DAILY.search(getattr(e, "message", "") or str(e)):
                until = time.time() + _retry_after_s(e)
                _exhausted[(label, model)] = until
                logger.warning("Groq daily quota spent on the %s key for %s (frees up in about %.0f min)%s", label, model, (until - time.time()) / 60,
                               "; switching to the fallback key" if any(l != label for l, _ in keys) else "")
                attempt -= 1                     # a spent quota is not a failed attempt: try the next key at once (bounded by the loop above)
                switches += 1
                if switches > len(keys):
                    break
                continue
            logger.warning("Groq transient error (attempt %d/%d): %s", attempt,
                           retries + 1, type(e).__name__)
            if attempt <= retries:
                time.sleep(BACKOFF_BASE_S * 2 ** (attempt - 1))
        except groq.AuthenticationError as e:
            return _fail("auth", f"Groq rejected the {label} API key (check .env)", e, attempt)
        except groq.APIStatusError as e:
            return _fail("bad_request", f"Groq returned HTTP {e.status_code}: {e.message}", e, attempt)
        except Exception as e:  # noqa: BLE001 - the request must survive anything the SDK throws
            return _fail("unknown", f"Unexpected LLM error: {type(e).__name__}", e, attempt)

    code = {"APITimeoutError": "timeout", "RateLimitError": "rate_limited"}.get(
        type(last).__name__, "unavailable")
    return _fail(code, f"Groq unavailable after {retries + 1} attempt(s): "
                       f"{type(last).__name__}", last, retries + 1)


def _fail(code: str, message: str, exc: Exception | None, attempts: int) -> LLMResult:
    logger.error("Groq call failed [%s]: %s (%s)", code, message, type(exc).__name__ if exc else "-")
    return LLMResult(False, model=get_settings().groq_model, error_code=code,
                     error_message=message, attempts=attempts)

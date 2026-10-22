"""Groq token accounting (Phase 18): what each question cost, and what is left of the free tier's daily token budget.

Groq's free tier limits tokens PER DAY and PER MODEL (gpt-oss-120b: 200,000 / 24 h). Every successful call is appended to
backend/data/groq_usage.jsonl ({t, model, key, prompt, completion, total}); `daily_total` sums the last 24 hours, so the figure survives a
server restart. Only token COUNTS are stored, never keys or text. `begin()` / `end()` bracket one question on the calling thread.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

from ..config import get_settings

logger = logging.getLogger(__name__)
WINDOW_S = 24 * 3600
_lock = threading.Lock()
_rows: list[dict] | None = None
_local = threading.local()


def _file() -> Path:
    return get_settings().data_path / "groq_usage.jsonl"


def _load() -> list[dict]:
    global _rows
    if _rows is None:
        _rows = []
        try:
            for line in _file().read_text(encoding="utf-8").splitlines():
                if line.strip():
                    _rows.append(json.loads(line))
        except FileNotFoundError:
            pass
        except Exception:    # noqa: BLE001 - accounting must never break an answer
            logger.exception("could not read the Groq usage file")
        cutoff = time.time() - WINDOW_S
        _rows = [r for r in _rows if r["t"] >= cutoff]
    return _rows


def record(model: str, key_label: str, usage: dict | None) -> dict | None:
    """Add one call's tokens; returns the row (None if the reply carried no usage)."""
    if not usage or not usage.get("total_tokens"):
        return None
    row = {"t": round(time.time(), 1), "model": model, "key": key_label, "prompt": usage.get("prompt_tokens", 0),
           "completion": usage.get("completion_tokens", 0), "total": usage["total_tokens"]}
    with _lock:
        _load().append(row)
        try:
            _file().parent.mkdir(parents=True, exist_ok=True)
            with _file().open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except Exception:    # noqa: BLE001
            logger.exception("could not write the Groq usage file")
    acc = getattr(_local, "acc", None)
    if acc is not None:
        acc["calls"] += 1
        acc["tokens"] += row["total"]
        acc["by_model"][model] = acc["by_model"].get(model, 0) + row["total"]
    return row


def daily_total(model: str, key_label: str | None = None) -> int:
    cutoff = time.time() - WINDOW_S
    with _lock:
        return sum(r["total"] for r in _load() if r["model"] == model and r["t"] >= cutoff and (key_label is None or r["key"] == key_label))


def begin() -> None:
    _local.acc = {"calls": 0, "tokens": 0, "by_model": {}}


def end() -> dict:
    acc = getattr(_local, "acc", None) or {"calls": 0, "tokens": 0, "by_model": {}}
    _local.acc = None
    return acc


def summary_line(model: str) -> str:
    """e.g. "openai/gpt-oss-120b last 24 h: primary key 41,200 / 200,000 tokens (about 158,800 left); fallback key 0 / 200,000 (about 200,000 left)"."""
    from . import groq_client

    budget = get_settings().groq_daily_token_budget
    parts = []
    for label, _ in groq_client._keys():
        used = daily_total(model, label)
        parts.append(f"{label} key {used:,} / {budget:,} tokens (about {max(0, budget - used):,} left)")
    return f"{model} last 24 h: " + "; ".join(parts)


def reset_for_tests() -> None:
    global _rows
    with _lock:
        _rows = []
    _local.acc = None

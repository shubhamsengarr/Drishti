"""Prompt construction: answer ONLY from numbered passages, cite them, reply in the right language.

Language policy (matches the frontend mockup): hi and hinglish questions -> Devanagari Hindi
answers; en questions -> English answers.
"""
from __future__ import annotations

import re

from .refusal import NOT_FOUND, not_found_message

LANG_NAME = {"en": "English", "hi": "Hindi in Devanagari script", "hinglish": "Hindi in Devanagari script"}

SYSTEM_TEMPLATE = """You answer questions about ONE uploaded document using ONLY the numbered passages given in the user message.

Rules:
1. Use only information that appears in the passages. Do not use outside knowledge, do not guess, do not infer facts that are not stated.
2. After each fact you state, cite the passage number(s) it came from in square brackets, e.g. [1] or [1][2]. Cite only passages you actually used.
3. Write the answer in {language}. This applies even if the question was typed in Roman script (Hinglish). Keep numbers, dates and the rupee sign exactly as written in the passages (use Latin digits, e.g. ₹1200, 15 November 2025). Keep proper nouns and English terms from the document as they are.
4. Be brief: one to three sentences, no preamble.
5. If the passages do not contain the answer, reply with exactly this sentence and nothing else, with no citations: {not_found}"""

_CITATION = re.compile(r"\[(\d+)\]")
_FULLWIDTH_CITATION = re.compile(r"[【\[](\d+)[】\]]")  # some models emit 【1】


def normalize_citations(answer: str) -> str:
    """Rewrite 【1】-style citations to the [1] form the UI and cited_indices() expect."""
    return _FULLWIDTH_CITATION.sub(lambda m: f"[{m.group(1)}]", answer)


def build_messages(question: str, passages: list[dict], query_language: str) -> list[dict]:
    """passages: [{text, page}] in citation order (passage 1 = first item)."""
    lang = LANG_NAME.get(query_language, LANG_NAME["en"])
    system = SYSTEM_TEMPLATE.format(language=lang, not_found=not_found_message(query_language))
    blocks = [f"[{i}] (page {p['page']}) {p['text']}" for i, p in enumerate(passages, start=1)]
    user = "Passages:\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def cited_indices(answer: str, n_passages: int) -> list[int]:
    """Passage numbers cited in the answer (1-based, in order of first citation, valid ones only)."""
    seen: list[int] = []
    for m in _CITATION.finditer(answer):
        i = int(m.group(1))
        if 1 <= i <= n_passages and i not in seen:
            seen.append(i)
    return seen


def is_not_found_answer(answer: str) -> bool:
    return any(msg in answer for msg in NOT_FOUND.values())

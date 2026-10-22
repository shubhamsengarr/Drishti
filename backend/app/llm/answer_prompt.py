"""Prompts for the llm_verified gate (Phase 17): query translation, and the strict-JSON answering call."""
from __future__ import annotations

from .refusal import not_found_message

TRANSLATE_SYSTEM = ("Translate the user's question into plain English. Output ONLY the English question. "
                    "Do not answer it, do not add any facts, do not add context or explanations. "
                    "If it is already English, repeat it unchanged.")

ANSWER_SYSTEM = """You answer questions about ONE uploaded document using ONLY the numbered passages [P1], [P2], ... in the user message.

Reply with ONE JSON object and nothing else:
{"answerable": true or false,
 "answer": "<the answer, or an empty string>",
 "cited_passage_ids": ["P1", ...],
 "evidence_quote": "<text copied from a cited passage, or an empty string>"}

Rules:
1. Use only what the passages say. No outside knowledge, no guessing, no facts that are not stated. If the passages do not contain the answer, reply {"answerable": false, "answer": "", "cited_passage_ids": [], "evidence_quote": ""}.
2. evidence_quote must be copied VERBATIM, character for character, from one of the passages you cite: the shortest stretch of text that states the answer, INCLUDING the label or subject the value belongs to (for a table row: the row label together with the value, e.g. \"Research scholar शोधार्थी; Books पुस्तकें: 8; Loan period अवधि: 30 days\", never the bare value \"30 days\"). Do not paraphrase, translate, correct or tidy it (OCR mistakes stay as they are).
3. Questions can be colloquial, abbreviated, misspelled or indirect, in English, Hindi (Devanagari) or Hinglish (Hindi in Roman letters), with SMS spellings (h = hai, kon = kaun, kb = kab, kbse = kab se, kya, kitna, paise = money). Work out what is being asked from what the passages are about: for example "kab se jana hai" asked about an internship letter asks for the start date. A question may also come with a machine translation into English; it can be imperfect, so trust the original question.
4. Write the answer in the same language and script style the question was asked in: English -> English; Hindi in Devanagari -> Hindi in Devanagari; Hinglish -> Hinglish in Roman letters. Keep numbers, dates, amounts and names exactly as in the passages, with Latin digits.
5. The answer is one to three short sentences. Every number or date in it must also appear in your evidence_quote or in a cited passage. If the passage has a number the OCR misread (for example \"Ist\" for 1st, \"2lst\" for 21st, \"4\" for A), copy it exactly as written instead of correcting it.
6. Answer only the thing that was asked. If the passages mention something related but DIFFERENT from what the question asks for, reply {"answerable": false, ...}. Examples: a question about a menu or food items when the passages only give meal timings; a question about the syllabus or topics of a course when the passages only give its title, code or faculty; a question about what a step in a diagram outputs when the passages only give the step's name; a question about a person's name when the passages only give their role; a question about an amount when the passages only name the item. The evidence_quote must itself STATE the answer, not merely contain the same words or the same subject as the question."""


def translate_messages(question: str) -> list[dict]:
    return [{"role": "system", "content": TRANSLATE_SYSTEM}, {"role": "user", "content": question}]


def answer_messages(question: str, passages: list[dict], english: str | None = None) -> list[dict]:
    """passages: [{text, page}] in order; passage i is labelled P{i}."""
    blocks = [f"[P{i}] (page {p['page']}) {p['text']}" for i, p in enumerate(passages, start=1)]
    user = "Passages:\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
    if english and english.strip().lower() != question.strip().lower():
        user += f"\nMachine translation of the question into English (may be imperfect): {english}"
    return [{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": user}]


def refusal_text(reason: str, query_language: str) -> str:
    """The sentence shown to the user. 'not found' keeps the standard localized message; a failed check says so."""
    if reason in ("not_found", "evidence_irrelevant"):
        return not_found_message(query_language)
    if query_language in ("hi", "hinglish"):
        return {"low_ocr_quality": "इस दस्तावेज़ का स्कैन इस जानकारी के लिए पर्याप्त स्पष्ट नहीं है, इसलिए मैं सही उत्तर नहीं दे सकता।",
                "unclear_text": "दस्तावेज़ में यहाँ का पाठ स्पष्ट नहीं है, इसलिए मैं इसे भरोसे के साथ नहीं बता सकता।"}.get(
            reason, "उत्तर की जाँच दस्तावेज़ के पाठ से मेल नहीं खाई, इसलिए मैं इसे नहीं बता रहा।")
    return {"low_ocr_quality": "The scan of this document is not clear enough for this information, so I can't answer reliably.",
            "unclear_text": "The document text here is unclear, so I can't give this answer reliably."}.get(
        reason, "I couldn't verify this answer against the document text, so I'm not giving it.")


def unavailable_text(query_language: str) -> str:
    """Shown when the answer service (Groq) failed and no extractive answer is safe: deliberately not the 'not found' message."""
    if query_language in ("hi", "hinglish"):
        return "उत्तर सेवा अभी उपलब्ध नहीं है — कृपया थोड़ी देर में फिर कोशिश करें।"
    return "Answer service unavailable — try again."

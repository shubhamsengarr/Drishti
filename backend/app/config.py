"""Application settings, loaded from .env (nothing hardcoded elsewhere)."""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # LLM (used from Phase 4)
    groq_api_key: str = ""
    # Phase 18: used automatically when the primary key's DAILY token quota is spent (a second account on the free tier).
    groq_api_key_fallback: str = ""
    # Groq's free tier gives 200,000 tokens per day per model (gpt-oss-120b); only used to print "how many tokens are left" in the log.
    groq_daily_token_budget: int = Field(200000, ge=1)
    # llama-3.3-70b-versatile (the original plan default) is no longer served by Groq (404
    # model_not_found as of Oct 2026); gpt-oss-120b is the default now. Override with GROQ_MODEL.
    groq_model: str = "openai/gpt-oss-120b"
    # Reasoning models only (gpt-oss: low|medium|high). Empty = parameter not sent.
    groq_reasoning_effort: str = "low"
    groq_timeout_s: float = Field(20.0, gt=0)
    groq_max_retries: int = Field(2, ge=0)   # retries on transient errors (timeouts, 429, 5xx)
    groq_max_tokens: int = Field(1024, ge=16)  # includes reasoning tokens on reasoning models

    # Runtime
    device: str = "cuda"
    log_level: str = "INFO"

    # RAG (used from Phase 3/4)
    # Raw bge-reranker-v2-m3 logit, valid only for that model. DELIBERATELY NOT the measured optimum: the Phase 6
    # calibration found -4.26 (F1-optimal), but that sits only 0.04 above the highest-scoring unanswerable question
    # (-4.30) and cross-validates worse. Phase 16 moved the operating point from -3.5 to -3.75: it recovers 2 more correct
    # answers (116/129) and still refuses all 42 unanswerable questions with a 0.55 margin (-3.5 had 0.80). Phase 15 showed
    # the Hinglish and table fixes leave the near-misses at -3.60 to -3.79. Rationale and numbers: eval/results/SUMMARY.md.
    # Re-calibrate (python -m eval.run_eval) when the reranker, the corpus or the OCR changes.
    refusal_threshold: float = -3.75
    # Phase 17: who decides that a question is answerable. "threshold" = the reranker's top score against REFUSAL_THRESHOLD (Phases 4-16);
    # "llm_verified" = the LLM answers from the top passages as strict JSON {answerable, answer, cited_passage_ids, evidence_quote} and the
    # CODE verifies the quote and the numbers (qa.py, llm/verify.py). The reranker only orders and displays passages in that mode.
    answer_gate: str = Field("llm_verified", pattern="^(threshold|llm_verified)$")
    # llm_verified: translate the question to plain English (one short LLM call) and retrieve with both the original and the translation.
    translate_query: bool = True
    translate_skip_english: bool = True       # skip the call when IndicLID is >= 0.99 sure the question is already English
    translate_timeout_s: float = Field(4.0, gt=0)
    # Phase 18: the translation runs on a smaller model so it does not eat the answering model's daily token budget (limits are per model).
    # llama-3.1-8b-instant, the first choice, is no longer served by Groq (404 model_not_found, Oct 2026); gpt-oss-20b reproduced the
    # 120B translations on the colloquial questions, qwen3.8-27b mistranslated "bus pass" (see eval/results/SUMMARY.md, Phase 18).
    translate_model: str = "openai/gpt-oss-20b"
    answer_top_k: int = Field(6, ge=1, le=12)  # passages given to the answering call
    # max_tokens of the strict-JSON answering call (the reply is a short JSON object plus low-effort reasoning). Groq counts the REQUESTED
    # max_tokens against the per-minute token budget, so 1,500 would throttle a small account to ~3 questions a minute.
    answer_max_tokens: int = Field(800, ge=200)
    quote_min_ratio: float = Field(0.90, ge=0.5, le=1.0)   # fuzzy match (rapidfuzz partial_ratio / 100) of the evidence quote in a cited passage
    quote_min_chars: int = Field(8, ge=1)      # a shorter quote proves nothing (any digit matches somewhere)
    # Phase 18: the evidence quote must be about what was asked. The reranker scores (question, quote) - against the original question and
    # the English translation, the higher wins - and an answer whose quote scores below the floor is refused ("evidence_irrelevant").
    # No extra LLM call. The floor is calibrated on the validation split only (eval/calibrate_relevance.py), see SUMMARY.md.
    relevance_check: bool = True
    relevance_floor: float = -12.02          # validation split: lowest correct (question, quote) score -11.02 minus a 1.0 margin (eval/results/phase18/calibration.json)
    # Phase 18: the OCR quality gate also applies to the exact text the quote comes from (its OCR boxes), not just to the top passage.
    span_ocr_gate: bool = True
    span_conf_min: float = Field(0.20, ge=0, le=1)   # validation split: lowest OCR-box confidence behind a correct quote 0.254 minus a 0.05 margin
    embed_model: str = "intfloat/multilingual-e5-small"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rrf_k: int = Field(60, ge=1)             # RRF constant: score = 1 / (rrf_k + rank)
    fusion_alpha: float = Field(0.5, ge=0, le=1)  # weight of dense in RRF; BM25 gets 1 - alpha
    retrieve_top_k: int = Field(20, ge=1)    # per-retriever candidates fed into fusion
    rerank_top_n: int = Field(10, ge=1)      # fused candidates sent to the cross-encoder
    final_top_k: int = Field(5, ge=1)        # passages returned after reranking
    max_chunk_chars: int = Field(700, ge=100)
    # Query languages the cross-encoder is applied to (gate). All languages by default now that
    # the reranker is multilingual. With the English-only MS-MARCO model (which scores every
    # Devanagari passage high regardless of query - measured in Phase 3) set this to "en".
    rerank_query_langs: str = "en,hi,hinglish"
    # Phase 14: how romanized Hindi is detected and transliterated. "library" = IndicLID-FTR + IndicXlit + wordfreq with the curated
    # list as a backstop (nlp/romanized_hindi.py; models in models_dir, falls back to "lexicon" with a warning if they are missing);
    # "lexicon" = the curated ~55-word list alone (Phases 2-13). Library mode: +8 correct Hinglish answers, no change for en/hi.
    query_lid: str = Field("library", pattern="^(lexicon|library)$")
    # Phase 14: give the reranker the document's first line together with every passage (rag/rerank.py). Built and measured, OFF:
    # it did not fix the topic-less lead case and lifted two unanswerable near-misses above -3.5 (eval/results/SUMMARY.md, Phase 14).
    rerank_doc_context: bool = False
    models_dir: str = "backend/data/models"
    # "normalized" = Devanagari-normalized query only; "both" = also the original Roman query
    query_variants: str = "normalized"

    # CV
    pdf_dpi: int = Field(200, ge=72, le=600)
    max_image_side: int = Field(2200, ge=512)
    ocr_langs: str = "hi,en"
    # Phase 8: re-read digit-bearing lines with the English-only recognizer and adopt its NUMBERS where the two readings
    # differ only by a known confusion (rupee sign / comma / script of digits). See backend/app/cv/numeric.py.
    ocr_number_pass: bool = True
    # Phase 16: on pages that contain table rows, re-detect with a more sensitive setting and accept only short numbers the default
    # detector missed (the lone "4" cell of a library table). See cv/cells.py.
    ocr_recover_cells: bool = True
    # Phase 16: a table row's chunk starts with the heading printed directly above its table ("Mess Timings"), so a row such as
    # "Dinner: 8:00 PM 9:30 PM" still says what it is a row of. See rag/chunking.py.
    chunk_table_caption: bool = True
    # Phase 10: in-plane deskew of each page image before OCR (rotation only, no perspective correction). See cv/deskew.py.
    # OFF by default (Phase 11): built and measured, not yet trusted. It restores reading order on pure in-plane tilt, but on the one
    # tilted real photo the levelled page let EasyOCR merge two stacked header lines into one box (ADVOCATE + Enrol No. -> "APVOCAZE"),
    # costing 3 correct answers. Candidate fix (EasyOCR ycenter_ths 0.5 -> 0.3) changes OCR for every document and is not yet validated.
    deskew_enabled: bool = False
    deskew_max_deg: float = Field(15.0, gt=0)
    deskew_min_deg: float = Field(0.75, ge=0)    # smaller tilts are left alone: a flat scan carries +-0.3, and rotating by 0.4 blurred a page enough to lose a number
    deskew_min_gain: float = Field(1.05, gt=0)   # the rotated page must be at least this much sharper than the original
    # Phase 10: refuse (no LLM call) when the TOP passage's text is not trustworthy, even if its rerank score clears the threshold.
    # Both limits come from the measured distributions (eval/results/SUMMARY.md, Phase 10): ocr_conf_min sits just under the lowest
    # confidence of any legible answer-bearing passage (0.32 over 261 of them; a first limit of 0.40, fitted to the original 112 correct
    # answers, would have refused 6% of the new training positives); garble_ratio_max sits above every legible top passage (<= 0.04).
    ocr_quality_gate: bool = True
    ocr_conf_min: float = Field(0.30, ge=0, le=1)
    garble_ratio_max: float = Field(0.20, gt=0, le=1)
    layout_gap_factor: float = Field(1.0, gt=0)   # upper bound on the paragraph-break gap, x median line-box height
    # A gap this far (x median line-box height) above the page's own within-paragraph line gap starts a new
    # region. Found in Phase 7: dense letters have ~0px between lines and ~25px between paragraphs, which the
    # old fixed 1.0 x line-box-height limit (42px) never split, fusing whole pages into one region.
    layout_para_margin: float = Field(0.35, gt=0)
    preload_models: bool = True

    # NLP: "latin" converts Devanagari digits (१२००) to Latin (1200); "keep" leaves them.
    normalize_digits: str = "latin"

    # Paths (relative paths are resolved against the project root)
    data_dir: str = "backend/data"
    frontend_dir: str = "frontend"

    # API
    max_upload_mb: int = Field(25, ge=1)
    cors_origins: str = "*"

    @property
    def data_path(self) -> Path:
        return _resolve(self.data_dir)

    @property
    def frontend_path(self) -> Path:
        return _resolve(self.frontend_dir)

    @property
    def rerank_lang_set(self) -> set[str]:
        return {x.strip() for x in self.rerank_query_langs.split(",") if x.strip()}

    @property
    def ocr_language_list(self) -> list[str]:
        return [x.strip() for x in self.ocr_langs.split(",") if x.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        return [x.strip() for x in self.cors_origins.split(",") if x.strip()]


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


@lru_cache
def get_settings() -> Settings:
    return Settings()


def resolve_device(requested: str | None = None) -> str:
    """Return "cuda" if requested and available, else "cpu" (with a warning)."""
    import torch

    requested = (requested or get_settings().device).lower()
    if requested.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("DEVICE=%s requested but CUDA is unavailable; falling back to cpu", requested)
        return "cpu"
    return "cuda" if requested.startswith("cuda") else "cpu"

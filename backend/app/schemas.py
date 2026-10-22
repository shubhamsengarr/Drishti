"""API contracts."""
from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    doc_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=1000)


class Source(BaseModel):
    page: int
    bbox: list[float]          # [x0, y0, x1, y1], normalized 0-1, origin top-left


class Passage(BaseModel):
    text: str
    page: int
    bbox: list[float]
    score: float | None        # rerank score (raw logit); in llm_verified mode it only orders and displays, it does not gate
    id: str | None = None      # "P1".. in llm_verified mode: the label the model saw
    cited: bool = False        # llm_verified: the model cited this passage and its evidence quote verified


class AskResponse(BaseModel):
    answer: str
    source: Source | None      # null when refused
    rerank_score: float | None
    retrieved_passages: list[Passage]
    refused: bool
    query_language: str        # hi | en | hinglish
    route: str
    # Phase 17 (llm_verified gate); all null/absent-equivalent under the threshold gate
    gate: str = "threshold"                     # threshold | llm_verified
    refusal_reason: str | None = None           # not_found | evidence_failed (quote/numbers/JSON) | low_ocr_quality | below_threshold | service_unavailable | unclear_text | evidence_irrelevant
    evidence_quote: str | None = None           # the verified verbatim quote behind the answer
    translation: str | None = None              # the English query retrieval also used
    timings_ms: dict | None = None
    # Groq failed (llm_verified gate only): "extractive" = the top passage's own text, nothing generated; "unavailable" = no answer
    fallback: str | None = None
    error_code: str | None = None


class PageInfo(BaseModel):
    page: int
    width: int
    height: int


class RegionInfo(BaseModel):
    id: str
    page: int
    type: str                  # heading | paragraph | table_row
    bbox: list[float]          # normalized 0-1


class DocumentSummary(BaseModel):
    doc_id: str
    filename: str | None = None
    page_count: int
    pages: list[PageInfo]
    stages: dict[str, str]
    entities: list[dict]
    regions_count: int
    regions: list[RegionInfo] = []     # layout regions, so the viewer can outline them

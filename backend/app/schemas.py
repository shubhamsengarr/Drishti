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
    score: float | None        # rerank score (raw logit)


class AskResponse(BaseModel):
    answer: str
    source: Source | None      # null when refused
    rerank_score: float | None
    retrieved_passages: list[Passage]
    refused: bool
    query_language: str        # hi | en | hinglish
    route: str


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

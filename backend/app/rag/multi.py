"""Multi-query retrieval for the llm_verified gate (Phase 17).

The user's question and its English translation are each searched with BM25 and dense retrieval; all result lists are fused with
Reciprocal Rank Fusion (each query keeps the usual dense/BM25 weights, so the two queries count equally); the fused candidates are
reranked against BOTH queries and each passage keeps the higher of its two scores. The reranker score is used here for ORDERING and
for DISPLAY only; whether the question can be answered is decided downstream (qa.py), not by a threshold on this score.
"""
from __future__ import annotations

from ..config import get_settings
from .index import DocIndex
from .rerank import rerank
from .retrieve import bm25_search, dense_search


def fuse_queries(idx: DocIndex, queries: list[dict], k: int | None = None) -> list[dict]:
    """RRF over (dense, BM25) x queries. -> hits [{chunk, score, rank, mode}] best first."""
    s = get_settings()
    k = k or s.rerank_top_n
    fused: dict[str, dict] = {}
    for q in queries:
        for hits, weight in ((dense_search(idx, q, s.retrieve_top_k), s.fusion_alpha), (bm25_search(idx, q, s.retrieve_top_k), 1 - s.fusion_alpha)):
            for h in hits:
                f = fused.setdefault(h["chunk"]["id"], {"chunk": h["chunk"], "score": 0.0})
                f["score"] += weight / (s.rrf_k + h["rank"])
    ordered = sorted(fused.values(), key=lambda f: -f["score"])
    return [{**f, "rank": r, "mode": "multi_hybrid"} for r, f in enumerate(ordered[:k], start=1)]


def retrieve_multi(idx: DocIndex, queries: list[dict], top_n: int | None = None) -> list[dict]:
    """Fuse, rerank against every query, keep each passage's best score. -> hits best first, each with rerank_score (the max) and
    scores_by_query (one score per query, in order)."""
    candidates = fuse_queries(idx, queries, top_n)
    if not candidates:
        return []
    per_query: dict[str, list[float]] = {h["chunk"]["id"]: [] for h in candidates}
    for q in queries:
        for h in rerank(q["normalized"], candidates, top_k=len(candidates)):
            per_query[h["chunk"]["id"]].append(h["rerank_score"])
    out = []
    for h in candidates:
        scores = per_query[h["chunk"]["id"]]
        out.append({**h, "rerank_score": max(scores), "scores_by_query": scores, "fused_rank": h["rank"]})
    out.sort(key=lambda h: -h["rerank_score"])
    for i, h in enumerate(out, start=1):
        h["rank"] = i
    return out

"""Retrieval modes, exposed separately so the Phase 6 eval can ablate them:

    bm25_search      keyword only
    dense_search     e5 embeddings only
    hybrid_search    dense + BM25 fused with Reciprocal Rank Fusion
    hybrid_rerank    hybrid candidates reordered by the cross-encoder   (see retrieve())

Every search takes a *prepared query* (prepare_query) and returns hits:
    {"chunk": <chunk dict>, "score": float, "rank": int (1-based), "mode": str, ...}

RRF: score(chunk) = alpha / (rrf_k + rank_dense) + (1 - alpha) / (rrf_k + rank_bm25), a retriever
that does not return the chunk contributes 0. alpha = FUSION_ALPHA (.env), rrf_k = RRF_K.
BM25 chunks with a zero score (no query term in common) are not ranked at all.
"""
from __future__ import annotations

import numpy as np

from ..config import get_settings
from ..nlp.normalize_query import normalize_query
from .embed import embed_queries
from .index import DocIndex, dense_scores_all
from .rerank import rerank
from .tokenize import tokenize

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


def prepare_query(question: str) -> dict:
    """Phase 2 normalization + the list of query strings to search with."""
    q = normalize_query(question)
    variants = [q["normalized"]]
    if get_settings().query_variants == "both" and q["original"].strip() != q["normalized"]:
        variants.append(q["original"].strip())
    return {**q, "variants": variants}


def _hits(idx: DocIndex, order: list[int], scores: np.ndarray | list[float], mode: str,
          k: int) -> list[dict]:
    return [{"chunk": idx.chunks[i], "score": float(scores[i]), "rank": r, "mode": mode}
            for r, i in enumerate(order[:k], start=1)]


def bm25_search(idx: DocIndex, query: dict, k: int | None = None) -> list[dict]:
    k = k or get_settings().retrieve_top_k
    tokens = [t for v in query["variants"] for t in tokenize(v)]
    if not tokens:
        return []
    scores = idx.bm25.get_scores(tokens)
    order = [int(i) for i in np.argsort(-scores) if scores[i] > 0]
    return _hits(idx, order, scores, "bm25", k)


def dense_search(idx: DocIndex, query: dict, k: int | None = None) -> list[dict]:
    k = k or get_settings().retrieve_top_k
    sims = dense_scores_all(idx, embed_queries(query["variants"])).max(axis=0)  # best variant
    order = [int(i) for i in np.argsort(-sims)]
    return _hits(idx, order, sims, "dense", k)


def hybrid_search(idx: DocIndex, query: dict, k: int | None = None,
                  alpha: float | None = None) -> list[dict]:
    s = get_settings()
    k = k or s.rerank_top_n
    alpha = s.fusion_alpha if alpha is None else alpha
    dense = dense_search(idx, query, s.retrieve_top_k)
    bm25 = bm25_search(idx, query, s.retrieve_top_k)
    fused: dict[str, dict] = {}
    for hits, weight, tag in ((dense, alpha, "dense"), (bm25, 1 - alpha, "bm25")):
        for h in hits:
            f = fused.setdefault(h["chunk"]["id"], {"chunk": h["chunk"], "score": 0.0,
                                                    "dense_rank": None, "bm25_rank": None})
            f["score"] += weight / (s.rrf_k + h["rank"])
            f[f"{tag}_rank"] = h["rank"]
    ordered = sorted(fused.values(), key=lambda f: -f["score"])
    return [{**f, "rank": r, "mode": "hybrid"} for r, f in enumerate(ordered[:k], start=1)]


def retrieve(idx: DocIndex, question: str, mode: str = "hybrid_rerank",
             k: int | None = None, query: dict | None = None,
             force_rerank: bool = False, rerank_model: str | None = None) -> list[dict]:
    """Single entry point used by /ask and by the eval script.

    hybrid_rerank only applies the cross-encoder when the query language is in
    RERANK_QUERY_LANGS (default: en). Otherwise the hybrid order is returned with
    reranked=False and rerank_score=None. force_rerank=True ignores the gate and rerank_model
    overrides RERANK_MODEL for this call (both are for the Phase 6 ablations).
    """
    s = get_settings()
    q = query or prepare_query(question)
    if mode == "bm25":
        return bm25_search(idx, q, k)
    if mode == "dense":
        return dense_search(idx, q, k)
    if mode == "hybrid":
        return hybrid_search(idx, q, k)
    if mode == "hybrid_rerank":
        candidates = hybrid_search(idx, q, s.rerank_top_n)
        k = k or s.final_top_k
        if force_rerank or q["query_language"] in s.rerank_lang_set:
            return rerank(q["normalized"], candidates, k, model=rerank_model)
        return [{**h, "mode": "hybrid_rerank", "reranked": False, "rerank_score": None,
                 "rerank_skipped": f"query_language={q['query_language']}"} for h in candidates[:k]]
    raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")

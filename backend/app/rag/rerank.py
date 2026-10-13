"""Cross-encoder reranking. Model name comes from RERANK_MODEL so it can be swapped
(e.g. a multilingual reranker as a Phase 6 ablation) without code changes.

`rerank_score` is the raw logit (unbounded, higher = more relevant); `rerank_prob` is its
sigmoid. The refusal threshold (Phase 4) is calibrated on the raw logit.

NOTE: cross-encoder/ms-marco-MiniLM-L-6-v2 was trained on English MS MARCO. Its scores on
Devanagari passages are weaker and less calibrated than on English.
"""
from __future__ import annotations

import logging
import math
import threading

from .. import registry
from ..config import get_settings, resolve_device

logger = logging.getLogger(__name__)

_model = None
_loaded_name = None
_lock = threading.Lock()


def get_reranker():
    global _model, _loaded_name
    name = get_settings().rerank_model
    if _model is None or _loaded_name != name:
        with _lock:
            if _model is None or _loaded_name != name:
                import torch
                from sentence_transformers import CrossEncoder

                device = resolve_device()
                logger.info("Loading reranker %s on %s ...", name, device)
                _model = CrossEncoder(name, device=device, activation_fn=torch.nn.Identity())
                _loaded_name = name
                registry.MODELS_LOADED["reranker"] = True
                logger.info("Reranker ready")
    return _model


def rerank(query: str, hits: list[dict], top_k: int | None = None) -> list[dict]:
    """Score (query, chunk text) pairs and return hits reordered best-first, top_k of them.

    Each returned hit is a copy with rerank_score / rerank_prob, `score` = rerank_score,
    `rank` = new rank, and the pre-rerank position kept as `fused_rank`.
    """
    top_k = top_k or get_settings().final_top_k
    if not hits:
        return []
    scores = get_reranker().predict([(query, h["chunk"]["text"]) for h in hits],
                                    batch_size=32, show_progress_bar=False)
    out = []
    for h, s in zip(hits, scores):
        s = float(s)
        out.append({**h, "fused_rank": h["rank"], "fused_score": h["score"],
                    "reranked": True, "rerank_score": s, "rerank_prob": 1 / (1 + math.exp(-s)), "score": s,
                    "mode": "hybrid_rerank"})
    out.sort(key=lambda h: -h["rerank_score"])
    for i, h in enumerate(out, start=1):
        h["rank"] = i
    return out[:top_k]

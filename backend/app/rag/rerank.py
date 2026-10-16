"""Cross-encoder reranking. The model name comes from RERANK_MODEL so it can be swapped, and
several rerankers can be loaded side by side (per-name cache) for the Phase 6 ablation:
`rerank(..., model="cross-encoder/ms-marco-MiniLM-L-6-v2")`.

Default: BAAI/bge-reranker-v2-m3 (multilingual, loaded in fp16 on GPU).

`rerank_score` is the raw logit (unbounded, higher = more relevant); `rerank_prob` is its
sigmoid. Raw logits from different models are NOT comparable - each model has its own scale, so
REFUSAL_THRESHOLD is only valid for the model it was calibrated with.

The English-only cross-encoder/ms-marco-MiniLM-L-6-v2 scores every Devanagari passage high
regardless of the query; if you use it, restrict it with RERANK_QUERY_LANGS=en.
"""
from __future__ import annotations

import logging
import math
import threading

from .. import registry
from ..config import get_settings, resolve_device

logger = logging.getLogger(__name__)

_models: dict[str, object] = {}
_lock = threading.Lock()


def get_reranker(name: str | None = None):
    """Load (once per model name) and return a CrossEncoder."""
    name = name or get_settings().rerank_model
    if name not in _models:
        with _lock:
            if name not in _models:
                import torch
                from sentence_transformers import CrossEncoder

                device = resolve_device()
                kwargs = {"model_kwargs": {"torch_dtype": torch.float16}} if device == "cuda" else {}
                logger.info("Loading reranker %s on %s ...", name, device)
                _models[name] = CrossEncoder(name, device=device, activation_fn=torch.nn.Identity(),
                                             max_length=512, **kwargs)
                registry.MODELS_LOADED["reranker"] = True
                registry.LOADED_NAMES["reranker"].append(name)
                logger.info("Reranker ready: %s", name)
    return _models[name]


def passage_text(chunk: dict) -> str:
    """What the cross-encoder reads for one passage. With RERANK_DOC_CONTEXT the document's first line comes first, so a question
    that never names its topic ("mujhe kbse jana h" about an internship notice) can still be matched (Phase 14)."""
    if get_settings().rerank_doc_context and chunk.get("doc_id"):
        from .index import document_context

        ctx = document_context(chunk["doc_id"])
        if ctx and not chunk["text"].startswith(ctx):
            return ctx + chr(10) + chunk["text"]
    return chunk["text"]


def rerank(query: str, hits: list[dict], top_k: int | None = None,
           model: str | None = None) -> list[dict]:
    """Score (query, chunk text) pairs and return hits reordered best-first, top_k of them.

    Each returned hit is a copy with rerank_score / rerank_prob / rerank_model, `score` =
    rerank_score, `rank` = new rank, and the pre-rerank position kept as `fused_rank`.
    """
    top_k = top_k or get_settings().final_top_k
    if not hits:
        return []
    name = model or get_settings().rerank_model
    scores = get_reranker(name).predict([(query, passage_text(h["chunk"])) for h in hits],
                                        batch_size=16, show_progress_bar=False)
    out = []
    for h, s in zip(hits, scores):
        s = float(s)
        out.append({**h, "fused_rank": h["rank"], "fused_score": h["score"], "reranked": True,
                    "rerank_score": s, "rerank_prob": 1 / (1 + math.exp(-s)), "score": s,
                    "rerank_model": name, "mode": "hybrid_rerank"})
    out.sort(key=lambda h: -h["rerank_score"])
    for i, h in enumerate(out, start=1):
        h["rank"] = i
    return out[:top_k]

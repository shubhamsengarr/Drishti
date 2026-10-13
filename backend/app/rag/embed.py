"""multilingual-e5-small embeddings: "query: " / "passage: " prefixes, L2-normalized, fp16 on GPU."""
from __future__ import annotations

import logging
import os
import threading

import numpy as np

from .. import registry
from ..config import get_settings, resolve_device

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows has no symlinks by default

logger = logging.getLogger(__name__)

QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

_model = None
_lock = threading.Lock()


def get_embedder():
    """Load the sentence-transformers model once (thread-safe)."""
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer

                name, device = get_settings().embed_model, resolve_device()
                logger.info("Loading embedder %s on %s ...", name, device)
                model = SentenceTransformer(name, device=device)
                if device == "cuda":
                    model.half()
                _model = model
                registry.MODELS_LOADED["embedder"] = True
                logger.info("Embedder ready (dim=%d, fp16=%s)",
                            model.get_embedding_dimension(), device == "cuda")
    return _model


def embedding_dim() -> int:
    return get_embedder().get_embedding_dimension()


def _encode(texts: list[str], prefix: str) -> np.ndarray:
    if not texts:
        return np.zeros((0, embedding_dim()), dtype="float32")
    vecs = get_embedder().encode([prefix + t for t in texts], batch_size=32,
                                 normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False)
    return np.ascontiguousarray(vecs, dtype="float32")  # fp16 model -> fp32 for FAISS


def embed_passages(texts: list[str]) -> np.ndarray:
    return _encode(texts, PASSAGE_PREFIX)


def embed_queries(texts: list[str]) -> np.ndarray:
    return _encode(texts, QUERY_PREFIX)

"""Per-document index: FAISS (dense, inner product on L2-normalized vectors = cosine) + BM25.

Persisted under backend/data/docs/<doc_id>/index/ :
  chunks.json   the chunks
  dense.faiss   IndexFlatIP
  bm25.pkl      pickled BM25Okapi + its tokenized corpus (local trusted file; do not load
                pickles from untrusted sources)
  meta.json     model names / counts, to detect a stale index
"""
from __future__ import annotations

import json
import logging
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from ..config import get_settings
from ..store.documents import doc_dir, load_regions
from .chunking import build_chunks
from .embed import embed_passages, embedding_dim
from .tokenize import tokenize

logger = logging.getLogger(__name__)

_CACHE: dict[str, "DocIndex"] = {}


@dataclass
class DocIndex:
    doc_id: str
    chunks: list[dict]
    faiss_index: faiss.Index
    bm25: BM25Okapi
    corpus_tokens: list[list[str]]

    def chunk_by_id(self, chunk_id: str) -> dict:
        return next(c for c in self.chunks if c["id"] == chunk_id)


def index_dir(doc_id: str) -> Path:
    return doc_dir(doc_id) / "index"


def build_index(doc_id: str, payload: dict | None = None, persist: bool = True) -> DocIndex:
    """Chunk -> embed -> FAISS + BM25. `payload` defaults to the document's saved regions.json."""
    t0 = time.perf_counter()
    payload = payload or load_regions(doc_id)
    payload = {**payload, "doc_id": doc_id}
    chunks = build_chunks(payload)
    if not chunks:
        raise ValueError(f"document {doc_id} produced no chunks")

    vecs = embed_passages([c["text"] for c in chunks])
    faiss_index = faiss.IndexFlatIP(vecs.shape[1])
    faiss_index.add(vecs)

    corpus = [tokenize(c["text"]) for c in chunks]
    bm25 = BM25Okapi([t or ["<empty>"] for t in corpus])

    idx = DocIndex(doc_id, chunks, faiss_index, bm25, corpus)
    _CACHE[doc_id] = idx
    if persist:
        _save(idx)
    logger.info("Indexed %s: %d chunk(s) in %.2fs", doc_id, len(chunks), time.perf_counter() - t0)
    return idx


def _save(idx: DocIndex) -> None:
    d = index_dir(idx.doc_id)
    d.mkdir(parents=True, exist_ok=True)
    (d / "chunks.json").write_text(json.dumps(idx.chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    faiss.write_index(idx.faiss_index, str(d / "dense.faiss"))
    with open(d / "bm25.pkl", "wb") as f:
        pickle.dump({"bm25": idx.bm25, "corpus_tokens": idx.corpus_tokens}, f)
    s = get_settings()
    (d / "meta.json").write_text(json.dumps({
        "embed_model": s.embed_model, "dim": embedding_dim(), "n_chunks": len(idx.chunks),
    }, indent=2), encoding="utf-8")


def load_index(doc_id: str) -> DocIndex:
    """Load a persisted index (cached in-process)."""
    if doc_id in _CACHE:
        return _CACHE[doc_id]
    d = index_dir(doc_id)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if meta["embed_model"] != get_settings().embed_model:
        raise RuntimeError(f"index for {doc_id} was built with {meta['embed_model']}; rebuild it")
    chunks = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
    faiss_index = faiss.read_index(str(d / "dense.faiss"))
    with open(d / "bm25.pkl", "rb") as f:
        blob = pickle.load(f)
    idx = DocIndex(doc_id, chunks, faiss_index, blob["bm25"], blob["corpus_tokens"])
    _CACHE[doc_id] = idx
    return idx


def get_index(doc_id: str) -> DocIndex:
    return _CACHE.get(doc_id) or load_index(doc_id)


_CONTEXT: dict[str, str] = {}
CONTEXT_CHARS = 100


def document_context(doc_id: str) -> str:
    """One line that says what the document is about, derived from the document itself: the first line of its first chunk (a
    title, letterhead or heading in reading order), at most CONTEXT_CHARS characters. Used by the reranker (Phase 14)."""
    if doc_id not in _CONTEXT:
        chunks = get_index(doc_id).chunks
        first = chunks[0]["text"].split(chr(10))[0].strip() if chunks else ""
        if len(first) > CONTEXT_CHARS:
            first = first[:CONTEXT_CHARS].rsplit(" ", 1)[0]
        _CONTEXT[doc_id] = first
    return _CONTEXT[doc_id]


def dense_scores_all(idx: DocIndex, query_vecs: np.ndarray) -> np.ndarray:
    """Cosine score of every chunk for each query vector -> (n_queries, n_chunks), chunk order."""
    n = idx.faiss_index.ntotal
    sims, ids = idx.faiss_index.search(query_vecs, n)
    out = np.full((len(query_vecs), n), -1.0, dtype="float32")
    for q in range(len(query_vecs)):
        out[q, ids[q]] = sims[q]
    return out

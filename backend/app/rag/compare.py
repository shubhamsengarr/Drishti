"""Side-by-side retrieval comparison (BM25 | dense | hybrid | hybrid+rerank), markdown output.

    python -m backend.app.rag.compare <doc_id> "query one" "query two" ... [--k 3]

The same layout is what the Phase 6 eval will report per query.
"""
from __future__ import annotations

import argparse
import sys

from .index import get_index
from .retrieve import MODES, prepare_query, retrieve

MSMARCO = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # English-only baseline for comparison

HEADERS = {"bm25": "BM25-only", "dense": "Dense-only", "hybrid": "Hybrid (RRF)",
           "hybrid_rerank": "Hybrid + rerank", "msmarco": "ms-marco (forced)*"}


def _cell(hit: dict | None) -> str:
    if hit is None:
        return "-"
    c = hit["chunk"]
    return f"{c['id'].rsplit('_', 1)[1]} {'+'.join(r.split('_')[-1] for r in c['source_region_ids'][-1:])} · {hit['score']:.3f}"


def compare(doc_id: str, queries: list[str], k: int = 3) -> str:
    idx = get_index(doc_id)
    lines: list[str] = []
    seen: dict[str, str] = {}
    for question in queries:
        q = prepare_query(question)
        lines += [f"#### `{question}` — {q['query_language']} → `{q['normalized']}`", ""]
        results = {m: retrieve(idx, question, m, k, query=q) for m in MODES}
        gated = not results["hybrid_rerank"][0].get("reranked", True) if results["hybrid_rerank"] else False
        results["msmarco"] = retrieve(idx, question, "hybrid_rerank", k, query=q, force_rerank=True,
                                      rerank_model=MSMARCO)
        if gated:  # show what the gate skipped: hybrid order, no rerank score
            results["hybrid_rerank"] = [{**h, "score": float("nan")} for h in results["hybrid_rerank"]]
        cols = list(results)
        lines.append("| rank | " + " | ".join(HEADERS[m] for m in cols) + " |")
        lines.append("|---|" + "---|" * len(cols))
        for r in range(k):
            row = [_cell(results[m][r] if r < len(results[m]) else None) for m in cols]
            lines.append(f"| {r + 1} | " + " | ".join(row) + " |")
        lines.append("")
        for hits in results.values():
            for h in hits:
                seen[h["chunk"]["id"].rsplit("_", 1)[1]] = h["chunk"]["text"].replace("\n", " ")
    lines.append("`nan` in Hybrid + rerank = reranker skipped by the language gate (RERANK_QUERY_LANGS, off by default); "
                 "order shown is the hybrid order. *English-only MS-MARCO cross-encoder, forced on every query "
                 "for comparison with the default reranker (RERANK_MODEL).")
    lines.append("")
    lines.append("Chunk key (cell = `chunk region · score`; BM25 = Okapi score, dense = cosine, "
                 "hybrid = RRF score, rerank = cross-encoder logit):")
    lines.append("")
    for cid, text in sorted(seen.items()):
        lines.append(f"- `{cid}` {text[:110]}{'…' if len(text) > 110 else ''}")
    return "\n".join(lines)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("doc_id")
    ap.add_argument("queries", nargs="+")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    print(compare(a.doc_id, a.queries, a.k))

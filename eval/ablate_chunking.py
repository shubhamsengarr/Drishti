"""Retrieval-only ablation of the Phase 7 chunking changes, on the REAL pipeline (no LLM calls, no thresholds fitted).

    python -m eval.ablate_chunking            # writes eval/results/ablation_phase7.json

Variants, each re-processing every evaluation document (EasyOCR -> NLP -> chunking -> e5 + BM25):
  old layout                   fixed paragraph-break limit (layout_para_margin=100 reproduces it exactly)
  adaptive paragraph breaks    the layout fix

Two further ideas were implemented, measured here, and REMOVED because they changed nothing that mattered (their
numbers are kept in ablation_phase7_windows_run.json and in the "short-line blocks" row of ablation_phase7.json):
  * 2- and 3-sentence overlapping windows with line-accurate boxes: after the layout fix paragraphs are 230-430
    characters with 2-3 sentences (EasyOCR often drops the sentence punctuation), so they never triggered;
  * merging runs of consecutive short lines (a letter's Date / Ref / To / Subject / Dear block) into one chunk: it did not
    change the score of the target question ("candidate name?" stays around -7).

For every variant: recall@1/3/5 and MRR per retrieval mode and document family, chunk counts and sizes, and two
refusal-side indicators at the DEPLOYED reranker threshold: how many answerable questions would be refused, and how
many unanswerable ones would be answered. The question set and gold labels are identical across variants.
"""
from __future__ import annotations

import json
import statistics
import sys
import time

from eval import metrics as M
from eval.build_testset import ROOT, doc_path, load_questions

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")
VARIANTS = {
    "old layout": {"layout_para_margin": 100.0},
    "adaptive paragraph breaks": {"layout_para_margin": 0.35},
}


def run(out=ROOT / "results" / "ablation_phase7.json") -> dict:
    from backend.app.config import get_settings
    from backend.app.pipeline import process_document
    from backend.app.rag.index import get_index
    from backend.app.rag.retrieve import prepare_query, retrieve

    s = get_settings()
    saved = {k: getattr(s, k) for k in ("layout_para_margin",)}
    questions = load_questions()
    docs = sorted({q["doc"] for q in questions})
    deployed = s.refusal_threshold
    result = {"deployed_threshold": deployed, "variants": {}}
    try:
        for vi, (name, cfg) in enumerate(VARIANTS.items()):
            for k, v in cfg.items():
                setattr(s, k, v)
            t0 = time.perf_counter()
            chunk_stats = {}
            for d in docs:
                payload = process_document(doc_path(d), doc_id=f"abl{vi}_{d}")
                idx = get_index(f"abl{vi}_{d}")
                lens = sorted(len(c["text"]) for c in idx.chunks)
                chunk_stats[d] = {"regions": len(payload["regions"]), "chunks": len(idx.chunks),
                                  "median_chars": lens[len(lens) // 2], "max_chars": lens[-1]}
            ranks, tranks = {}, {}             # (family, mode) -> [rank]
            tops = {"answerable": [], "unanswerable": []}
            by_fam_tops = {}
            for q in questions:
                idx = get_index(f"abl{vi}_{q['doc']}")
                pq = prepare_query(q["question"])
                for mode in MODES:
                    hits = retrieve(idx, q["question"], mode, 5, query=pq)
                    if q["answerable"]:
                        ranks.setdefault((q["family"], mode), []).append(M.first_hit_rank(hits, q["gold"]))
                        tranks.setdefault((q["family"], mode), []).append(M.first_text_rank(hits, q["answer_keys"]))
                    if mode == "hybrid_rerank":
                        top = hits[0]["score"] if hits else float("-inf")
                        by_fam_tops.setdefault((q["family"], q["answerable"]), []).append(top)
            fam = {}
            for family in sorted({q["family"] for q in questions}):
                fam[family] = {}
                for mode in MODES:
                    r = ranks[(family, mode)]
                    t = tranks[(family, mode)]
                    fam[family][mode] = {"n": len(r), "recall@1": M.recall_at(r, 1), "recall@3": M.recall_at(r, 3),
                                         "recall@5": M.recall_at(r, 5), "mrr": M.mrr(r),
                                         "text_recall@1": M.recall_at(t, 1), "text_recall@5": M.recall_at(t, 5), "text_mrr": M.mrr(t)}
                ans = by_fam_tops[(family, True)]
                un = by_fam_tops.get((family, False), [])
                fam[family]["refusal_at_deployed"] = {
                    "answerable_refused": sum(1 for t in ans if t < deployed), "answerable": len(ans),
                    "unanswerable_answered": sum(1 for t in un if t >= deployed), "unanswerable": len(un),
                    "answerable_top_median": statistics.median(ans),
                    "unanswerable_top_max": max(un) if un else None}
            result["variants"][name] = {"config": cfg, "families": fam, "chunks": chunk_stats,
                                        "seconds": round(time.perf_counter() - t0, 1)}
            f = fam
            print(f"{name:28} " + " | ".join(
                f"{family}: box R@1 rr={f[family]['hybrid_rerank']['recall@1']:.3f} | text R@1 rr={f[family]['hybrid_rerank']['text_recall@1']:.3f} "
                f"R@5={f[family]['hybrid_rerank']['text_recall@5']:.3f} dense R@1={f[family]['dense']['text_recall@1']:.3f} refused@{deployed}: {f[family]['refusal_at_deployed']['answerable_refused']}"
                f"/{f[family]['refusal_at_deployed']['answerable']} leaked: {f[family]['refusal_at_deployed']['unanswerable_answered']}"
                for family in f), flush=True)
    finally:
        for k, v in saved.items():
            setattr(s, k, v)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    run()
    print("wrote eval/results/ablation_phase7.json")

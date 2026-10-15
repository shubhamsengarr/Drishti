"""Phase 12: choose a reranker's refusal threshold on the CALIBRATION documents only (eval/documents_calib.py).

    python -m eval.calibrate_threshold --ft backend/data/models/bge-reranker-v2-m3-drishti

Same pipeline as everything else (render -> OCR -> layout -> chunk -> hybrid retrieval -> rerank); for every calibration question the
decision score is the top rerank score, as in /ask. The operating point follows the Phase 6 methodology, not the raw optimum:

  1. sweep thresholds, take the refusal-F1 optimum;
  2. add a safety margin above the highest-scoring unanswerable question. Phase 6 shipped -3.5 when its worst unanswerable scored
     -4.30 and its median answerable question 1.34: a margin of 0.80, i.e. 14.2% of the gap between the two. Logit scales differ
     between models, so the margin is carried over as that FRACTION of each model's own gap;
  3. the operating point is the larger of the two (never below the optimum).

The same rule is applied to the pretrained model as a check of the method (it should land near the -3.5 that ships).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from eval import documents as D
from eval import documents_calib as C
from eval import metrics as M

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "eval" / "calibset" / "docs"
OUT = ROOT / "eval" / "results" / "phase12_calibration.json"
PRETRAINED = "BAAI/bge-reranker-v2-m3"
PHASE6 = {"shipped": -3.5, "unanswerable_max": -4.3046875, "answerable_median": 1.337890625}
MARGIN_FRACTION = (PHASE6["shipped"] - PHASE6["unanswerable_max"]) / (PHASE6["answerable_median"] - PHASE6["unanswerable_max"])
LANGS = ("en", "hi", "hinglish")


def questions():
    qs = []
    for f in C.CALIB_FACTS:
        for lang in LANGS:
            qs.append({"doc": f["doc"], "fact": f["fact"], "lang": lang, "question": f["q"][lang], "answerable": True, "keys": f["keys"]})
    for u in C.CALIB_UNANSWERABLE:
        for lang in LANGS:
            qs.append({"doc": u["doc"], "fact": u["uid"], "lang": lang, "question": u["q"][lang], "answerable": False, "keys": []})
    return qs


def operating_point(tops: list[float], unans: list[bool]) -> dict:
    best = M.best_threshold(tops, unans)
    u_max = max(t for t, u in zip(tops, unans) if u)
    a_med = statistics.median(t for t, u in zip(tops, unans) if not u)
    margin_thr = u_max + MARGIN_FRACTION * (a_med - u_max)
    thr = max(best["thr"], margin_thr)
    at = M.refusal_counts(tops, unans, thr)
    return {"optimum": round(best["thr"], 3), "f1_at_optimum": round(best["f1"], 3), "unanswerable_max": round(u_max, 3),
            "answerable_median": round(a_med, 3), "margin": round(margin_thr - u_max, 3), "operating_threshold": round(thr, 3),
            "at_operating": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in at.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", required=True)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    from backend.app.config import get_settings
    from backend.app.pipeline import process_document
    from backend.app.rag.index import get_index
    from backend.app.rag.rerank import rerank
    from backend.app.rag.retrieve import hybrid_search, prepare_query

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for doc in C.CALIB_DOCS:
        D.layout(doc)
        p = DOCS_DIR / f"{doc.id}.png"
        if not p.exists():
            D.render_pages(doc)[0].save(p)
        process_document(p, doc_id=f"calib_{doc.id}")
    qs = questions()
    s = get_settings()
    res = {"documents": [d.id for d in C.CALIB_DOCS], "questions": len(qs), "unanswerable": sum(not q["answerable"] for q in qs),
           "margin_fraction_from_phase6": round(MARGIN_FRACTION, 4), "models": {}}
    for name, model in (("pretrained", PRETRAINED), ("finetuned", a.ft)):
        tops = []
        for q in qs:
            pq = prepare_query(q["question"])
            cands = hybrid_search(get_index(f"calib_{q['doc']}"), pq, s.rerank_top_n)
            top = rerank(pq["normalized"], cands, top_k=1, model=model)
            tops.append(top[0]["rerank_score"] if top else M.NEG_INF)
        op = operating_point(tops, [not q["answerable"] for q in qs])
        res["models"][name] = op
        print(f"{name:10} optimum {op['optimum']:+.2f} (F1 {op['f1_at_optimum']:.3f}); worst unanswerable {op['unanswerable_max']:+.2f}; "
              f"answerable median {op['answerable_median']:+.2f}; margin {op['margin']:.2f} -> operating threshold {op['operating_threshold']:+.2f}; "
              f"at it: {op['at_operating']}", flush=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

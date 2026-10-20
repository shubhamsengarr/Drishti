"""Run the REAL pipeline over the labeled test set in four retrieval modes and measure it.

    python -m eval.run_eval                       # full run: process docs, retrieve, calibrate, call Groq
    python -m eval.run_eval --no-llm              # retrieval + refusal + support-based hallucination only
    python -m eval.run_eval --docs fee_notice --no-llm --out some/dir     # a subset

Nothing is mocked: every document goes through backend.app.pipeline.process_document (EasyOCR on GPU ->
NLP cleanup -> chunking -> e5 embeddings + BM25), and every question through backend.app.rag.retrieve
(bm25 | dense | hybrid | hybrid_rerank) and, unless --no-llm, the real Groq model with the same prompt the API uses.

METRICS (all on the labeled set built by eval.build_testset)
  recall@1/3/5, MRR   answerable questions only. Hit = a retrieved chunk overlaps the gold region (eval/metrics.py).
  refusal             each mode refuses when its TOP score is below a threshold. Every mode gets its own threshold,
                      calibrated on this labeled set to maximize refusal F1 (positive class = unanswerable), so no mode
                      is handicapped by a threshold meant for a different score scale. Leave-one-document-out CV
                      estimates how well a threshold transfers to an unseen document.
  hallucination       an answer was produced (not refused) WITHOUT a valid supporting passage: the question is
                      unanswerable, or none of the passages shown to the LLM overlaps ANY gold region.
                      Reported per answer produced. The headline number is out-of-sample (leave-one-document-out
                      thresholds, LLM-free upper bound); the in-sample number (thresholds fit on the same
                      questions, incl. the LLM declining to answer) is kept next to it.
  faithfulness        NUMERIC GROUNDING of the generated answer: the fraction of the numbers in the answer that
                      also occur in the passages the LLM was given (mean over answers that contain numbers).
                      Chosen over an LLM judge because it is deterministic, free, reproducible, and language-
                      independent (a Hindi answer about an English notice shares no WORDS with it, but the numbers it
                      quotes must still come from it). An LLM judge would be the same model family as the generator
                      (self-grading bias), cost several hundred more rate-limited calls, and drift between runs.
                      Limit: it cannot catch a wrong non-numeric claim.
  answer accuracy     answerable questions answered correctly: the gold key facts appear in the answer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval import metrics as M
from eval.build_testset import (DOCS_DIR, ROOT, doc_path, load_docs_json, load_questions, pipeline_doc_id)

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")
K = 5
CACHE_PATH = ROOT / "cache" / "llm_cache.json"
DEFAULT_OUT = ROOT / "results"
NEG_INF = float("-inf")


# ------------------------------------------------------------------ documents (real pipeline)
def ensure_docs(doc_ids: list[str], reuse: bool) -> dict:
    from backend.app.pipeline import process_document
    from backend.app.rag.index import get_index, index_dir

    stats = {}
    for d in doc_ids:
        pid = pipeline_doc_id(d)
        t0 = time.perf_counter()
        if reuse and (index_dir(pid) / "meta.json").exists():
            action = "reused"
            idx = get_index(pid)
            n_regions = None
        else:
            payload = process_document(doc_path(d), doc_id=pid)      # OCR -> NLP -> chunk -> embed -> FAISS+BM25
            idx = get_index(pid)
            n_regions = len(payload["regions"])
            action = "processed"
        lens = sorted(len(c["text"]) for c in idx.chunks)
        stats[d] = {"action": action, "regions": n_regions, "chunks": len(idx.chunks),
                    "chunk_chars": {"min": lens[0], "median": lens[len(lens) // 2], "max": lens[-1]},
                    "seconds": round(time.perf_counter() - t0, 2)}
        print(f"  {d:18} {action:9} chunks={len(idx.chunks):3d} ({stats[d]['seconds']}s)", flush=True)
    return stats


# ------------------------------------------------------------------ retrieval
def retrieve_all(questions: list[dict], modes) -> dict:
    """-> {(qid, mode): {"hits": [...], "top": float, "rank": int|None}} using the real retrieval code."""
    from backend.app.rag.index import get_index
    from backend.app.rag.retrieve import prepare_query, retrieve

    out = {}
    prepared = {}
    for q in questions:
        idx = get_index(pipeline_doc_id(q["doc"]))
        pq = prepare_query(q["question"])
        prepared[q["id"]] = {"query_language": pq["query_language"], "normalized": pq["normalized"]}
        for mode in modes:
            hits = retrieve(idx, q["question"], mode, K, query=pq)
            out[(q["id"], mode)] = {
                "hits": hits,
                "top": hits[0]["score"] if hits else NEG_INF,
                "rank": M.first_hit_rank(hits, q["gold"]) if q["answerable"] else None,
                "text_rank": M.first_text_rank(hits, q["answer_keys"]) if q["answerable"] else None,
            }
    return out, prepared


def retrieval_metrics(questions, ret, mode) -> dict:
    ans = [q for q in questions if q["answerable"]]
    ranks = [ret[(q["id"], mode)]["rank"] for q in ans]
    tranks = [ret[(q["id"], mode)]["text_rank"] for q in ans]
    res = {"n": len(ans), "recall@1": M.recall_at(ranks, 1), "recall@3": M.recall_at(ranks, 3),
           "recall@5": M.recall_at(ranks, 5), "mrr": M.mrr(ranks),
           # box-independent: is the answer's key text in the retrieved chunk (see metrics.first_text_rank)
           "text_recall@1": M.recall_at(tranks, 1), "text_recall@5": M.recall_at(tranks, 5), "text_mrr": M.mrr(tranks)}
    by_lang = {}
    for lang in ("en", "hi", "hinglish"):
        r = [ret[(q["id"], mode)]["rank"] for q in ans if q["lang"] == lang]
        by_lang[lang] = {"n": len(r), "recall@5": M.recall_at(r, 5), "recall@1": M.recall_at(r, 1), "mrr": M.mrr(r)}
    res["by_language"] = by_lang
    return res


# ------------------------------------------------------------------ refusal calibration
def calibrate(questions, ret, mode) -> dict:
    scores = [ret[(q["id"], mode)]["top"] for q in questions]
    unans = [not q["answerable"] for q in questions]
    best = M.best_threshold(scores, unans)
    # leave-one-document-out: calibrate on the other documents, score the held-out one, pool the counts
    docs = sorted({q["doc"] for q in questions})
    tp = fp = fn = tn = 0
    fold_thr = {}
    for d in docs:
        tr = [(s, u) for s, u, q in zip(scores, unans, questions) if q["doc"] != d]
        te = [(s, u) for s, u, q in zip(scores, unans, questions) if q["doc"] == d]
        thr = M.best_threshold([s for s, _ in tr], [u for _, u in tr])["thr"]
        fold_thr[d] = thr
        c = M.refusal_counts([s for s, _ in te], [u for _, u in te], thr)
        tp, fp, fn, tn = tp + c["tp"], fp + c["fp"], fn + c["fn"], tn + c["tn"]
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    cv = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
          "accuracy": (tp + tn) / len(questions),
          "fold_thresholds": {d: round(t, 4) for d, t in fold_thr.items()}}
    # how separable are the scores at all? (the gap between the worst answerable top and best unanswerable top)
    ans_tops = sorted(s for s, u in zip(scores, unans) if not u)
    un_tops = sorted((s for s, u in zip(scores, unans) if u and s != NEG_INF), reverse=False)
    separation = {"answerable_min": ans_tops[0] if ans_tops else None, "answerable_median": statistics.median(ans_tops) if ans_tops else None,
                  "unanswerable_max": un_tops[-1] if un_tops else None,
                  "unanswerable_without_any_hit": sum(1 for s, u in zip(scores, unans) if u and s == NEG_INF)}
    return {"best": best, "cv": cv, "separation": separation, "sweep": M.sweep(scores, unans), "fold_thr": fold_thr}


def cv_end_to_end(questions, ret, mode, fold_thr) -> dict:
    """Out-of-sample version of the support-based numbers: every question is answered/refused with the threshold
    calibrated on the OTHER documents (leave-one-document-out), so nothing is tuned on the question it judges.
    LLM-free: it cannot model the LLM declining to answer, so it is an upper bound on hallucination."""
    answered = halluc = un_answered = un_total = ans_refused = ans_total = 0
    for q in questions:
        used = build_context(ret[(q["id"], mode)], fold_thr[q["doc"]])
        if q["answerable"]:
            ans_total += 1
            ans_refused += not used
        else:
            un_total += 1
            un_answered += bool(used)
        if used:
            answered += 1
            halluc += not (q["answerable"] and any(M.chunk_hits_any(h["chunk"], q["gold"]) for h in used))
    return {"answered": answered, "hallucinated_answers": halluc,
            "hallucination_rate": halluc / answered if answered else 0.0,
            "false_answer_rate": un_answered / un_total if un_total else 0.0,
            "false_refusal_rate": ans_refused / ans_total if ans_total else 0.0}


# ------------------------------------------------------------------ RRF fusion weight (retrieval only)
def alpha_sweep(questions, alphas=(0.0, 0.25, 0.5, 0.75, 1.0)) -> dict:
    """Recall/MRR of the hybrid fusion as the dense weight alpha varies (0 = BM25 order, 1 = dense order)."""
    from backend.app.rag.index import get_index
    from backend.app.rag.retrieve import hybrid_search, prepare_query

    ans = [q for q in questions if q["answerable"]]
    out = {}
    for a in alphas:
        ranks = []
        for q in ans:
            hits = hybrid_search(get_index(pipeline_doc_id(q["doc"])), prepare_query(q["question"]), K, alpha=a)
            ranks.append(M.first_hit_rank(hits, q["gold"]))
        out[str(a)] = {"recall@1": M.recall_at(ranks, 1), "recall@5": M.recall_at(ranks, 5), "mrr": M.mrr(ranks)}
    return out


# ------------------------------------------------------------------ generation (real Groq, cached)
_cache_lock = threading.Lock()


def load_cache() -> dict:
    return json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}


def save_cache(cache: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=0, sort_keys=True), encoding="utf-8")


def cache_key(model: str, messages: list[dict]) -> str:
    return hashlib.sha1(json.dumps([model, messages], ensure_ascii=False).encode("utf-8")).hexdigest()


def generate_cached(messages: list[dict], cache: dict, allow_calls: bool = True) -> dict:
    """-> {"answer": str} or {"error": code}. Network only on a cache miss."""
    from backend.app.config import get_settings
    from backend.app.llm import groq_client
    from backend.app.llm.prompts import normalize_citations

    model = get_settings().groq_model
    key = cache_key(model, messages)
    with _cache_lock:
        if key in cache:
            return {"answer": cache[key]["answer"], "cached": True}
    if not allow_calls:
        return {"error": "not_cached"}
    code = "unknown"
    for attempt in range(8):
        res = groq_client.generate(messages)
        if res.ok:
            entry = {"answer": normalize_citations(res.text), "model": model}
            with _cache_lock:
                cache[key] = entry
                save_cache(cache)
            return {"answer": entry["answer"], "cached": False}
        code = res.error_code
        if code in ("rate_limited", "timeout", "unavailable"):
            time.sleep(min(60, 6 * 2 ** attempt))      # polite backoff; the cache makes a rerun resume where it stopped
            continue
        break
    return {"error": code}


def build_context(ret_entry, thr) -> list[dict]:
    """Same policy as /ask: keep the retrieved passages that clear the mode's threshold, in rank order."""
    return [h for h in ret_entry["hits"] if h["score"] >= thr]


def end_to_end(questions, ret, prepared, mode, thr, use_llm, cache, workers) -> tuple[dict, list[dict]]:
    from backend.app.llm.prompts import build_messages, is_not_found_answer

    rows, jobs = [], {}
    for q in questions:
        used = build_context(ret[(q["id"], mode)], thr)
        row = {"id": q["id"], "mode": mode, "doc": q["doc"], "lang": q["lang"], "answerable": q["answerable"],
               "kind": q["kind"], "top_score": None if ret[(q["id"], mode)]["top"] == NEG_INF else ret[(q["id"], mode)]["top"],
               "gold_rank": ret[(q["id"], mode)]["rank"], "text_rank": ret[(q["id"], mode)]["text_rank"],
               "n_context": len(used)}
        if not used:
            row["decision"] = "refused_threshold"
        else:
            row["decision"] = "answered"
            row["supported"] = bool(q["answerable"] and any(M.chunk_hits_any(h["chunk"], q["gold"]) for h in used))
            row["context_chunks"] = [h["chunk"]["id"] for h in used]
            row["_context"] = "\n".join(h["chunk"]["text"] for h in used)
            row["_messages"] = build_messages(q["question"], [{"text": h["chunk"]["text"], "page": h["chunk"]["page"]} for h in used],
                                              prepared[q["id"]]["query_language"])
            jobs[row["id"]] = row
        rows.append(row)

    if use_llm and jobs:
        todo = list(jobs.values())
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for n, (row, out) in enumerate(zip(todo, pool.map(lambda r: generate_cached(r["_messages"], cache), todo)), 1):
                row.update({k: v for k, v in out.items() if k != "cached"})
                if n % 20 == 0 or n == len(todo):
                    print(f"      [{mode}] LLM {n}/{len(todo)}", flush=True)
    elif jobs:   # --no-llm: use cached answers where they exist, otherwise leave the answer text unknown
        for row in jobs.values():
            out = generate_cached(row["_messages"], cache, allow_calls=False)
            row.update({k: v for k, v in out.items() if k != "cached"})

    qmap = {q["id"]: q for q in questions}
    for row in rows:
        if row["decision"] != "answered":
            continue
        q = qmap[row["id"]]
        if "answer" in row:
            if is_not_found_answer(row["answer"]):
                row["decision"] = "refused_llm"
                row["supported"] = None
            else:
                row["correct"] = bool(q["answerable"] and M.answer_has_keys(row["answer"], q["answer_keys"]))
                row["grounding"] = M.numeric_grounding(row["answer"], row["_context"])
        elif row.get("error") not in (None, "not_cached"):
            row["decision"] = "error"           # a real LLM failure (not just "no cached answer in --no-llm mode")
    for row in rows:
        row.pop("_messages", None)
        row.pop("_context", None)

    answered = [r for r in rows if r["decision"] == "answered"]
    unsupported = [r for r in answered if not r["supported"]]
    ans_q = [r for r in rows if r["answerable"]]
    un_q = [r for r in rows if not r["answerable"]]
    grounded = [r["grounding"] for r in answered if r.get("grounding") is not None]
    have_text = [r for r in answered if "answer" in r]
    res = {
        "threshold": thr,
        "questions": len(rows), "answered": len(answered),
        "refused": sum(1 for r in rows if r["decision"] in ("refused_threshold", "refused_llm")),
        "refused_by_threshold": sum(1 for r in rows if r["decision"] == "refused_threshold"),
        "refused_by_llm": sum(1 for r in rows if r["decision"] == "refused_llm"),
        "llm_errors": sum(1 for r in rows if r["decision"] == "error"),
        "hallucinated_answers": len(unsupported),
        "hallucination_rate": len(unsupported) / len(answered) if answered else 0.0,
        "hallucination_rate_all_questions": len(unsupported) / len(rows) if rows else 0.0,
        "unanswerable_answered": sum(1 for r in un_q if r["decision"] == "answered"),
        "false_answer_rate": (sum(1 for r in un_q if r["decision"] == "answered") / len(un_q)) if un_q else 0.0,
        "answerable_refused": sum(1 for r in ans_q if r["decision"] in ("refused_threshold", "refused_llm")),
        "false_refusal_rate": (sum(1 for r in ans_q if r["decision"] in ("refused_threshold", "refused_llm")) / len(ans_q)) if ans_q else 0.0,
        "answer_accuracy": (sum(1 for r in ans_q if r.get("correct")) / len(ans_q)) if ans_q and have_text else None,
        "faithfulness": statistics.mean(grounded) if grounded else None,
        "faithful_answers_with_numbers": len(grounded),
        "fully_grounded_fraction": (sum(1 for g in grounded if g == 1.0) / len(grounded)) if grounded else None,
        "llm": bool(have_text),
    }
    return res, rows


def family_metrics(questions, ret, rows, mode, thr) -> dict:
    """The same measurements split by document family: "notice" (short structured blocks) vs "prose" (dense paragraphs).
    Refusal and end-to-end numbers use the mode's calibrated threshold, exactly like the overall numbers."""
    out = {}
    for fam in sorted({q["family"] for q in questions}):
        qs = [q for q in questions if q["family"] == fam]
        ids = {q["id"] for q in qs}
        fr = [r for r in rows if r["id"] in ids]
        answered = [r for r in fr if r["decision"] == "answered"]
        ans_q = [r for r in fr if r["answerable"]]
        have_text = any("answer" in r for r in answered)
        out[fam] = {
            "questions": len(qs), "answerable": len(ans_q), "documents": len({q["doc"] for q in qs}),
            "retrieval": retrieval_metrics(qs, ret, mode),
            "refusal": M.refusal_counts([ret[(q["id"], mode)]["top"] for q in qs], [not q["answerable"] for q in qs], thr),
            "end_to_end": {
                "answered": len(answered),
                "hallucinated_answers": sum(1 for r in answered if not r["supported"]),
                "hallucination_rate": (sum(1 for r in answered if not r["supported"]) / len(answered)) if answered else 0.0,
                "answerable_refused": sum(1 for r in ans_q if r["decision"] in ("refused_threshold", "refused_llm")),
                "answer_accuracy": (sum(1 for r in ans_q if r.get("correct")) / len(ans_q)) if ans_q and have_text else None,
            },
        }
    return out


# ------------------------------------------------------------------ orchestration
def run(doc_ids=None, modes=MODES, use_llm=True, reuse_docs=False, workers=3, out_dir=DEFAULT_OUT, verbose=True) -> dict:
    from backend.app.config import get_settings

    s = get_settings()
    questions = [q for q in load_questions() if (not doc_ids or q["doc"] in doc_ids)]
    docs = sorted({q["doc"] for q in questions})
    t_start = time.perf_counter()
    if verbose:
        print(f"processing {len(docs)} document(s) through the real pipeline ...", flush=True)
    doc_stats = ensure_docs(docs, reuse_docs)

    if verbose:
        print(f"retrieving ({len(questions)} questions x {len(modes)} modes) ...", flush=True)
    ret, prepared = retrieve_all(questions, modes)

    cache = load_cache()
    results = {"modes": {}}
    all_rows = []
    for mode in modes:
        ret_m = retrieval_metrics(questions, ret, mode)
        cal = calibrate(questions, ret, mode)
        if verbose:
            b = cal["best"]
            print(f"  {mode:14} recall@5={ret_m['recall@5']:.3f} mrr={ret_m['mrr']:.3f}  thr={b['thr']:.4g} "
                  f"refusal F1={b['f1']:.3f} acc={b['accuracy']:.3f} (LODO-CV F1={cal['cv']['f1']:.3f})", flush=True)
        thr = cal["best"]["thr"]
        e2e, rows = end_to_end(questions, ret, prepared, mode, thr, use_llm, cache, workers)
        if verbose:
            print(f"                 answered={e2e['answered']} halluc={e2e['hallucination_rate']:.3f} "
                  f"faith={e2e['faithfulness']} acc={e2e['answer_accuracy']}", flush=True)
        e2e["cv"] = cv_end_to_end(questions, ret, mode, cal["fold_thr"])
        results["modes"][mode] = {"retrieval": ret_m, "refusal": {k: cal[k] for k in ("best", "cv", "separation")},
                                  "end_to_end": e2e, "by_family": family_metrics(questions, ret, rows, mode, thr)}
        if mode == "hybrid_rerank" or len(modes) == 1:
            results["refusal_sweep"] = {mode: [{k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in cal["sweep"]]}
        all_rows += rows

    # the deployed pipeline's configured threshold vs the calibrated one
    if "hybrid_rerank" in modes:
        scores = [ret[(q["id"], "hybrid_rerank")]["top"] for q in questions]
        unans = [not q["answerable"] for q in questions]
        cfg = s.refusal_threshold
        results["threshold_comparison"] = {
            "configured_at_run_time": cfg, "configured_metrics": M.refusal_counts(scores, unans, cfg),
            "calibrated": results["modes"]["hybrid_rerank"]["refusal"]["best"]["thr"],
            "calibrated_metrics": results["modes"]["hybrid_rerank"]["refusal"]["best"],
        }

    if "hybrid" in modes:
        results["hybrid_alpha_sweep"] = alpha_sweep(questions)

    results["testset"] = {
        "n_questions": len(questions), "documents": len(docs),
        "by_language": {l: sum(q["lang"] == l for q in questions) for l in ("en", "hi", "hinglish")},
        "answerable": sum(q["answerable"] for q in questions),
        "unanswerable": sum(not q["answerable"] for q in questions),
        "unanswerable_fraction": round(sum(not q["answerable"] for q in questions) / len(questions), 3),
        "by_kind": {k: sum(q["kind"] == k for q in questions) for k in ("answerable", "near_miss", "off_topic")},
        "chunks_per_document": {d: doc_stats[d]["chunks"] for d in docs},
        "by_family": {fam: {"questions": sum(q["family"] == fam for q in questions),
                            "documents": len({q["doc"] for q in questions if q["family"] == fam})}
                      for fam in sorted({q["family"] for q in questions})},
    }
    results["meta"] = {
        "k": K, "modes": list(modes), "llm": use_llm,
        "embed_model": s.embed_model, "rerank_model": s.rerank_model, "groq_model": s.groq_model,
        "fusion_alpha": s.fusion_alpha, "rrf_k": s.rrf_k, "rerank_top_n": s.rerank_top_n,
        "seconds": round(time.perf_counter() - t_start, 1), "documents_processed": doc_stats,
        "faithfulness_measure": "numeric grounding (fraction of the answer's numbers present in the passages given to the LLM)",
        "hallucination_measure": "answer produced without a valid supporting passage (unanswerable question answered, or gold region not in the context)",
    }
    results["landing"] = landing_numbers(results) if set(modes) == set(MODES) else None

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "details.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8")
    return results


GATE_SUMMARY = ROOT / "results" / "phase17" / "main_llm_verified_summary.json"


def shipped_gate_numbers() -> dict | None:
    """Faithfulness and hallucination of the shipped LLM-verified gate on the 171 questions (None before Phase 17 results exist).
    Faithfulness is 1.00 by construction: an answer is only given after the verifier found every number of it in a cited passage.
    Hallucination is the AUTOMATIC figure (answers whose cited chunk does not overlap the gold box / answers given); the reviewed
    cases are in SUMMARY.md, not folded in here."""
    if not GATE_SUMMARY.exists():
        return None
    o = json.loads(GATE_SUMMARY.read_text(encoding="utf-8"))["overall"]
    return {"faithfulness": 1.0, "hallucination_pct": int(round(o["hallucination_rate"] * 100))}


def landing_numbers(results: dict) -> dict:
    """The exact numbers the landing page's evaluation section shows (see eval/update_landing.py)."""
    m = results["modes"]

    def pct(x):
        return None if x is None else int(round(x * 100))

    cards = {}
    for mode in MODES:
        e, r = m[mode]["end_to_end"], m[mode]["retrieval"]
        cards[mode] = {"recall5_pct": pct(r["recall@5"]),
                       "faithfulness": None if e["faithfulness"] is None else round(e["faithfulness"], 2),
                       # out-of-sample (leave-one-document-out thresholds): the in-sample number is flattered
                       # by thresholds tuned on the very questions being judged
                       "hallucination_pct": pct(e["cv"]["hallucination_rate"])}
    gate = shipped_gate_numbers()
    if gate:      # Phase 17: the shipped pipeline is hybrid + rerank + the LLM-verified gate, so its card shows that gate's measured numbers
        cards["hybrid_rerank"]["faithfulness"] = gate["faithfulness"]
        cards["hybrid_rerank"]["hallucination_pct"] = gate["hallucination_pct"]
    return {
        "n_questions": results["testset"]["n_questions"],
        "documents": results["testset"]["documents"],
        "recall_gain_pts": cards["hybrid_rerank"]["recall5_pct"] - cards["bm25"]["recall5_pct"],
        "hallucination_from_pct": cards["bm25"]["hallucination_pct"],
        "hallucination_to_pct": cards["hybrid_rerank"]["hallucination_pct"],
        "cards": cards,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", help="comma-separated document ids (default: all)")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--no-llm", action="store_true", help="skip generation (no Groq calls)")
    ap.add_argument("--reuse-docs", action="store_true", help="reuse existing processed documents instead of re-running OCR")
    ap.add_argument("--workers", type=int, default=3, help="concurrent Groq calls")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    run(doc_ids=a.docs.split(",") if a.docs else None, modes=tuple(a.modes.split(",")), use_llm=not a.no_llm,
        reuse_docs=a.reuse_docs, workers=a.workers, out_dir=a.out)
    print(f"\nwrote {Path(a.out) / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

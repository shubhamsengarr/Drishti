"""Phase 17: evaluate the answer gates on the same questions.

    python -m eval.run_gate_eval --set main --gate llm_verified          # the 171 evaluation questions
    python -m eval.run_gate_eval --set colloquial --gate llm_verified    # the 35 + 18 colloquial / indirect questions
    python -m eval.run_gate_eval --set colloquial --gate threshold       # the same questions through the old reranker-threshold gate
    python -m eval.run_gate_eval --set val --gate llm_verified --k 4     # validation split (k tuning only)

llm_verified runs the REAL pipeline code (backend/app/answer_gate.run) with every LLM call served from a cache or from Groq with
retries, so a run is reproducible and a rate limit never changes an answer. The threshold gate runs qa.answer_question_threshold the
same way. Per question the output records the decision, the answer, the verified quote, the refusal reason, the translation and all
scores; summaries (accuracy, refusals, hallucination, refusal F1, by language) are computed from those records only.

Outputs: eval/results/phase17/<set>_<gate>[_k<k>][_notrans].jsonl and a summary line printed (and returned by summarize()).
Latency is NOT measured here (cached calls are instant): see eval/latency_gate.py, which uses the live server.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval import metrics as M
from backend.app.llm import groq_client as _groq

_REAL_GENERATE = _groq.generate      # captured BEFORE the threshold gate's LLM call is redirected to the cache (which would otherwise call itself)

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache" / "llm_cache_phase18.json"
OUT = ROOT / "results" / "phase18"          # Phase 17 results stay untouched in results/phase17
_lock = threading.Lock()
_cache: dict | None = None
_new = 0


def load_cache() -> dict:
    global _cache
    if _cache is None:
        if CACHE.exists():
            _cache = json.loads(CACHE.read_text(encoding="utf-8"))
        else:      # start from the Phase 17 cache: calls whose prompt and model did not change (the whole threshold gate) are served from it
            old = ROOT / "cache" / "llm_cache_phase17.json"
            _cache = json.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
    return _cache


def save_cache() -> None:
    with _lock:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(load_cache(), ensure_ascii=False, indent=0, sort_keys=True), encoding="utf-8")


def cached_generate(messages, *, timeout_s=None, max_retries=None, json_mode=False, max_tokens=None, model=None):
    """Same signature as groq_client.generate. Served from the cache; a miss calls Groq and keeps retrying (rate limits must not change
    an answer). Timeout / retry overrides are ignored on purpose: the evaluation measures quality, eval/latency_gate.py measures speed."""
    global _new
    from backend.app.config import get_settings
    from backend.app.llm.groq_client import LLMResult

    model = model or get_settings().groq_model         # the translation runs on another model since Phase 18: its answers must not share keys with the 120B's
    key = hashlib.sha256(json.dumps({"m": model, "msgs": messages, "json": json_mode}, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    cache = load_cache()
    if key in cache:
        return LLMResult(True, text=cache[key], model=model)
    r, attempt = None, 0
    while attempt < 8:
        r = _REAL_GENERATE(messages, json_mode=json_mode, max_tokens=max_tokens, model=model)
        if r.ok:
            with _lock:
                cache[key] = r.text
                _new += 1
                do_save = _new % 25 == 0
            if do_save:
                save_cache()
            return r
        if r.error_code == "rate_limited" and "daily" in (r.error_message or "").lower():
            # the free tier's daily token quota is spent on every configured key: wait for it to roll over (the cache keeps all progress)
            save_cache()
            print(f"  [{time.strftime('%H:%M:%S')}] Groq daily token quota spent; waiting ({r.error_message})", flush=True)
            time.sleep(300)
            continue                                    # a spent quota is not a failed attempt
        attempt += 1
        time.sleep(min(60, 4 * 2 ** attempt))
    return r


# ------------------------------------------------------------------ question sets
def load_set(name: str) -> list[dict]:
    if name == "main":
        out = []
        for l in (ROOT / "testset" / "questions.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                q = json.loads(l)
                out.append({"id": q["id"], "pipe": f"eval_{q['doc']}", "doc": q["doc"], "lang": q["lang"], "question": q["question"], "answerable": q["answerable"],
                            "keys": q["answer_keys"], "gold": q["gold"], "family": q["family"], "kind": q["kind"]})
        return out
    if name == "colloquial":
        from eval.colloquial import load
        return [{**r, "gold": None, "family": "colloquial"} for r in load()]
    if name == "val":
        from eval import documents_train as T
        from eval import documents_train2 as T2
        keys = {f["fact"]: f["keys"] for f in T.TRAIN_FACTS + T2.FACTS2}
        seen, out = set(), []
        for l in (ROOT / "trainset" / "val.jsonl").read_text(encoding="utf-8").splitlines():
            p = json.loads(l)
            if p["qid"] in seen or p["lang"] not in ("en", "hi", "hinglish", "terse"):
                continue
            seen.add(p["qid"])
            out.append({"id": p["qid"], "pipe": f"train_{p['doc']}", "doc": p["doc"], "lang": p["lang"], "question": p["query"], "answerable": p["fact"] in keys,
                        "keys": keys.get(p["fact"], []), "gold": None, "family": "val", "kind": "answerable" if p["fact"] in keys else "unanswerable"})
        return out
    raise ValueError(name)


# ------------------------------------------------------------------ running a gate
def judge(row: dict, answer: str | None, cited_chunks: list[dict]) -> dict:
    """correctness by answer keys; support (hallucination) by the gold boxes when the set has them."""
    out = {"correct": None, "supported": None}
    if answer is None:
        return out
    if row["answerable"]:
        out["correct"] = M.answer_has_keys(answer, row["keys"])
        if row.get("gold"):
            out["supported"] = any(M.chunk_hits_any(c, row["gold"]) for c in cited_chunks)
    else:
        out["supported"] = False
    return out


def run_llm_verified(row: dict) -> dict:
    from backend.app import answer_gate
    r = answer_gate.run(row["pipe"], row["question"], generate=cached_generate)
    rec = {"decision": "refused" if r.refused else "answered", "reason": r.reason, "answer": None if r.refused else r.answer, "quote": r.quote or None,
           "cited": r.cited, "translation": r.english, "translation_status": r.translation_status, "top_score": r.hits[0]["rerank_score"] if r.hits else None,
           "passage_scores": [round(h["rerank_score"], 2) for h in r.passages], "retrieve_ms": r.timings_ms.get("retrieve"),
           "llm_error": None if r.llm_error is None else r.llm_error.error_code, "raw": r.raw[-1] if r.raw else None,
           # Phase 18: what the two quote-level checks saw (recorded for every answer the model gave, so the effect of each check can be read off the same run)
           "relevance": r.relevance, "span": r.span}
    if r.candidate is not None:                         # the model gave an answer that passed the verifier (it may then have been refused by a quote-level check)
        rec["candidate_answer"], rec["candidate_quote"] = r.candidate["answer"], r.candidate["quote"]
        cited = [r.passages[i - 1]["chunk"] for i in (r.cited or r.verdict.cited)]
        cand = judge(row, r.candidate["answer"], cited)
        rec["candidate_correct"], rec["candidate_supported"] = cand["correct"], cand["supported"]
    if not r.refused:
        rec.update(judge(row, r.answer, [r.passages[i - 1]["chunk"] for i in r.cited]))
    elif row["answerable"]:
        rec.update({"correct": None, "supported": None})
    if r.refused and r.reason == "not_found" and row["answerable"]:
        rec["raw"] = r.raw[-1] if r.raw else None
    return rec


def run_threshold(row: dict) -> dict:
    from backend.app import qa
    from backend.app.config import get_settings
    try:
        res = qa.answer_question_threshold(row["pipe"], row["question"])
    except qa.LLMFailure as e:
        return {"decision": "error", "reason": e.code, "answer": None}
    answered = not res["refused"]
    rec = {"decision": "answered" if answered else "refused", "reason": "" if answered else (res.get("refusal_reason") or ""), "answer": res["answer"] if answered else None,
           "quote": None, "cited": [], "top_score": res["rerank_score"], "threshold": get_settings().refusal_threshold}
    if answered:
        gold_hit = None
        rec.update(judge(row, res["answer"], []))
        if row.get("gold"):
            from backend.app.rag.index import get_index
            idx = get_index(row["pipe"])
            ctx = [c for c in idx.chunks if any(p["text"] == c["text"] for p in res["retrieved_passages"])]
            rec["supported"] = any(M.chunk_hits_any(c, row["gold"]) for c in ctx)
    return rec


def run_set(rows: list[dict], gate: str, workers: int) -> list[dict]:
    from backend.app import qa
    if gate == "threshold":
        qa.groq_client.generate = lambda messages, **kw: cached_generate(messages, **kw)    # the old path's LLM calls go through the same cache
    fn = run_llm_verified if gate == "llm_verified" else run_threshold
    # warm the models once (and the per-document indexes) before the pool starts
    from backend.app.rag.index import get_index
    for p in sorted({r["pipe"] for r in rows}):
        get_index(p)
    results: list[dict | None] = [None] * len(rows)

    def work(i):
        t = time.perf_counter()
        results[i] = {**{k: rows[i][k] for k in ("id", "doc", "lang", "question", "answerable", "family", "kind") if k in rows[i]}, **fn(rows[i])}
        results[i]["seconds"] = round(time.perf_counter() - t, 3)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, _ in enumerate(pool.map(work, range(len(rows))), 1):
            if n % 20 == 0:
                print(f"  {n}/{len(rows)}", flush=True)
    save_cache()
    return results  # type: ignore[return-value]


# ------------------------------------------------------------------ metrics
def summarize(rows: list[dict]) -> dict:
    def block(sub):
        ans = [r for r in sub if r["answerable"]]
        una = [r for r in sub if not r["answerable"]]
        answered = [r for r in sub if r["decision"] == "answered"]
        tp = sum(r["decision"] == "refused" for r in una)                    # unanswerable refused
        fp = sum(r["decision"] != "answered" for r in ans)                   # answerable refused (or errored)
        fn = sum(r["decision"] == "answered" for r in una)                   # unanswerable answered
        prec = tp / (tp + fp) if tp + fp else 1.0
        rec = tp / (tp + fn) if tp + fn else 1.0
        unsupported = [r for r in answered if r.get("supported") is False]
        return {"n": len(sub), "answerable": len(ans), "unanswerable": len(una),
                "correct": sum(1 for r in ans if r["decision"] == "answered" and r.get("correct")),
                "wrong": sum(1 for r in ans if r["decision"] == "answered" and not r.get("correct")),
                "answerable_refused": fp, "unanswerable_refused": tp, "unanswerable_answered": fn,
                "answered": len(answered), "unsupported_answers": len(unsupported),
                "hallucination_rate": round(len(unsupported) / len(answered), 4) if answered else 0.0,
                "refusal_precision": round(prec, 3), "refusal_recall": round(rec, 3), "refusal_f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0,
                "errors": sum(r["decision"] == "error" for r in sub)}
    out = {"overall": block(rows), "by_language": {l: block([r for r in rows if r["lang"] == l]) for l in sorted({r["lang"] for r in rows})}}
    reasons: dict = {}
    for r in rows:
        if r["decision"] == "refused":
            reasons[r["reason"] or "?"] = reasons.get(r["reason"] or "?", 0) + 1
    out["refusal_reasons"] = reasons
    out["translation"] = {s: sum(1 for r in rows if r.get("translation_status") == s) for s in ("ok", "skipped_english", "failed", "off")}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["main", "colloquial", "val"])
    ap.add_argument("--gate", required=True, choices=["llm_verified", "threshold"])
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-translate", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only-unanswerable", action="store_true", help="only the unanswerable questions (cheap re-test of the leak cases)")
    ap.add_argument("--ids", help="comma-separated question ids")
    ap.add_argument("--suffix", default="", help="added to the output name")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    from backend.app.config import get_settings
    s = get_settings()
    if a.k:
        s.answer_top_k = a.k
    if a.no_translate:
        s.translate_query = False
    rows = load_set(a.set)
    if a.only_unanswerable:
        rows = [r for r in rows if not r["answerable"]]
    if a.ids:
        rows = [r for r in rows if r["id"] in set(a.ids.split(","))]
    rows = rows[: a.limit]
    name = f"{a.set}_{a.gate}" + (f"_k{a.k}" if a.k else "") + ("_notrans" if a.no_translate else "") + a.suffix
    print(f"{name}: {len(rows)} questions, workers={a.workers}, k={s.answer_top_k}, translate={s.translate_query}, threshold={s.refusal_threshold}", flush=True)
    t = time.perf_counter()
    results = run_set(rows, a.gate, a.workers)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n", encoding="utf-8")
    sm = summarize(results)
    (OUT / f"{name}_summary.json").write_text(json.dumps(sm, ensure_ascii=False, indent=1), encoding="utf-8")
    o = sm["overall"]
    print(f"done in {time.perf_counter() - t:.0f}s: correct {o['correct']}/{o['answerable']}, wrong {o['wrong']}, answerable refused {o['answerable_refused']}, "
          f"unanswerable refused {o['unanswerable_refused']}/{o['unanswerable']}, hallucination {o['hallucination_rate']:.3f}, refusal F1 {o['refusal_f1']:.3f}; reasons {sm['refusal_reasons']}")
    for l, b in sm["by_language"].items():
        print(f"  {l:9} correct {b['correct']}/{b['answerable']}, unanswerable refused {b['unanswerable_refused']}/{b['unanswerable']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

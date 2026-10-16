"""Phase 13: why do colloquial Hinglish questions fail, and would an LLM query rewrite fix it? (diagnosis + controlled experiment)

    python -m eval.hinglish_diag [--no-rewrite]

NOT wired into /ask. For every question it logs, for the raw query and for two rewritten versions of it:
  * the normalised query the system actually searches with and the language it was classified as (Hinglish words in the lexicon are
    transliterated to Devanagari; a query with fewer than two lexicon hits is treated as English and left untouched)
  * BM25 top-5 with the query/passage token overlap, dense (multilingual-e5-small) top-5 with cosine similarities, the RRF-fused
    top-5, and the rank of the correct passage in each list
  * the reranker (bge-reranker-v2-m3) score of the correct passage itself, wherever it lands, and its rank among the candidates the
    reranker sees; the top score against REFUSAL_THRESHOLD; the final answer (a real Groq call) and whether it is right
Rewrites (same Groq model, latency measured per call):
  A  the instruction below, question only
  B  the same instruction plus the first line of the document the question is asked about (an indirect question such as
     "mujhe kbse jana h" never names its topic, and the reranker scores one passage at a time)
The answer is always generated for the ORIGINAL question; only retrieval uses a rewrite.

Questions: the lead case "mujhe kbse jana h" and five other colloquial ones on a small internship notice (rendered and OCR'd like every
evaluation document; gold identified by passage text, because on this short page lines merge into shared chunks and the OCR reads
"1st"/"21st" as "Ist"/"2lst"); the ten Hinglish evaluation questions the deployed system currently refuses; four it answers correctly
(controls); and every Hinglish UNANSWERABLE evaluation question (a rewrite must not make these look answerable).
Output: eval/results/phase13_hinglish.json (not committed). LLM rewrites are not deterministic: re-runs give different rewrites for
some questions, so treat single-question differences as indicative.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from eval import documents as D
from eval import metrics as M

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "eval" / "diag" / "docs"
OUT = ROOT / "eval" / "results" / "phase13_hinglish.json"

REWRITE_INSTRUCTION = ("Rewrite this question in clear, literal terms, resolving any slang or indirect phrasing, in the same language "
                       "mix as asked. Output only the rewritten question.")
# variant B: the same instruction, plus the first line of the document the question is asked about (an indirect question such as
# "mujhe kbse jana h" never names its topic; the reranker scores one passage at a time and cannot supply it)
REWRITE_WITH_CONTEXT = REWRITE_INSTRUCTION + " The question is about a document that begins: \"{context}\""

INTERNSHIP = D.Doc("internship_notice", "Internship notice", seed=601, family="diag", blocks=[
    D._h1("title", "SUMMER INTERNSHIP PROGRAMME 2026"),
    D._p("congrats", "Congratulations! You have been selected for the summer internship at Vantage Analytics, Pune."),
    D._p("dates", "internship will be from 1st july to 21st august"),
    D._p("report", "Interns must report at the Pune office at 9:30 AM on the first day with their college ID card."),
    D._p("stipend", "A monthly stipend of ₹15,000 will be paid at the end of each month."),
    D._p("mentor", "Your mentor will be Ms. Sneha Kapoor from the Data Engineering team."),
    D._p("cert", "A completion certificate will be issued after the final presentation on 20th August."),
])

# (question, regex that identifies the correct passage's text, answer keys, note). Gold is TEXT-based here: on this short page the
# layout merges neighbouring lines into one chunk, and the OCR reads "1st"/"21st" as "Ist"/"2lst", so keys avoid those digits.
INTERNSHIP_QS = [
    ("mujhe kbse jana h", r"july", ["jul|जुलाई"], "lead case: zero lexical overlap, 'jana' = when do I start"),
    ("kab tak chalegi internship", r"august", ["aug|अगस्त"], "end date"),
    ("paise kitne milenge", r"stipend", ["15000"], "stipend, colloquial"),
    ("pehle din kitne baje pahuchna h", r"report at", ["9"], "reporting time"),
    ("mera mentor kon h", r"mentor", ["sneha|स्नेहा"], "mentor"),
    ("certificate kab milega", r"certificate", ["20", "aug|अगस्त"], "certificate date"),
]
FAILING_EVAL = ["q024", "q027", "q030", "q033", "q039", "q045", "q066", "q081", "q093", "q096"]
CONTROLS = ["q003", "q060", "q075", "q123"]
# every Hinglish UNANSWERABLE evaluation question: a rewrite must not make these look answerable
UNANSWERABLE_HINGLISH = "all"


def is_gold(chunk, golds):
    """golds: [{page, bbox}] (box-labelled evaluation questions) or {"text": regex} (the internship notice)."""
    if isinstance(golds, dict):
        return re.search(golds["text"], chunk["text"], re.I) is not None
    return M.chunk_hits_any(chunk, golds)


def first_rank(hits, golds):
    for i, h in enumerate(hits, start=1):
        if is_gold(h["chunk"], golds):
            return i
    return None


def rewrite(question: str, context: str | None = None) -> tuple[str | None, float]:
    from backend.app.llm import groq_client

    system = REWRITE_INSTRUCTION if context is None else REWRITE_WITH_CONTEXT.format(context=context)
    t = time.perf_counter()
    r = groq_client.generate([{"role": "system", "content": system}, {"role": "user", "content": question}])
    return (r.text.strip().strip('"') if r.ok else None), time.perf_counter() - t


def diagnose(idx, question: str, golds, keys, answer_question: str) -> dict:
    from backend.app.config import get_settings
    from backend.app.llm import groq_client
    from backend.app.llm.prompts import build_messages, is_not_found_answer
    from backend.app.rag.rerank import get_reranker, passage_text, rerank
    from backend.app.rag.retrieve import bm25_search, dense_search, hybrid_search, prepare_query
    from backend.app.rag.tokenize import tokenize

    s = get_settings()
    pq = prepare_query(question)
    qtok = {t for v in pq["variants"] for t in tokenize(v)}
    bm = bm25_search(idx, pq, s.retrieve_top_k)
    de = dense_search(idx, pq, s.retrieve_top_k)
    hy = hybrid_search(idx, pq, s.rerank_top_n)
    rr = rerank(pq["normalized"], hy, top_k=len(hy))
    gold_chunks = [c for c in idx.chunks if is_gold(c, golds)]
    model = get_reranker()
    gold_scores = [float(x) for x in model.predict([(pq["normalized"], passage_text(c)) for c in gold_chunks], show_progress_bar=False)] if gold_chunks else []
    top = rr[0]["rerank_score"] if rr else M.NEG_INF
    used = [h for h in rr[: s.final_top_k] if h["rerank_score"] >= s.refusal_threshold]
    if top < s.refusal_threshold:
        final, answer = "refused (threshold)", None
    else:
        t = time.perf_counter()
        g = groq_client.generate(build_messages(answer_question, [{"text": h["chunk"]["text"], "page": h["chunk"]["page"]} for h in used], pq["query_language"]))
        answer = g.text if g.ok else f"[LLM error {g.error_code}]"
        if g.ok and is_not_found_answer(answer):
            final = "refused (LLM)"
        elif keys is None:
            final = "ANSWERED (unanswerable)"
        else:
            final = "correct" if g.ok and M.answer_has_keys(answer, keys) else "wrong"

    def brief(hits, kind):
        out = []
        for h in hits[:5]:
            row = {"score": round(h.get("rerank_score", h["score"]), 4), "gold": is_gold(h["chunk"], golds), "text": h["chunk"]["text"][:70]}
            if kind == "bm25":
                row["overlap"] = sorted(qtok & set(tokenize(h["chunk"]["text"])))
            out.append(row)
        return out

    gold_has_keys = None if keys is None else any(M.answer_has_keys(c["text"], keys) for c in gold_chunks)
    return {"gold_chunks": [c["text"][:160] for c in gold_chunks], "gold_has_keys": gold_has_keys,
            "top_chunk": rr[0]["chunk"]["text"][:160] if rr else None, "query": question, "normalized": pq["normalized"], "query_language": pq["query_language"], "lid": pq.get("lid"), "query_tokens": sorted(qtok),
            "bm25_matches": len(bm), "bm25_top5": brief(bm, "bm25"), "bm25_gold_rank": first_rank(bm, golds),
            "gold_token_overlap": sorted(qtok & {t for c in gold_chunks for t in tokenize(c["text"])}),
            "dense_top5": brief(de, "dense"), "dense_gold_rank": first_rank(de, golds),
            "fused_top5": brief(hy, "fused"), "fused_gold_rank": first_rank(hy, golds),
            "rerank_gold_rank": first_rank(rr, golds), "rerank_gold_score": round(max(gold_scores), 3) if gold_scores else None,
            "rerank_top_score": round(top, 3), "threshold": s.refusal_threshold, "clears_threshold": top >= s.refusal_threshold,
            "top_is_gold": bool(rr) and is_gold(rr[0]["chunk"], golds), "final": final, "answer": answer}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-rewrite", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--eval-failures", action="store_true",
                    help="Phase 15: trace every answerable question the current evaluation run (eval/results/details.jsonl, hybrid_rerank) "
                         "gets wrong or refuses at the deployed threshold, instead of the Phase 13 question set")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    from backend.app.pipeline import process_document
    from backend.app.rag.index import get_index

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    D.layout(INTERNSHIP)
    p = DOCS_DIR / "internship_notice.png"
    if not p.exists():
        D.render_pages(INTERNSHIP)[0].save(p)
    process_document(p, doc_id="diag_internship_notice")

    if a.eval_failures:
        return eval_failures(a)
    cases = [{"set": "internship (colloquial)", "doc": "diag_internship_notice", "question": q, "gold": {"text": g}, "keys": k, "note": n}
             for q, g, k, n in INTERNSHIP_QS]
    evq = {q["id"]: q for q in map(json.loads, (ROOT / "eval" / "testset" / "questions.jsonl").read_text(encoding="utf-8").splitlines())}
    unans = [q["id"] for q in evq.values() if q["lang"] == "hinglish" and not q["answerable"]]
    for qid in unans:
        q = evq[qid]
        cases.append({"set": "eval: unanswerable", "id": qid, "doc": f"eval_{q['doc']}", "question": q["question"], "gold": [], "keys": None, "note": q["kind"]})
    for qid in FAILING_EVAL + CONTROLS:
        q = evq[qid]
        cases.append({"set": "eval: currently refused" if qid in FAILING_EVAL else "eval: control (already correct)", "id": qid, "doc": f"eval_{q['doc']}",
                      "question": q["question"], "gold": q["gold"], "keys": q["answer_keys"], "note": q["expected_answer"]})

    results = []
    for c in cases:
        idx = get_index(c["doc"])
        raw = diagnose(idx, c["question"], c["gold"], c["keys"], c["question"])
        row = {k: c[k] for k in ("set", "doc", "question", "note") if k in c} | {"id": c.get("id"), "raw": raw}
        if not a.no_rewrite:
            text, secs = rewrite(c["question"])
            row["rewrite"] = {"text": text, "latency_s": round(secs, 3)}
            if text:
                row["rewritten"] = diagnose(idx, text, c["gold"], c["keys"], c["question"])
            context = idx.chunks[0]["text"][:160].replace(chr(10), " ")
            text2, secs2 = rewrite(c["question"], context)
            row["rewrite_ctx"] = {"text": text2, "latency_s": round(secs2, 3), "context": context}
            if text2:
                row["rewritten_ctx"] = diagnose(idx, text2, c["gold"], c["keys"], c["question"])
        results.append(row)
        r, w = row["raw"], row.get("rewritten")
        print(f"\n[{c['set']}] {c['question']!r} -> normalised {r['normalized']!r}")
        print(f"  raw:  BM25 matches {r['bm25_matches']} (gold rank {r['bm25_gold_rank']}, gold token overlap {r['gold_token_overlap']}); dense gold rank {r['dense_gold_rank']} "
              f"(top sim {r['dense_top5'][0]['score']:.3f}); fused gold rank {r['fused_gold_rank']}; reranker: gold score {r['rerank_gold_score']}, "
              f"gold rank {r['rerank_gold_rank']}, top {r['rerank_top_score']} -> {r['final']}")
        if w:
            print(f"  rewrite ({row['rewrite']['latency_s']:.2f}s): {row['rewrite']['text']!r} -> normalised {w['normalized']!r}")
            print(f"  new:  BM25 gold rank {w['bm25_gold_rank']} (overlap {w['gold_token_overlap']}); dense gold rank {w['dense_gold_rank']}; fused gold rank {w['fused_gold_rank']}; "
                  f"reranker: gold score {w['rerank_gold_score']}, gold rank {w['rerank_gold_rank']}, top {w['rerank_top_score']} -> {w['final']}")
        elif "rewrite" in row:
            print("  rewrite FAILED (LLM error)")
        w2 = row.get("rewritten_ctx")
        if w2:
            print(f"  rewrite+context ({row['rewrite_ctx']['latency_s']:.2f}s): {row['rewrite_ctx']['text']!r}")
            print(f"  ctx:  dense gold rank {w2['dense_gold_rank']}; fused gold rank {w2['fused_gold_rank']}; reranker: gold score {w2['rerank_gold_score']}, "
                  f"gold rank {w2['rerank_gold_rank']}, top {w2['rerank_top_score']} -> {w2['final']}")
    from backend.app.config import get_settings
    cfg = {"query_lid": get_settings().query_lid, "rerank_doc_context": get_settings().rerank_doc_context}
    Path(a.out).write_text(json.dumps({"config": cfg, "instruction": REWRITE_INSTRUCTION, "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def eval_failures(a) -> int:
    """Phase 15: the failing answerable questions of the current evaluation run, at the deployed threshold, each traced through the
    pipeline with the shipped settings; plus the recorded LLM answer for the ones that were answered."""
    from backend.app.config import get_settings
    from backend.app.rag.index import get_index

    thr = get_settings().refusal_threshold
    evq = {q["id"]: q for q in map(json.loads, (ROOT / "eval" / "testset" / "questions.jsonl").read_text(encoding="utf-8").splitlines())}
    rows = [json.loads(l) for l in (ROOT / "eval" / "results" / "details.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out = []
    for r in rows:
        q = evq[r["id"]]
        if r["mode"] != "hybrid_rerank" or not q["answerable"]:
            continue
        top = M.NEG_INF if r["top_score"] is None else r["top_score"]
        answered = top >= thr and r.get("decision") == "answered"
        if answered and r.get("correct"):
            continue
        outcome = "wrong answer" if answered else ("refused by threshold" if top < thr else "refused by the LLM")
        trace = diagnose(get_index(f"eval_{q['doc']}"), q["question"], q["gold"], q["answer_keys"], q["question"])
        out.append({"id": q["id"], "doc": q["doc"], "family": q["family"], "lang": q["lang"], "question": q["question"],
                    "expected": q["expected_answer"], "keys": q["answer_keys"], "eval_outcome": outcome, "eval_top_score": top,
                    "eval_answer": r.get("answer"), "trace": trace})
        t = trace
        print(f"\n{q['id']} [{q['lang']}] {q['question']!r} ({q['doc']}) -> {outcome} (eval top {top:.2f})")
        print(f"  expected: {q['expected_answer']}  | gold passage contains the answer: {t['gold_has_keys']}")
        print(f"  BM25 gold rank {t['bm25_gold_rank']}; dense gold rank {t['dense_gold_rank']}; fused gold rank {t['fused_gold_rank']}; "
              f"reranker gold score {t['rerank_gold_score']} (rank {t['rerank_gold_rank']}), top {t['rerank_top_score']} vs {thr}")
        print(f"  gold passage: {t['gold_chunks'][:1]}")
        print(f"  top passage:  {t['top_chunk']!r}")
        if r.get("answer"):
            print(f"  LLM answer:   {r['answer'][:150]!r}")
    Path(a.out).write_text(json.dumps({"threshold": thr, "failures": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

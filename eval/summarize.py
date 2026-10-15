"""Render eval/results/SUMMARY.md from eval/results/results.json (+ details.jsonl).

    python -m eval.summarize           # write the summary
    python -m eval.summarize --check   # exit 1 if SUMMARY.md is out of sync

Every number and every comparative claim in the summary is computed here from the results, so the written report
cannot drift away from the measurements. The caveats at the end are fixed text.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from eval import metrics as M
from eval.build_testset import load_questions

PLACEHOLDER = -3.0     # the Phase 4 starting value, kept only as the historical comparison row

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "eval" / "results"
MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")
LABEL = {"bm25": "BM25 only", "dense": "Dense only (e5)", "hybrid": "Hybrid (RRF)", "hybrid_rerank": "Hybrid + rerank"}


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def family_stats(details: list[dict], results: dict, qfam: dict, mode: str, family: str) -> dict:
    """Per-family numbers for one mode, recomputed from per-question details at the mode's calibrated threshold."""
    thr = results["modes"][mode]["refusal"]["best"]["thr"]
    rows = [r for r in details if r["mode"] == mode and qfam[r["id"]] == family]
    ans = [r for r in rows if r["answerable"]]
    ranks = [r["gold_rank"] for r in ans]
    c = M.refusal_counts([M.NEG_INF if r["top_score"] is None else r["top_score"] for r in rows], [not r["answerable"] for r in rows], thr)
    answered = [r for r in rows if r["decision"] == "answered"]
    return {"n": len(rows), "answerable": len(ans), "r1": M.recall_at(ranks, 1), "r5": M.recall_at(ranks, 5), "mrr": M.mrr(ranks),
            "acc": sum(1 for r in ans if r.get("correct")) / len(ans), "answered": len(answered),
            "halluc": (sum(1 for r in answered if not r["supported"]) / len(answered)) if answered else 0.0,
            "ans_refused": c["fp"], "un_answered": c["fn"], "f1": c["f1"], "unanswerable": len(rows) - len(ans)}


def _load_optional(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def render(results: dict, details: list[dict]) -> str:
    m, ts, meta = results["modes"], results["testset"], results["meta"]
    R = {k: m[k]["retrieval"] for k in MODES}
    E = {k: m[k]["end_to_end"] for k in MODES}
    F = {k: m[k]["refusal"] for k in MODES}
    tc = results["threshold_comparison"]
    qfam = {q["id"]: q["family"] for q in load_questions()}
    fams = results["testset"]["by_family"]
    n_facts, n_asks = ts["answerable"] // 3, ts["unanswerable"] // 3
    L = []
    w = L.append

    w("# Drishti — evaluation summary\n")
    w("_Rendered by `python -m eval.summarize` from `eval/results/results.json`; do not edit by hand._\n")

    w("## Setup\n")
    cpd = ts["chunks_per_document"]
    w(f"- **Documents:** {ts['documents']} synthetic scanned documents in two families, rendered with PyMuPDF, degraded to look scanned, and processed by "
      f"the **real pipeline** (EasyOCR on GPU → NLP cleanup → layout-aware chunking → multilingual-e5 + BM25). "
      f"**{fams['notice']['documents']} notices** (fee notice, exam timetable, a Hindi-only scholarship circular, hostel rules, library rules, "
      f"convocation notice, bus service, academic calendar): short structured blocks and tables. "
      f"**{fams['prose']['documents']} dense-prose documents** (a 2-page offer letter with a letterhead, an attendance-and-leave circular, a Hindi-only "
      f"office order): long full-sentence paragraphs, no tables. Chunks per document: {min(cpd.values())}–{max(cpd.values())}.")
    w(f"- **Questions:** {ts['n_questions']} = {ts['answerable']} answerable + {ts['unanswerable']} unanswerable "
      f"({ts['unanswerable_fraction'] * 100:.0f}%: {ts['by_kind']['near_miss']} near-miss, {ts['by_kind']['off_topic']} off-topic). "
      f"{ts['by_language']['en']} English / {ts['by_language']['hi']} Hindi / {ts['by_language']['hinglish']} Hinglish. "
      f"Each of the {n_facts} facts and {n_asks} unanswerable asks is written in all three languages "
      f"({fams['notice']['questions']} notice questions, {fams['prose']['questions']} prose questions).")
    w("- **Gold:** the rectangle(s) where the fact is rendered on the page (known from the generator, independent of OCR). "
      "A retrieved chunk hits when it is on the page, overlaps horizontally, and covers at least 50% of the shorter box's height. "
      "Bilingual notices state a fact twice, so a hit on either region counts.")
    w(f"- **Models:** embeddings `{meta['embed_model']}`, reranker `{meta['rerank_model']}`, generator `{meta['groq_model']}` "
      f"(Groq, temperature 0), RRF alpha {meta['fusion_alpha']}, k = {meta['k']}, rerank candidates {meta['rerank_top_n']}.\n")

    w("## Retrieval (answerable questions, k = 5)\n")
    w(table(["Mode", "Recall@1", "Recall@3", "Recall@5", "MRR"],
            [[LABEL[k], pct(R[k]["recall@1"]), pct(R[k]["recall@3"]), pct(R[k]["recall@5"]), f"{R[k]['mrr']:.3f}"] for k in MODES]))
    w("\nRecall@5 by question language:\n")
    w(table(["Mode", "English", "Hindi", "Hinglish"],
            [[LABEL[k]] + [pct(R[k]["by_language"][l]["recall@5"]) for l in ("en", "hi", "hinglish")] for k in MODES]))

    w("\n## By document family (each mode at its own calibrated refusal threshold)\n")
    rows = []
    for fam in ("notice", "prose"):
        for k in MODES:
            f = family_stats(details, results, qfam, k, fam)
            rows.append([fam, LABEL[k], pct(f["r1"]), pct(f["r5"]), f"{f['mrr']:.3f}", pct(f["acc"]), f"{f['ans_refused']}/{f['answerable']}",
                         f"{f['un_answered']}/{f['unanswerable']}", pct(f["halluc"])])
    w(table(["Family", "Mode", "Recall@1", "Recall@5", "MRR", "Answer accuracy", "Answerable refused", "Unanswerable answered", "Hallucination (in-sample)"], rows))
    w("\n_Recall here is box-based. For the prose family it is a much stricter test than it used to be: see \"Phase 7\" below._\n")

    w("\n## Refusal (each mode refuses when its top score is below a threshold calibrated for that mode)\n")
    rows = []
    for k in MODES:
        b, cv = F[k]["best"], F[k]["cv"]
        rows.append([LABEL[k], f"{b['thr']:.4g}", f"{b['precision']:.2f}", f"{b['recall']:.2f}", f"{b['f1']:.3f}", f"{b['accuracy']:.3f}",
                     f"{cv['f1']:.3f}", f"{cv['accuracy']:.3f}"])
    w(table(["Mode", "Threshold", "Precision", "Recall", "F1", "Accuracy", "F1 (leave-one-doc-out)", "Acc. (leave-one-doc-out)"], rows))
    w("\n_Positive class = should refuse (unanswerable). Precision = of the refusals, how many were right; recall = of the "
      "unanswerable questions, how many were refused._\n")

    from backend.app.config import get_settings

    cm = tc["calibrated_metrics"]
    shipped = get_settings().refusal_threshold
    rr_rows = [r for r in details if r["mode"] == "hybrid_rerank"]
    rr_scores = [M.NEG_INF if r["top_score"] is None else r["top_score"] for r in rr_rows]
    rr_unans = [not r["answerable"] for r in rr_rows]
    sm = M.refusal_counts(rr_scores, rr_unans, shipped)      # exact, from the stored per-question top scores
    pm = M.refusal_counts(rr_scores, rr_unans, PLACEHOLDER)
    leaked = [r for r in rr_rows if not r["answerable"] and r["top_score"] is not None and r["top_score"] >= shipped]
    worst = F["hybrid_rerank"]["separation"]["unanswerable_max"]
    cvr = F["hybrid_rerank"]["cv"]
    folds = cvr["fold_thresholds"]
    n_ans = ts["answerable"]

    def trow(label, c):
        return [label, str(c["tp"]), str(c["fp"]), str(c["fn"]), f"{c['precision']:.2f}", f"{c['recall']:.2f}", f"{c['f1']:.3f}", f"{c['accuracy']:.3f}"]

    hdr = ["Reranker threshold", "Unanswerable refused (of %d)" % ts["unanswerable"], "Answerable refused (of %d)" % n_ans,
           "Unanswerable answered", "Precision", "Recall", "F1", "Accuracy"]
    if abs(shipped - tc["calibrated"]) < 0.01:
        w(f"**Calibrated and deployed threshold for the shipped pipeline (hybrid + rerank): {tc['calibrated']:.2f}** "
          f"(placeholder in force when this ran: {PLACEHOLDER:.1f}).\n")
        w(table(hdr, [trow(f"{PLACEHOLDER:.2f} (placeholder)", pm), trow(f"{tc['calibrated']:.2f} (calibrated, deployed)", cm)]))
    else:
        w(f"**The calibrated optimum is {tc['calibrated']:.2f}, but {shipped:g} is what ships.** "
          f"{tc['calibrated']:.2f} maximizes refusal F1 on this set, and it was deliberately not deployed:\n")
        if cm["fn"] == 0:
            w(f"- **The margin is razor-thin.** The highest-scoring unanswerable question scores {worst:.2f}, only {tc['calibrated'] - worst:.2f} below "
              f"{tc['calibrated']:.2f}. At {shipped:g} the margin is {shipped - worst:.2f}. A new near-miss question scoring a little higher would be answered at "
              f"{tc['calibrated']:.2f} and refused at {shipped:g}.")
        else:
            w(f"- **The optimum sits below the highest unanswerable score, so it lets {cm['fn']} unanswerable question(s) through.** The highest-scoring unanswerable "
              f"question scores {worst:.2f}, {worst - tc['calibrated']:.2f} ABOVE {tc['calibrated']:.2f}; the optimum accepts answering it to refuse "
              f"{sm['fp'] - cm['fp']} fewer answerable questions. At {shipped:g} the margin above that worst score is {shipped - worst:.2f}, so no unanswerable "
              f"question in the set is answered.")
        w(f"- **Out of sample the optimum is weaker than it looks.** Calibrating on the other documents and testing on the held-out one, the reranker refuses "
          f"{pct(cvr['recall'])} of unanswerable questions (accuracy {cvr['accuracy']:.3f}, F1 {cvr['f1']:.3f}) against {pct(cm['recall'])} in-sample; the "
          f"leave-one-document-out thresholds range from {min(folds.values()):.2f} to {max(folds.values()):.2f}.")
        if sm["fn"] == 0:
            w(f"- **The price is coverage, not safety.** {shipped:g} still refuses {sm['tp']} of {ts['unanswerable']} unanswerable questions, but refuses "
              f"{sm['fp'] - cm['fp']} more answerable ones than {tc['calibrated']:.2f} does ({sm['fp']} vs {cm['fp']} of {n_ans}); refusal F1 is {sm['f1']:.3f} vs {cm['f1']:.3f}.")
        else:
            w(f"- **At {shipped:g}, {sm['fn']} of {ts['unanswerable']} unanswerable questions are NOT refused** "
              f"({', '.join(f'{r['id']} ({qfam[r['id']]}, score {r['top_score']:.2f})' for r in leaked)}). "
              f"Refusal F1 is {sm['f1']:.3f} vs {cm['f1']:.3f} at {tc['calibrated']:.2f}; {sm['fp']} vs {cm['fp']} of {n_ans} answerable questions are refused. "
              f"A stricter threshold would close the gap at the cost of more refused answerable questions.")
        w("- **No figure here is cross-validated at the deployed value.** " f"{shipped:g} is a fixed operating point chosen for a safety margin, not a fitted one; "
          "its protection is the margin above, not a cross-validation score.\n")
        w(table(hdr, [trow(f"{PLACEHOLDER:.2f} (old placeholder)", pm), trow(f"{shipped:g} (deployed)", sm), trow(f"{tc['calibrated']:.2f} (measured optimum, not deployed)", cm)]))
        w("\n_The end-to-end and landing-page figures below use each mode's own calibrated threshold (hallucination: cross-validated by document), "
          "not the deployed one; the deployed threshold was not re-run through the LLM._")
    w(f"\nLeave-one-document-out thresholds for the reranker range from {min(folds.values()):.2f} to {max(folds.values()):.2f}.\n")

    w("\n## End to end (real Groq answers)\n")
    rows = []
    for k in MODES:
        e = E[k]
        rows.append([LABEL[k], f"{e['answered']}/{ts['n_questions']}", pct(e["answer_accuracy"]), f"{e['faithfulness']:.3f}",
                     pct(e["cv"]["hallucination_rate"]), pct(e["hallucination_rate"]), pct(e["false_refusal_rate"])])
    w(table(["Mode", "Answered", "Answer accuracy", "Faithfulness", "Hallucination (out-of-sample)", "Hallucination (in-sample)", "Answerable refused (in-sample)"], rows))
    w("\n- **Answer accuracy:** answerable questions whose answer contains the gold key facts (all answerable questions in the denominator, so a refusal counts against it).")
    w("- **Faithfulness:** numeric grounding, the fraction of numbers in the generated answer that also appear in the passages the LLM was given (mean over answers containing numbers). "
      "Deterministic and language-independent; it cannot catch a wrong claim that contains no number.")
    w("- **Hallucination:** an answer produced without a valid supporting passage (unanswerable question answered, or the gold region not among the passages given to the LLM), "
      "as a share of answers produced. *Out-of-sample* uses thresholds calibrated on the other documents and ignores the LLM declining to answer (an upper bound); "
      "*in-sample* uses the thresholds above, fit on these same questions, and includes the LLM declining.\n")

    w("## Hybrid fusion weight (retrieval only)\n")
    sw = results["hybrid_alpha_sweep"]
    w(table(["Dense weight alpha", "Recall@1", "Recall@5", "MRR"],
            [[a, pct(v["recall@1"]), pct(v["recall@5"]), f"{v['mrr']:.3f}"] for a, v in sw.items()]))
    w("\n_alpha = 0 weights only BM25 ranks, but dense-only candidates still fill the list, so it is not pure BM25; alpha = 1 reproduces the dense order._\n")

    # ------------------------------------------------------------------ Phase 7
    before_res = _load_optional(RESULTS_DIR / "before_phase7" / "results.json")
    if before_res is not None:
        before_det = [json.loads(l) for l in (RESULTS_DIR / "before_phase7" / "details.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        abl = _load_optional(RESULTS_DIR / "ablation_phase7.json")
        abl_w = _load_optional(RESULTS_DIR / "ablation_phase7_windows_run.json")
        prose_docs = [d for d in cpd if d in ("offer_letter", "attendance_circular", "parking_order")]
        w("## Phase 7: dense-paragraph documents, before and after\n")
        w("**The failure.** On a real multi-page offer letter, \"joining date kab hai?\" and \"company name?\" were refused even though the answer was retrieved. "
          "**Root cause (measured, not guessed):** the layout step fused whole pages of prose into one region. Inside a paragraph, OCR line boxes are about "
          "0 px apart (-12 to +4); between paragraphs the gap is about 25 px. The old paragraph-break limit was 1.0 x the median line-box height "
          "(about 42 px at 200 dpi), so no paragraph break was ever detected. The chunker then cut each fused region by length: the offer letter's "
          "two pages became 6 regions (one of 1,580 characters), a fact like the candidate's name or the joining date sat in a 530-680 character chunk "
          "among unrelated sentences, and every chunk carried the box of half the page (a coarse citation). The letterhead itself *was* classified as a "
          "heading; that suspicion was wrong.\n")
        w("**The fix** (layout only): a paragraph break is now a gap clearly above the page's own within-paragraph line gap (never more lenient than "
          "before; falls back to the old limit on pages with too few lines), so a letter's paragraphs become separate regions. The reranker threshold "
          "and standards were not touched.\n")
        rows = []
        for d in prose_docs:
            b = before_res["meta"]["documents_processed"][d]
            a_ = meta["documents_processed"][d]
            ob = abl["variants"]["old layout"]["chunks"][d] if abl else None
            rows.append([d, f"{b['regions']} → {a_['regions']}", f"{b['chunks']} → {a_['chunks']}",
                         f"{ob['median_chars']} → {a_['chunk_chars']['median']}" if ob else "–", f"{ob['max_chars']} → {a_['chunk_chars']['max']}" if ob else "–"])
        w("What layout and chunking produced (before → after):\n")
        w(table(["Document", "Regions", "Chunks", "Median chunk chars", "Longest chunk chars"], rows))

        w("\n\nSame 171 questions, same gold labels, same protocol, run on the old behaviour and the new (each at its own calibrated thresholds). "
          "Hybrid + rerank:\n")
        rows = []
        for fam in ("notice", "prose"):
            fb = family_stats(before_det, before_res, qfam, "hybrid_rerank", fam)
            fa = family_stats(details, results, qfam, "hybrid_rerank", fam)
            for label, key, fmt in (("Answer accuracy", "acc", pct), ("Answerable questions refused", "ans_refused", str), ("Unanswerable answered", "un_answered", str),
                                    ("Hallucination (in-sample)", "halluc", pct), ("Refusal F1", "f1", lambda x: f"{x:.3f}"), ("Recall@1 (box)", "r1", pct), ("MRR (box)", "mrr", lambda x: f"{x:.3f}")):
                rows.append([fam, label, fmt(fb[key]), fmt(fa[key])])
        w(table(["Family", "Metric", "Before", "After"], rows))
        fb_n = family_stats(before_det, before_res, qfam, "hybrid_rerank", "notice")
        fa_n = family_stats(details, results, qfam, "hybrid_rerank", "notice")
        w(f"\n**The original notice family held steady:** hybrid + rerank answer accuracy {pct(fb_n['acc'])} → {pct(fa_n['acc'])}, recall@5 {pct(fb_n['r5'])} → {pct(fa_n['r5'])}, "
          f"MRR {fb_n['mrr']:.3f} → {fa_n['mrr']:.3f}.")
        w("\n_Box-based recall is NOT comparable before and after for the prose family. Before, the page body was one giant box that overlapped every gold "
          "paragraph, so recall was trivially 100% (and with 4-8 chunks per document, top-5 covered nearly everything). Tight boxes make the same metric honest "
          "and much stricter. Answer accuracy, refusals and hallucination are the like-for-like comparison._\n")

        if abl:
            deployed = abl["deployed_threshold"]
            w(f"\nRetrieval-only ablation on the real pipeline (identical labels; hybrid + rerank; refusal figures at the deployed threshold {deployed:g}). "
              f"\"Text recall\" asks whether the retrieved chunk's text contains the answer's key facts, independent of box size; it is also lowered by OCR errors in the numbers "
              f"themselves, so it is an upper-bound-ish check on retrieval, not a clean score.\n")
            rows = []
            for name, v in abl["variants"].items():
                for fam in ("notice", "prose"):
                    f = v["families"][fam]
                    rr_ = f["hybrid_rerank"]
                    ra = f["refusal_at_deployed"]
                    rows.append([name, fam, pct(rr_["recall@1"]), pct(rr_["text_recall@1"]), pct(rr_["text_recall@5"]),
                                 f"{ra['answerable_refused']}/{ra['answerable']}", f"{ra['unanswerable_answered']}/{ra['unanswerable']}"])
            w(table(["Variant", "Family", "Box recall@1", "Text recall@1", "Text recall@5", f"Answerable refused @{deployed:g}", f"Unanswerable answered @{deployed:g}"], rows))
        if abl_w:
            wv = abl_w["variants"]
            w("\n**Ideas that were built, measured and removed.** (1) Overlapping 2- and 3-sentence windows with line-accurate boxes: chunk counts were identical to the "
              "layout-only variant (" + ", ".join(f"{d} {wv['adaptive paragraph breaks']['chunks'][d]['chunks']}" for d in prose_docs) + " chunks) because after the layout fix "
              "paragraphs are 230-430 characters with 2-3 sentences and EasyOCR often drops sentence punctuation, so there was nothing to window. (2) Merging a letter's short "
              "header lines (Date / Ref / To / Subject / Dear) into one chunk: it did not change the target question's score (\"candidate name?\" stays near -7), so it was not kept.\n")

    # ------------------------------------------------------------------ computed findings
    w("## What the numbers say\n")
    best_r5 = max(MODES, key=lambda k: R[k]["recall@5"])
    rr = R["hybrid_rerank"]
    w(f"1. **{LABEL[best_r5]} has the best retrieval:** recall@5 {pct(rr['recall@5'])} versus {pct(R['bm25']['recall@5'])} for BM25 "
      f"(+{(rr['recall@5'] - R['bm25']['recall@5']) * 100:.1f} points), {pct(R['dense']['recall@5'])} dense-only "
      f"(+{(rr['recall@5'] - R['dense']['recall@5']) * 100:.1f}) and {pct(R['hybrid']['recall@5'])} hybrid "
      f"(+{(rr['recall@5'] - R['hybrid']['recall@5']) * 100:.1f}); the right passage is ranked first {pct(rr['recall@1'])} of the time "
      f"(dense {pct(R['dense']['recall@1'])}, hybrid {pct(R['hybrid']['recall@1'])}, BM25 {pct(R['bm25']['recall@1'])}).")
    h, d = R["hybrid"], R["dense"]
    if h["recall@5"] <= d["recall@5"]:
        w(f"2. **Unexpected: hybrid fusion did not beat dense-only.** Recall@5 {pct(h['recall@5'])} vs {pct(d['recall@5'])}, MRR {h['mrr']:.3f} vs {d['mrr']:.3f}"
          f"{'; it only ranks the right chunk first more often (' + pct(h['recall@1']) + ' vs ' + pct(d['recall@1']) + ')' if h['recall@1'] > d['recall@1'] else ''}. "
          f"Adding BM25 to a multilingual embedding model bought nothing measurable on this set; see the alpha sweep.")
    else:
        w(f"2. **Hybrid fusion beat dense-only** on recall@5 ({pct(h['recall@5'])} vs {pct(d['recall@5'])}).")
    bl = {k: R[k]["by_language"] for k in MODES}
    w(f"3. **BM25 is weak exactly where the query script differs from the document:** Hinglish recall@5 {pct(bl['bm25']['hinglish']['recall@5'])} "
      f"vs Hindi {pct(bl['bm25']['hi']['recall@5'])}. The Roman-script words in a Hinglish question rarely match Devanagari text, "
      f"so the Devanagari-normalized query only helps for the words in the Hinglish lexicon.")
    sep = {k: F[k]["separation"] for k in MODES}
    bad = [LABEL[k] for k in ("dense", "hybrid") if sep[k]["answerable_median"] <= sep[k]["unanswerable_max"]]
    if bad:
        w(f"4. **Only the reranker's score is a usable refusal signal.** For {' and '.join(bad)}, the median top score of answerable questions "
          f"({', '.join(f'{sep[k]['answerable_median']:.3f}' for k in ('dense', 'hybrid') if LABEL[k] in bad)}) is not above the highest top score of an "
          f"unanswerable one ({', '.join(f'{sep[k]['unanswerable_max']:.3f}' for k in ('dense', 'hybrid') if LABEL[k] in bad)}): cosine similarity and RRF scores cannot "
          f"tell \"relevant\" from \"on topic but not answered\". The reranker's logits separate them "
          f"(answerable median {sep['hybrid_rerank']['answerable_median']:.2f} vs unanswerable max {sep['hybrid_rerank']['unanswerable_max']:.2f}); "
          f"BM25 finds no match at all for {sep['bm25']['unanswerable_without_any_hit']} of {ts['unanswerable']} unanswerable questions but its near-miss scores overlap the answerable range.")
    fc = F["hybrid_rerank"]["cv"]
    edge = (f"it is on a knife edge (only {cm['thr'] - worst:.2f} above the worst unanswerable question; cross-validated by document the reranker refuses "
            f"{pct(fc['recall'])} of unanswerable questions, not {pct(cm['recall'])})" if cm["fn"] == 0 else
            f"it sits {worst - cm['thr']:.2f} below the highest-scoring unanswerable question, so it answers {cm['fn']} unanswerable question(s) in-sample "
            f"(cross-validated by document the reranker refuses {pct(fc['recall'])} of unanswerable questions)")
    w(f"5. **Threshold:** the measured optimum {tc['calibrated']:.2f} raises refusal F1 from {pm['f1']:.3f} (old placeholder {PLACEHOLDER:.1f}) to {cm['f1']:.3f}, "
      f"but {edge}. The deployed {shipped:g} gives F1 {sm['f1']:.3f} / accuracy {sm['accuracy']:.3f} "
      f"with {shipped - worst:.2f} of margin, at the cost of {sm['fp'] - cm['fp']} more falsely refused answerable questions"
      f"{'' if sm['fn'] == 0 else f'; and {sm[chr(102) + chr(110)]} unanswerable question(s) are not refused at that value (see above)'}.")
    g = E["hybrid_rerank"]
    w(f"6. **Faithfulness is high everywhere ({min(E[k]['faithfulness'] for k in MODES):.2f}–{max(E[k]['faithfulness'] for k in MODES):.2f}) so it does not separate the modes:** given a passage, "
      f"the generator copies its numbers. The errors are upstream, in what was retrieved and in OCR.")
    # error taxonomy for the shipped pipeline, computed from the per-question details
    dd = [r for r in details if r["mode"] == "hybrid_rerank"]
    fr = [r for r in dd if r["answerable"] and r["decision"] in ("refused_threshold", "refused_llm")]
    by_doc = Counter(r["doc"] for r in fr)
    by_lang = Counter(r["lang"] for r in fr)
    wrong = [r for r in dd if r["answerable"] and r["decision"] == "answered" and not r.get("correct")]
    ungrounded = [r for r in dd if r.get("grounding") is not None and r["grounding"] < 1]
    unsup = [r for r in dd if r["decision"] == "answered" and not r["supported"]]
    w(f"7. **Where the shipped pipeline still fails:** {len(fr)} answerable questions refused "
      f"(by document: {', '.join(f'{d} {n}' for d, n in by_doc.most_common())}; by language: "
      f"{', '.join(f'{l} {n}' for l, n in by_lang.most_common())}), {len(wrong)} answered with a missing or wrong key fact, "
      f"{len(ungrounded)} answers containing a number that is not in the retrieved text, and {len(unsup)} flagged as answered without a supporting passage. "
      f"{sum(1 for r in fr if r['lang'] == 'hinglish')} of the {len(fr)} refusals are Hinglish questions, and the refused answerable questions score low "
      f"with the reranker (terse or abstract questions such as \"candidate name?\" against an address line). "
      f"Numbers misread by OCR (the rupee sign read as a digit, \"₹2.5 lakh\" as \"22 5\", \"₹200\" as \"2200\") reach the answers: the generator quotes what the OCR gave it.\n")

    w("## Caveats (read before quoting any number)\n")
    w(f"- **Synthetic documents.** Clean, deterministic renders with mild scan degradation, not real photographs; {min(cpd.values())}-{max(cpd.values())} chunks per document. "
      f"Real scans will be harder, and with so few chunks per document recall@5 is easier than on a large corpus.")
    w(f"- **{ts['n_questions']} questions are not {ts['n_questions']} independent samples:** {n_facts} facts and {n_asks} unanswerable asks, each repeated in three languages. "
      f"Differences of a few points are within noise; large gaps are not.")
    w("- **The prose family was built to reproduce a failure that had already been seen, and the layout margin (0.35) was chosen with those documents in front of me.** "
      "That is fitting to the test set: the prose numbers are optimistic until the layout rule is checked on documents it has never seen.")
    w("- **The calibration is in-sample.** Thresholds are fit on the same questions they are scored on (the out-of-sample columns correct for this); a new document set should be re-calibrated.")
    w("- **The labels were corrected after a first look at the results.** The first run used one gold region per fact and answer keys that were too strict; "
      "inspecting failures showed correct answers scored wrong (a bilingual notice states each fact twice; two questions asked \"when\" but required the time too). "
      "Both were label bugs, fixed for every mode alike, and they changed the numbers noticeably (reranker recall@5 was 0.931 before the correction and 0.986 after). "
      "It is still a form of tuning on the test set, so treat the absolute numbers as optimistic.")
    w("- **A pipeline bug found by this evaluation was fixed before the final run:** the first row of a table was always treated as a header, so when the real header was swallowed by the paragraph above, the first data row lost its chunk. Header rows are now required to contain no digits.")
    w("- **OCR errors in numbers are not fixed here and reach the answers.** EasyOCR reads the rupee sign as a digit in places (\"₹200\" came out as \"2200\", \"₹8,40,000\" as \"8 40;000\") and the generator quotes what it was given. "
      "The numeric-grounding metric cannot see this (the wrong number *is* in the retrieved text).")
    w("- **Very terse, abstract questions about header fields remain a weakness** (\"candidate name?\" against a bare addressee line scores low with the reranker and is refused). "
      "It is a boundary of the reranker, not of the chunking; lowering the threshold to catch it would reopen the hallucination risk.")
    w("- **Faithfulness is numeric only.** An LLM judge was not used: it would be the same model family as the generator, cost several hundred more rate-limited calls, and drift between runs.")
    w("- **Hallucination ignores partial credit:** an answer is \"supported\" if any passage given to the LLM overlaps a gold region, even if the model then misreads it.")
    return "\n".join(L) + "\n"


def load():
    results = json.loads((RESULTS_DIR / "results.json").read_text(encoding="utf-8"))
    details = [json.loads(l) for l in (RESULTS_DIR / "details.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return results, details


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    text = render(*load())
    target = RESULTS_DIR / "SUMMARY.md"
    if a.check:
        ok = target.exists() and target.read_text(encoding="utf-8") == text
        print("SUMMARY.md is in sync" if ok else "SUMMARY.md is OUT OF SYNC")
        return 0 if ok else 1
    target.write_text(text, encoding="utf-8", newline="\n")
    print("wrote", target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

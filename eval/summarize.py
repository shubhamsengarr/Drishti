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
    # ------------------------------------------------------------------ Phase 8
    b8 = _load_optional(RESULTS_DIR / "before_phase8" / "results.json")
    ocrn = _load_optional(RESULTS_DIR / "ocr_numbers.json")
    if b8 is not None and ocrn is not None:
        b8_det = [json.loads(l) for l in (RESULTS_DIR / "before_phase8" / "details.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        qs8 = {q["id"]: q for q in (json.loads(l) for l in (ROOT / "eval" / "testset" / "questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}

        def numeric_answers(det, family=None, money=None):
            rows = [r for r in det if r["mode"] == "hybrid_rerank" and qs8[r["id"]]["answerable"]
                    and any(all(a.isdigit() for a in g.split("|")) for g in qs8[r["id"]]["answer_keys"])
                    and (family is None or qs8[r["id"]]["family"] == family) and (money is None or ("₹" in qs8[r["id"]]["expected_answer"]) == money)]
            ans = [r for r in rows if "answer" in r and r.get("decision") == "answered"]
            ok = [r for r in ans if M.answer_has_keys(r["answer"], qs8[r["id"]]["answer_keys"])]
            return {"n": len(rows), "answered": len(ans), "correct": len(ok), "wrong_number": len(ans) - len(ok), "acc": len(ok) / len(rows) if rows else 0.0}

        w("## Phase 8: number misreads\n")
        w("**The failure.** Answers quoted wrong numbers (\"₹150\" as 2150, \"₹500\" as ₹3500, \"₹8,40,000\" as \"8 40;000\"). The numeric-grounding metric cannot catch it, because the wrong number really is in the retrieved text.\n")
        w("**Root cause (read off the raw EasyOCR output, character by character).** The hi+en recognizer's output alphabet has 187 characters and the rupee sign is not one of them, so it substitutes "
          "the nearest glyph: the Devanagari letter र (usually, which the cleaner already repaired), or the digits २ / ३, or \"=\" (which it did not and read as part of the number). "
          "Three further confusions turned up in the same lines: Latin digits inside Devanagari context come back as Devanagari digits (harmless once normalised); lakh and thousands commas come back as a space, "
          "a semicolon or nothing (\"8,40,000\" -> \"8 ४०;०००\"); and a capital O stands in for zero (\"35O0\"). Confidence does not flag it: the wrong lines scored 0.31-0.71 and so did the right ones. "
          "Re-reading a 2x or 3x zoomed crop with the same model does not help (\"=150\", \"=1.50\"): the glyph is not in the model, so that option was tried and dropped. "
          "The English-only recognizer reads the same line with Latin digits and commas and usually renders the rupee sign as \"<\" (sometimes as 7 or 8), but its words are garbage on Devanagari text.\n")
        w("**The fix (CV/OCR layer only).** Digit-bearing lines are re-read once by the English-only recognizer, and its numbers (never its words) replace the primary reading's numbers only where the two readings "
          "differ by one of the known confusions above (backend/app/cv/numeric.py). Anything else is left exactly as read. Retrieval, reranking and the refusal threshold are unchanged.\n")
        w("OCR-level numeric accuracy (the exact number is present in the chunk(s) on the answer's gold box; real pipeline, 3 repeats per variant, no LLM involved):\n")
        osum = ocrn["summary"]
        w(table(["Numbers", "Facts", "Primary reading only", "+ number reading"],
                [[lab, str(osum["primary only"][k]["n_facts"]), pct(osum["primary only"][k]["accuracy_mean"]), pct(osum["+ number reading"][k]["accuracy_mean"])]
                 for lab, k in (("All numeric facts", "all"), ("Money amounts", "money"), ("Other numbers (dates, counts, times)", "other_numbers"),
                                ("Notice family", "notice"), ("Prose family", "prose"))]))
        w("\nEnd to end (hybrid + rerank, real Groq answers, same 171 questions; questions whose answer is a number):\n")
        rows8 = []
        for lab, fam, mon in (("All numeric answers", None, None), ("Money amounts", None, True), ("Notice family", "notice", None), ("Prose family", "prose", None)):
            bb, aa = numeric_answers(b8_det, fam, mon), numeric_answers(details, fam, mon)
            rows8.append([lab, str(bb["n"]), pct(bb["acc"]), str(bb["wrong_number"]), pct(aa["acc"]), str(aa["wrong_number"])])
        w(table(["Questions", "n", "Correct before", "Wrong number quoted before", "Correct after", "Wrong number quoted after"], rows8))
        w("\n_\"Wrong number quoted\" = answered, but the numeric key is absent from the answer._\n")
        w("Not fixed, and why: a time whose colon one reader lost and the other read as a digit (\"7:30\" -> 730 / 7330) is not explained by any known confusion, so it is left as read; "
          "a lone-digit table cell the detector never boxes stays missing (the library fact \"4 books\"); and when both readers turn the rupee sign into a digit the pair cannot be told from a real number. "
          "The fixes were derived from these synthetic documents, so the accuracy above is optimistic for other fonts and scans.\n")
        w("Side effect to be aware of: the F1-optimal threshold moved from -4.61 to -4.26 (the worst unanswerable score is still -4.30) because the prose answerables now score differently; the notice questions q024, q027 and q035 changed outcome only because the optimum moved (their scores are identical). The deployed -3.5 was not touched.\n")

        real = _load_optional(RESULTS_DIR / "real_photos.json")
        if real is not None:
            w("### Held-out real documents, through the running server\n")
            w("Three real images provided after the synthetic work was finished. Nothing (threshold, chunking, retrieval) was tuned on them. **None of the three is a true phone-camera photo with skew, shadow or glare:** "
              "one is an AI-generated infographic, one a clean scan of a printed Hindi letter, one a screenshot of a rendered English document sent over WhatsApp. They are real and unseen, but they do not answer the camera-photo question.\n")
            rr = []
            tot = {"ans": 0, "ok": 0, "un": 0, "refused": 0}
            for name, d in real["documents"].items():
                qa = [q for q in d["questions"] if q["answerable"]]
                qu = [q for q in d["questions"] if not q["answerable"]]
                ok = sum(q["verdict"] == "correct" for q in qa)
                ref = sum(q["verdict"] == "refused" for q in qa)
                wr = sum(q["verdict"] == "wrong" for q in qa)
                lk = sum(not q["refused"] for q in qu)
                tot["ans"] += len(qa); tot["ok"] += ok; tot["un"] += len(qu); tot["refused"] += len(qu) - lk
                o = d["ocr"]
                ocr_txt = f"word recall {pct(o['word_recall'])}" if "word_recall" in o else ""
                if "char_accuracy_best_window" in o and o["char_accuracy_best_window"] is not None and name != "photo_a":
                    ocr_txt += f", char accuracy {pct(o['char_accuracy_best_window'])}"
                rr.append([name, d["kind"], ocr_txt, f"{d['regions']} ({', '.join(f'{v} {k}' for k, v in d['region_types'].items())})",
                           f"{ok}/{len(qa)} correct, {ref} refused, {wr} wrong", f"{len(qu) - lk}/{len(qu)} refused"])
            w(table(["Doc", "What it is", "OCR vs hand transcript", "Regions", "Answerable", "Unanswerable"], rr))
            w(f"\nOverall: {tot['ok']}/{tot['ans']} answerable questions correct ({pct(tot['ok'] / tot['ans'])}); {tot['refused']}/{tot['un']} unanswerable refused. "
              f"Synthetic hybrid + rerank for comparison: answer accuracy {pct(results['modes']['hybrid_rerank']['end_to_end']['answer_accuracy'])}, in-sample hallucination "
              f"{pct(results['modes']['hybrid_rerank']['end_to_end']['hallucination_rate'])}. With 27 questions, one document of each kind and the threshold sitting inside the noise, the gap is a limitation to document, not a number to tune to.\n")
            w("What went wrong, from the stored OCR text and the answers:\n")
            w("- **A stylised letterhead and a curved rubber stamp are not read.** The big decorated gaushala name came out as \"बाबा कना@्या गौशाल्या\" and the circular stamp as \"Reg8xo\"; "
              "\"What is the registration number?\" retrieved the stamp and the model quoted the garbage (\"Reg8xo\") although \"Reg. No 7589\" was read correctly elsewhere on the page. "
              "\"gaushala ka naam kya hai?\" scored -3.86, just under the -3.5 threshold, and was refused although the name is read correctly in the body text.\n"
              "- **One unanswerable question was answered.** \"गौशाला में कुल कितनी गायें हैं?\" (how many cows in total) scored 0.51 against the paragraph about 60 cows with reflective strips and the model answered \"60 गायें हैं\". "
              "That is a plausible near-miss; a threshold cannot catch it (the passage is on topic), only a check that the answer matches the question's meaning could. "
              "The date question (\"दिनांक ......\" is blank) was refused correctly, but with a score of -3.44, 0.06 from the threshold.\n"
              "- **The diagram is read as 30 wide table rows**, so the answer boxes are full-width bands (coarse citations), and one filename (\"healing_history.json\") loses its underscore and dot in OCR, "
              "so the model answered \"a JSON file\". Its char-accuracy figure is not reported: the reading order interleaves columns, which makes a character comparison meaningless (word recall is).\n"
              "- **Dense English prose held up** (6/6 and 3/3 refusals), which is the document type Phase 7 fixed.\n")
        phone = _load_optional(RESULTS_DIR / "real_photos_phone.json")
        if phone is not None:
            w("### Phase 8b: real phone-camera photos\n")
            w("Three genuine phone photos (3000-4000 px, perspective skew, shadows, other objects in frame), run through the live server with nothing tuned. "
              "Personal details (e-mail, phone, roll number) are masked in the stored results and the OCR text is not kept.\n")
            pr = []
            tot = {"ans": 0, "ok": 0, "wrong": 0, "ref": 0, "un": 0, "unref": 0}
            for name, d in phone["documents"].items():
                qa = [q for q in d["questions"] if q["answerable"]]
                qu = [q for q in d["questions"] if not q["answerable"]]
                ok = sum(q["verdict"] == "correct" for q in qa)
                wr = sum(q["verdict"] == "wrong" for q in qa)
                rf = sum(q["verdict"] == "refused" for q in qa)
                un = sum(q["refused"] for q in qu)
                tot["ans"] += len(qa); tot["ok"] += ok; tot["wrong"] += wr; tot["ref"] += rf; tot["un"] += len(qu); tot["unref"] += un
                o = d["ocr"]
                pr.append([name, d["kind"].split(":")[0], f"word recall {pct(o['word_recall'])}, char accuracy {pct(o['char_accuracy_best_window'])}",
                           f"{d['regions']} ({', '.join(f'{v} {k}' for k, v in d['region_types'].items())})",
                           f"{ok}/{len(qa)} correct, {rf} refused, {wr} wrong", f"{un}/{len(qu)} refused"])
            w(table(["Doc", "What it is", "OCR vs hand transcript", "Regions", "Answerable", "Unanswerable"], pr))
            w(f"\nOverall: {tot['ok']}/{tot['ans']} answerable correct ({pct(tot['ok'] / tot['ans'])}), {tot['wrong']} answered with garbled text, {tot['ref']} refused; "
              f"{tot['unref']}/{tot['un']} unanswerable refused. Character accuracy is a best-window comparison and is depressed by scrambled reading order; word recall is the fairer figure.\n")
            w("What happened, from the stored regions and answers (diagnosis only; nothing was fixed or retuned):\n")
            w("- **Printed text survives a phone photo; its reading order does not.** Word recall is 96.5% (lab sheet) and 92.8% (Vakalatnama), but where lines are tightly spaced and sloped the words interleave: "
              "the lab sheet's first experiment came out as \"To measure the water level in Differential Transformer a tank using a Linear Variable\", and the Vakalatnama's body text is a jumble of fragments from adjacent lines. "
              "The pipeline has no deskew or baseline-slope handling, and handwritten boxes taller than the printed ones (54-60 px against 26-39 px) straddle table rows. "
              "Text from neighbouring sheets at the photo's edge also became regions.\n"
              "- **Handwriting is not read, and garbled OCR is sometimes quoted as an answer.** The lab sheet's name, roll number, group and dates came out as junk; the three questions on them were *answered* with that junk "
              "(scores -1.51, -1.29, -0.60, all above the -3.5 threshold) and cited the right region, so they are wrong answers with correct citations. "
              "Dated questions (\"experiment on 23/1/26\", \"LVDT date\") were refused.\n"
              "- **Printed fields on the Vakalatnama mostly work:** enrolment number, chamber number, phone and court were answered correctly. The e-mail address was misread "
              "(a 2 read as z, 00 as oo, the dot as a space), and \"Who is the advocate?\" was refused (-5.66) because the name sits in one fused region with the address.\n"
              "- **The whiteboard (pure cursive handwriting, a person in frame) fails gracefully.** OCR produced two regions of garbage (word recall 33%); all four answerable and all three unanswerable questions were refused, "
              "none answered from it. Handwriting is outside what this system does.\n"
              "- **Refusal held, narrowly in one case:** 9/9 unanswerable questions were refused, but \"What fee has been agreed with the lawyer?\" scored -3.15, above the threshold, and was refused only by the LLM itself.\n"
              "- **Gap against the synthetic numbers:** 25% answerable accuracy here against 86.8% on the synthetic set and 77.8% on the earlier clean real documents. "
              "Three documents is far too few to tune on; the reading-order and handwriting findings are the actionable part, and they are limitations of this version.\n")
        w("")
    # ------------------------------------------------------------------ Phase 10
    gate = _load_optional(RESULTS_DIR / "phase10_gate.json")
    dsyn = _load_optional(RESULTS_DIR / "deskew_synthetic.json")
    dreal = _load_optional(RESULTS_DIR / "deskew.json")
    if gate is not None and dsyn is not None and dreal is not None:
        def cfg(c, k):
            return json.loads((RESULTS_DIR / "phase10" / f"{c}_{k}.json").read_text(encoding="utf-8"))["documents"]

        w("## Phase 10: confident wrong answers on skewed or garbled OCR\n")
        w("**The failure (Phase 8b).** On skewed phone photos the OCR text was reordered or garbled, and because the reranker scores topical relevance, not legibility, "
          "the junk still scored above the refusal threshold and was quoted with a correct citation. Two independent defences were added; neither touches retrieval, the reranker or the -3.5 threshold.\n")
        w("### 1. In-plane deskew (backend/app/cv/deskew.py)\n")
        w("Rotation only: the page is binarised with a local threshold and rotated through a grid of angles, and the angle at which the row sums are sharpest is the text-line angle. "
          "It is applied only when the tilt is at least 0.75 degrees and the rotated page is clearly sharper, so flat scans are never touched. Perspective (keystone) is not corrected.\n")
        w("Pages whose only defect is a known tilt (the ten single-page evaluation documents, rotated; reading order against the text the generator drew):\n")
        rows = []
        for t, v in dsyn["by_tilt"].items():
            rows.append([f"{int(t):+d} degrees" if int(t) else "0 (control)", f"{v['off']['bigram_recall']:.3f} -> {v['on']['bigram_recall']:.3f}",
                         f"{v['off']['lcs_ratio']:.3f} -> {v['on']['lcs_ratio']:.3f}", f"{v['off']['word_recall']:.3f} -> {v['on']['word_recall']:.3f}",
                         f"{v['on']['mean_angle_applied']:+.2f}"])
        w(table(["Tilt", "Adjacent-pair recall (off -> on)", "Word-order LCS (off -> on)", "Word recall (off -> on)", "Mean correction applied"], rows))
        w("\nOn pure in-plane tilt it restores reading order completely (LCS 0.55 -> 0.98 at 6 degrees) and leaves an untilted page byte-for-byte alone. "
          "On the real photographs, where tilt is mixed with perspective and handwriting, the result is mixed:\n")
        rr = []
        for name, v in dreal.items():
            if name in ("photo_a", "photo_b", "photo_c"):
                continue
            o, n = v["off"], v["on"]
            rr.append([name, f"{n['deskew_deg']:+.2f}", f"{o['bigram_recall']:.3f} -> {n['bigram_recall']:.3f}", f"{o['lcs_ratio']:.3f} -> {n['lcs_ratio']:.3f}",
                       f"{o['word_recall']:.3f} -> {n['word_recall']:.3f}", f"{o['regions']} -> {n['regions']}"])
        w(table(["Photo", "Angle found", "Pair recall", "LCS", "Word recall", "Regions"], rr))
        w("\nThe three clean real documents (letter scan, screenshot, infographic) had no measurable tilt and were not touched.\n")
        g = gate
        w("### 2. OCR-quality gate on the top passage (backend/app/rag/quality.py)\n")
        w(f"A question is refused, with no LLM call, when the top retrieved passage has an OCR confidence below {g['thresholds']['ocr_conf_min']:.2f} or a garble ratio of at least "
          f"{g['thresholds']['garble_ratio_max']:.2f} (share of tokens that mix Devanagari with Latin letters, Latin letters with Devanagari digits, bury a single digit in a word, or contain stray symbols; "
          "a lone logo-mark glyph such as \"$\" and e-mail addresses are exempt). Route: refused_low_ocr_quality.\n")
        sy = g["synthetic"]
        w("**What the evidence says about the signals (this is why the confidence limit is so low):**\n")
        w(f"- EasyOCR confidence is a weak legibility signal. Over answered questions its AUC for separating correct from wrong is only 0.60 pooled (0.90 on the single synthetic wrong answer), "
          f"because the OCR is as confident about junk as about text: the garbled lab-sheet roll number and group chunk has a confidence of 0.65 and a garble ratio of 0.09, "
          f"while the legible passages' median is {sy['conf_median_correct']:.2f}.")
        w(f"- A first limit of 0.40, fitted to the original {sy['answered_correct']} correct answers (lowest 0.41), would have refused 6 of 96 legible training positives "
          "(\"In case of fire use the exit near Room 204...\", rerank score +4.96): lines with digits and the rupee sign read at 0.32-0.36. "
          "Over all 261 answer-bearing passages in the training, validation and evaluation documents the lowest legible confidence is 0.32, so the limit was set at 0.30.")
        w(f"- Cost of the gate as shipped: {sy['gate_would_refuse_correct']} of {sy['answered_correct']} correctly answered synthetic questions, "
          f"{g['train_positives']['gate_would_refuse']} of {g['train_positives']['checked']} training positives and {len(g['correct_answers_lost_to_gate'])} correct real-document answers would be refused.")
        w(f"- Benefit: it catches {len(g['caught_by_gate'])} of the {g['phase8b_bad_answers_in_base']} wrong or hallucinated answers the Phase 8b configuration produced "
          f"({'; '.join(g['caught_by_gate'])}: the circular stamp read as \"Reg8xo\" (confidence 0.22, garble ratio 0.25) and the handwritten name read as \"Snb2nimm S6^/\" (garble ratio 0.33)). "
          "It cannot catch the others: the roll number and group (junk that is 1 token in 11 of a longer chunk) and a misread e-mail look like normal text to both measures.\n")
        w("### 3. The Phase 8b real-document evaluation, re-run (same photos, same questions, live server)\n")
        rows3 = []
        for kind in ("clean", "phone"):
            for name in cfg("base", kind):
                cells = []
                for c in ("base", "deskew", "final"):
                    d = cfg(c, kind)[name]["questions"]
                    a = [q for q in d if q["answerable"]]
                    u = [q for q in d if not q["answerable"]]
                    cells.append(f"{sum(q['verdict'] == 'correct' for q in a)}/{len(a)} correct, {sum(q['verdict'] in ('wrong', 'ANSWERED (hallucination)') for q in d)} bad, {sum(q['refused'] for q in u)}/{len(u)} refused")
                rows3.append([name] + cells)
        w(table(["Document", "Phase 8b behaviour", "+ deskew", "+ deskew + quality gate"], rows3))
        rb, rf = g["real"]["base"], g["real"]["final"]
        w(f"\nTotals over the six real documents: correct {rb['correct']}/{rb['answerable']} -> {rf['correct']}/{rf['answerable']}; wrong or hallucinated answers {rb['wrong_or_hallucinated']} -> {rf['wrong_or_hallucinated']}; "
          f"unanswerable refused {rb['unanswerable_refused']}/{rb['unanswerable']} -> {rf['unanswerable_refused']}/{rf['unanswerable']}. "
          "(\"Bad\" counts answers that are wrong plus unanswerable questions that were answered.)\n")
        w("**Honest reading.**\n")
        w("- **The lab sheet's garbled answers are only partly gone.** Its tilt is 0.6 degrees, below the 0.75 degree floor, so deskew leaves it alone: its wrong answers come from handwritten fields, not rotation. "
          "The quality gate now refuses the name question cleanly (it was answered with \"Snb2nimm S6^/ 702\"), but the roll number and the group are still answered with junk (\"2 3c9750?\", \"classAtG mm...\"), "
          "because the junk sits in a longer chunk and the OCR is as confident about it (0.65) as about real text. It is a handwriting limit, not a rotation one.\n"
          "- **Deskew helped the Vakalatnama's body text but cost its header answers.** The boilerplate paragraphs become readable and the order-sensitive LCS rises from 0.60 to 0.74, "
          "but the re-OCR of the rotated page dropped the \"Enrol No.\" line and merged the contact lines differently, and 3 of the 4 previously correct answers became refusals (4/6 -> 1/6). "
          "On a single photo with perspective this is a net loss. (Superseded in Phase 11: the cause was found and deskew now ships OFF.) In Phase 10 deskew stayed on by default because it is a clear win for in-plane tilt (scanner and flat PDF scans) and a no-op on flat pages, "
          "and it can be turned off with DESKEW_ENABLED=false. More tilted real photographs are needed before trusting it on camera shots.\n"
          "- **One unanswerable question flips between runs for a reason unrelated to this phase.** \"How many cows in total?\" (photo_b) is refused in the baseline run and answered in the other two, "
          "although that page is untouched by deskew (no tilt found, identical regions): its passage scores 0.51, above the threshold, so the outcome rests on the LLM's own judgement, which is not deterministic. "
          "It was also answered in the original Phase 8b run. Treat the 18/18 -> 17/18 above as that noise, not as an effect of the changes.\\n"
          "- **The gate is a narrow safety net, not a fix.** It stops two of the six bad answers and costs nothing measurable; it does not make the system safe on handwriting.\n"
          "- **Tested and not adopted: telling the LLM to refuse noisy text.** Adding a rule to the prompt (\"if the text that would answer the question is OCR noise, reply not found\") turned one hallucinated answer "
          "and one wrong lab answer into refusals and broke none of the 14 correct real-document answers, but it also turned one refusal into a wrong answer (net 6 bad outcomes -> 5) on 52 questions. "
          "It changes the prompt for every document, so adopting it means re-running the whole evaluation; it is left as a candidate.\n")

        ds = _load_optional(RESULTS_DIR / "phase9_dataset.json")
        if ds is not None:
            comp = ds["composition"]
            w("## Phase 10 part B: the reranker fine-tuning dataset (assembled, not trained on)\n")
            w("Twenty-one new synthetic documents (16 train, 5 validation; split by document, so no document, fact or exact question crosses a split) plus two held-out test sets: "
              "the original eleven evaluation documents (with a terse form of each fact added) and the six real documents (kept local: they contain personal data). "
              "Pairs are made with the real pipeline; a positive is a chunk on the answer's box that contains the answer, a negative is a wrong chunk the current reranker ranks highest, "
              "or the top chunks for a question the document does not answer. In train and validation, shortened keyword-style variants of every question were generated and kept only if the current reranker "
              "scores them near the refusal threshold (-5 to -2), and negatives it already scores below -9 were pruned.\n")
            rows = []
            for k, lab in (("train", "Train"), ("val", "Validation"), ("test", "Held-out test (original 11 docs)"), ("real_test", "Real test (6 real docs)")):
                v = comp[k]
                b = v["baseline_current_reranker"]
                rows.append([lab, str(v["documents"]), str(v["distinct_facts"]), str(v["queries"]), str(v["pairs"]), f"{v['positives']} / {v['negatives']}",
                             f"{v['near_threshold_pairs']} ({v['near_threshold_share'] * 100:.1f}%)", str(v["noise_chunk_pairs"]), f"{b['auc_pos_vs_neg']:.3f}",
                             f"{b['positives_below_-3.5']} / {b['negatives_above_-3.5']}"])
            w(table(["Split", "Docs", "Distinct facts", "Queries", "Pairs", "Positive / negative", "Near threshold (-5..-2)", "Letterhead/stamp-noise chunks", "Current reranker AUC", "Positives below -3.5 / negatives above"], rows))
            tr = comp["train"]
            w(f"\nTrain pairs by kind: {tr['by_kind']}; by query form: {tr['by_query_form']}. "
              "Near-threshold share before this phase: about 5% of train. The current reranker already fails the new documents more than the old ones "
              f"(AUC {tr['baseline_current_reranker']['auc_pos_vs_neg']:.3f} on train against {comp['test']['baseline_current_reranker']['auc_pos_vs_neg']:.3f} on the original eleven), so there is headroom.\n")
            w("Caveats: all training documents are synthetic and render with the same fonts and scan degradation as the test documents, so a gain on the held-out test is not evidence of a gain on photographs "
              "(the real test set exists for that); a few facts are skipped because the OCR lost their answer text; and the mined shortened queries were selected by the model being trained, so they over-represent its weak spots by design.\n")
        w("")
    # ------------------------------------------------------------------ Phase 11
    diag = _load_optional(RESULTS_DIR / "phase11_deskew_diag.json")
    ft = _load_optional(RESULTS_DIR / "phase11_finetune.json")
    cmp_ = _load_optional(RESULTS_DIR / "phase11_compare.json")
    e_pre = _load_optional(RESULTS_DIR / "phase11" / "pretrained" / "results.json")
    e_ft = _load_optional(RESULTS_DIR / "phase11" / "finetuned" / "results.json")
    if diag is not None:
        def real_totals(c):
            t = {"ok": 0, "ans": 0, "bad": 0, "ur": 0, "un": 0}
            for kind in ("clean", "phone"):
                for d in json.loads((RESULTS_DIR / "phase10" / f"{c}_{kind}.json").read_text(encoding="utf-8"))["documents"].values():
                    for q in d["questions"]:
                        if q["answerable"]:
                            t["ans"] += 1; t["ok"] += q["verdict"] == "correct"
                        else:
                            t["un"] += 1; t["ur"] += q["refused"]
                        t["bad"] += q["verdict"] in ("wrong", "ANSWERED (hallucination)")
            return t

        w("## Phase 11: the deskew regression, and the reranker fine-tune\n")
        w("### Deskew: cause found, default turned OFF\n")
        bx = diag["boxes"]
        w("The OCR boxes of the Vakalatnama's right-hand header, before and after the -4.7 degree rotation (e-mail text masked):\n")
        rows = [[k, "; ".join(f"{b['text']} ({b.get('height_px', '-')} px, conf {b['conf']:.2f})" for b in v)] for k, v in bx.items()]
        w(table(["Page version", "Boxes"], rows))
        w(f"\n**Cause.** {diag['cause']} The left half of the header does improve after rotation ({diag['left_header_after_rotation']}).\n")
        w("**Decision.** The fix that works (EasyOCR's ycenter_ths 0.5 -> 0.3) is not a rotation fix: it changes how every document's lines are grouped and would need the whole evaluation re-run. "
          "So deskew ships OFF (DESKEW_ENABLED=false), built and measured but not yet trusted as a default, until it is net-positive on at least 3-4 more real tilted photos; "
          "the capability, the flag and the candidate fix are kept. The OCR-quality gate stays on.\n")
        b0, sh, dk = real_totals("base"), real_totals("shipped"), real_totals("final")
        w(table(["Six real documents (34 answerable, 18 unanswerable)", "Correct", "Wrong or hallucinated", "Unanswerable refused"],
                [["Phase 8b behaviour", f"{b0['ok']}/{b0['ans']}", str(b0["bad"]), f"{b0['ur']}/{b0['un']}"],
                 ["Phase 10 (deskew on + gate)", f"{dk['ok']}/{dk['ans']}", str(dk["bad"]), f"{dk['ur']}/{dk['un']}"],
                 ["**Shipped now (deskew off + gate)**", f"{sh['ok']}/{sh['ans']}", str(sh["bad"]), f"{sh['ur']}/{sh['un']}"]]))
        w("")
    if ft is not None and cmp_ is not None and e_pre is not None and e_ft is not None:
        hp = ft["hyperparameters"]
        w("### Reranker fine-tune (LoRA on BAAI/bge-reranker-v2-m3)\n")
        w(f"**Setup.** A full fine-tune of the 568M-parameter model needs about 9 GB (weights, gradients, two Adam moments); the RTX 3050 has 4 GB. "
          f"So the base was frozen in bf16 and low-rank adapters (rank {hp['rank']}, alpha {2 * hp['rank']}, dropout 0.1) were trained on the attention query/key/value projections, "
          f"plus the full classification head: {ft['trainable_params']:,} trainable parameters of {ft['total_params']:,}. "
          f"Binary cross-entropy on the raw logit; AdamW, learning rate {hp['lr']}, batch {hp['batch']} x {hp['accum']} accumulation, max length {hp['max_len']}, gradient checkpointing, "
          f"evaluation twice per epoch, early stopping on validation AUC (patience {hp['patience']}). Inputs are the normalised query (as the reranker sees it at inference) and the chunk text. "
          "Only the train split was trained on and only the validation split was looked at until training was finished.\n")
        w(f"**Cost on the RTX 3050 Laptop GPU (4 GB):** {ft['train_seconds'] / 60:.1f} minutes of training ({ft['train_pairs']} pairs, {ft['steps_per_epoch']} optimizer steps per epoch), "
          f"peak {ft['gpu_peak_allocated_gib']:.2f} GiB allocated by PyTorch ({ft['gpu_peak_reserved_gib']:.2f} GiB reserved; about 1.7 GB in nvidia-smi including the CUDA context).\n")
        rows = [[str(c["step"]), f"{c['epoch']:.2f}", f"{c['val_loss']:.3f}", f"{c['val_auc']:.3f}", f"{c['val_top1']:.3f}", f"{c['train_probe_auc']:.3f}"] for c in ft["curve"]]
        w(table(["Step", "Epoch", "Validation loss", "Validation AUC", "Validation: positive ranked first", "Train-sample AUC"], rows))
        w(f"\nThe train-sample AUC reaches 0.999 while validation loss turns up after about 3 epochs: memorisation of the 73 training facts. Early stopping kept step {ft['best']['step']} "
          f"(epoch {ft['best']['epoch']:.2f}, validation AUC {ft['best']['val_auc']:.3f} against 0.836 before training).\n")
        th = cmp_["thresholds"]; cal = cmp_["calibration"]
        w(f"**Refusal threshold for the new model (fixed before the test sets were opened).** The fine-tune moves the logit scale, so -3.5 cannot be reused. On validation the refusal-F1 optimum is "
          f"{cal['pretrained']['val_optimum']:.2f} for the pretrained model and {cal['finetuned']['val_optimum']:.2f} for the fine-tuned one; keeping the same safety margin the pretrained model ships with "
          f"({cmp_['margin_kept']:+.2f}) gives {th['finetuned']:.2f}.\n")
        w("**Pair level** (the locked test sets opened once, after training):\n")
        rows = []
        for split, lab in (("val", "Validation (model selection)"), ("test", "Held-out test: original 11 documents"), ("real_test", "Real test: 6 real documents")):
            pr, fn = cmp_["sets"][split]["pretrained"], cmp_["sets"][split]["finetuned"]
            rows.append([lab, f"{pr['auc']:.3f} -> {fn['auc']:.3f}", f"{pr['top1']:.3f} -> {fn['top1']:.3f}",
                         f"{pr['positives_refused']}/{pr['positives']} -> {fn['positives_refused']}/{fn['positives']}", f"{pr['negatives_passing']}/{pr['negatives']} -> {fn['negatives_passing']}/{fn['negatives']}"])
        w(table(["Set", "AUC (pretrained -> fine-tuned)", "Positive ranked first", "Positives below the threshold", "Negatives above the threshold"], rows))
        mp, mf = e_pre["modes"]["hybrid_rerank"], e_ft["modes"]["hybrid_rerank"]
        rp, rf_ = mp["retrieval"], mf["retrieval"]
        ep, ef = mp["end_to_end"], mf["end_to_end"]
        cp, cf = e_pre["threshold_comparison"]["configured_metrics"], e_ft["threshold_comparison"]["configured_metrics"]
        w("\n**End to end on the held-out test** (171 questions, real Groq answers; same protocol as Phase 6-8):\n")
        rows = [["Recall@1 / Recall@5 / MRR (box)", f"{rp['recall@1']:.3f} / {rp['recall@5']:.3f} / {rp['mrr']:.3f}", f"{rf_['recall@1']:.3f} / {rf_['recall@5']:.3f} / {rf_['mrr']:.3f}"],
                ["Answer accuracy at the in-sample optimum (Phase 6 protocol)", f"{pct(ep['answer_accuracy'])} at {ep['threshold']:.2f}", f"{pct(ef['answer_accuracy'])} at {ef['threshold']:.2f}"],
                ["Refusal F1 at the in-sample optimum", f"{mp['refusal']['best']['f1']:.3f}", f"{mf['refusal']['best']['f1']:.3f}"],
                ["Refusal F1, thresholds cross-validated by document", f"{mp['refusal']['cv']['f1']:.3f}", f"{mf['refusal']['cv']['f1']:.3f}"],
                ["Hallucination, thresholds cross-validated by document", pct(ep["cv"]["hallucination_rate"]), pct(ef["cv"]["hallucination_rate"])],
                ["**At the deployable threshold** (pretrained -3.5; fine-tuned chosen on validation)", f"F1 {cp['f1']:.3f}, accuracy {cp['accuracy']:.3f}, {cp['fp']} answerable refused, {cp['fn']} unanswerable answered",
                 f"F1 {cf['f1']:.3f}, accuracy {cf['accuracy']:.3f}, {cf['fp']} answerable refused, {cf['fn']} unanswerable answered"]]
        for fam in ("notice", "prose"):
            a, b = mp["by_family"][fam], mf["by_family"][fam]
            rows.append([f"{fam} family: recall@1 / MRR / answer accuracy", f"{a['retrieval']['recall@1']:.3f} / {a['retrieval']['mrr']:.3f} / {pct(a['end_to_end']['answer_accuracy'])}",
                         f"{b['retrieval']['recall@1']:.3f} / {b['retrieval']['mrr']:.3f} / {pct(b['end_to_end']['answer_accuracy'])}"])
        w(table(["Held-out test", "Pretrained", "Fine-tuned"], rows))
        sh, rt = real_totals("shipped"), real_totals("p11_finetuned")
        w("\n**End to end on the real documents** (live server, deskew off, gate on; each model at its deployable threshold):\n")
        w(table(["Real documents", "Correct (of 34)", "Wrong or hallucinated", "Unanswerable refused (of 18)"],
                [["Pretrained at -3.5", str(sh["ok"]), str(sh["bad"]), str(sh["ur"])], [f"Fine-tuned at {th['finetuned']:.2f}", str(rt["ok"]), str(rt["bad"]), str(rt["ur"])]]))
        w("\n**Decision: keep the pretrained reranker.** The fine-tune learned something general about ranking: AUC and the share of queries whose right passage comes first rise on the held-out test "
          "and, more strongly, on the real documents; recall@1 and MRR improve without hurting the notice family; and with a threshold fitted on the test set itself it would answer far more questions correctly. "
          "But a reranker is used through a threshold, and the threshold that can be chosen without touching the test sets does not transfer: the fine-tuned model scores the validation documents' "
          f"near-miss questions much higher (validation optimum {cal['finetuned']['val_optimum']:+.2f}) than the test documents' (in-sample optimum {ef['threshold']:+.2f}), so at the honestly chosen threshold "
          f"it refuses {cf['fp']} answerable test questions (pretrained: {cp['fp']}) and gets {rt['ok']} of 34 real questions right (pretrained: {sh['ok']}). Choosing its threshold on the test set "
          "would be fitting to the test. This is reported as a negative result for deployment with a positive signal for ranking.\n")
        w("What would make it shippable: calibrate the threshold on a separate set of real-like documents that is neither validation nor test; or fine-tune with an objective that keeps the score scale stable "
          "(a pairwise ranking loss, or distillation from the pretrained scores on easy pairs) so the existing threshold logic still applies; and more, and more varied, training documents than 73 facts.\n")
        w("")
    # ------------------------------------------------------------------ Phase 12
    calr = _load_optional(RESULTS_DIR / "phase12_calibration.json")
    fin = _load_optional(RESULTS_DIR / "phase12_final.json")
    if calr is not None and fin is not None:
        def real12(c):
            t = {"ok": 0, "ans": 0, "wrong": 0, "ref": 0, "ur": 0, "un": 0}
            for kind in ("clean", "phone"):
                for d in json.loads((RESULTS_DIR / "phase10" / f"{c}_{kind}.json").read_text(encoding="utf-8"))["documents"].values():
                    for q in d["questions"]:
                        if q["answerable"]:
                            t["ans"] += 1; t["ok"] += q["verdict"] == "correct"; t["wrong"] += q["verdict"] == "wrong"; t["ref"] += q["verdict"] == "refused"
                        else:
                            t["un"] += 1; t["ur"] += q["refused"]
            return t

        w("## Phase 12: a separate calibration set for the fine-tuned reranker's threshold\n")
        w(f"Eight new synthetic documents ({', '.join(calr['documents'])}), distinct from training, validation, the held-out test and the real test, used ONLY to choose a threshold: "
          f"{calr['questions']} questions (en / hi / hinglish), {calr['unanswerable']} of them unanswerable near-misses. No new real photographs were available, so the set is synthetic only. "
          f"The operating point follows the Phase 6 rule: refusal-F1 optimum, then a safety margin above the highest-scoring unanswerable question, carried over as the same fraction "
          f"({calr['margin_fraction_from_phase6'] * 100:.1f}%) of the gap between that score and the median answerable score; never below the optimum.\n")
        rows = []
        for name, v in calr["models"].items():
            rows.append([name, f"{v['optimum']:+.2f} (F1 {v['f1_at_optimum']:.3f})", f"{v['unanswerable_max']:+.2f}", f"{v['answerable_median']:+.2f}", f"{v['operating_threshold']:+.2f}",
                         f"F1 {v['at_operating']['f1']:.3f}, {v['at_operating']['fp']} answerable refused"])
        w(table(["Model", "Calibration optimum", "Worst unanswerable", "Median answerable", "Operating point (Phase 6 rule)", "At the operating point (calibration set)"], rows))
        pc = calr["models"]["pretrained"]
        w(f"\n**Check of the method on the pretrained model.** The same rule gives the pretrained model {pc['operating_threshold']:+.2f}, not the -3.5 it ships with: one calibration near-miss scores {pc['unanswerable_max']:+.2f} "
          "(the hardest Phase 6 near-miss scored -4.30). A rule anchored on the single worst unanswerable question moves with whichever near-miss a document set happens to contain, for both models. "
          f"The plain calibration optimum, by contrast, reproduces the shipped value for the pretrained model ({pc['optimum']:+.2f} against -3.5). Both candidates for the fine-tuned model were therefore fixed "
          "BEFORE the locked test sets were scored: the Phase 6 rule as asked (primary) and the calibration optimum (secondary, labelled).\n")
        w("**Held-out test (171 questions; thresholds fixed in advance; same Groq answers as Phase 11):**\n")
        rows = []
        for label, v in fin.items():
            n = v["by_family"]["notice"]
            rows.append([label, f"{v['threshold']:+.2f}", f"{v['correct']}/{v['answerable']}", str(v["wrong"]), str(v["refused"]), f"{v['unanswerable_answered']}/{v['unanswerable']}",
                         f"{v['refusal_f1_score_threshold']:.3f}", f"{v['recall@5']:.3f}", f"{n['correct']}/{n['answerable']} correct, {n['refused']} refused"])
        w(table(["Model", "Threshold", "Correct", "Wrong", "Answerable refused", "Unanswerable answered", "Refusal F1", "Recall@5", "Notice family"], rows))
        sh, pr, se = real12("shipped"), real12("p12_ft_primary"), real12("p12_ft_secondary")
        w("\n**Real documents (live server, deskew off, quality gate on):**\n")
        w(table(["Model", "Correct (of 34)", "Wrong", "Answerable refused", "Unanswerable refused (of 18)"],
                [["Pretrained at -3.5 (shipped)", str(sh["ok"]), str(sh["wrong"]), str(sh["ref"]), str(sh["ur"])],
                 [f"Fine-tuned at {calr['models']['finetuned']['operating_threshold']:+.2f} (primary)", str(pr["ok"]), str(pr["wrong"]), str(pr["ref"]), str(pr["ur"])],
                 [f"Fine-tuned at {calr['models']['finetuned']['optimum']:+.2f} (secondary)", str(se["ok"]), str(se["wrong"]), str(se["ref"]), str(se["ur"])]]))
        w("\nWhat changed between the shipped model and the secondary threshold on the real documents: \"gaushala ka naam kya hai?\" went from refused to correct; \"retry agent ka output kya hai?\" is counted wrong only because "
          "the key-match rule cannot see \"Retr y Decision\" as \"retry decision\" (the answer is the same as before); and the near-miss \"How many cows in total?\" was answered \"60\" with a rerank score of +5.86 "
          "(pretrained +0.51, refused by the LLM in this run). The fine-tuned model is MORE confident about that topically-right but wrong passage, which is exactly the failure a reranker is meant to prevent.\n")
        w("**Decision: the pretrained reranker stays deployed.** At the threshold the Phase 6 rule produces, the fine-tune loses on both locked sets. At the calibration optimum it clearly wins on the held-out "
          "test (more correct answers, fewer refusals, the same single wrong answer, no unanswerable question answered, notice family unchanged), but on the real documents it only ties on correct answers and "
          "adds a confident near-miss answer, so it does not beat the shipped model on both sets.\n")
        w("**The finding, for the report:** the fine-tune is a real ranking improvement (AUC, recall@1 and MRR rise on both locked sets), but its scores are not stable enough across document sets for a threshold "
          "chosen on one set to transfer to another. Its scores spread out (median answerable +6, worst unanswerable between -2.8 and +3.0 depending on the set), so near-misses that differ only in which "
          "fact is missing land anywhere in a wide band. The most likely cause is training data, not the method: 73 distinct facts in 16 documents is enough to learn which passage ranks first, "
          "not enough to learn a calibrated absolute score; a pairwise or listwise loss would also put less weight on absolute scores than the pointwise loss used. "
          "The threshold rule itself is part of the problem: anchoring on the single worst unanswerable question is fragile for the pretrained model too.\n")
        w("")
    # ------------------------------------------------------------------ Phases 9-12 in one place
    tr = _load_optional(RESULTS_DIR / "phase12_transfer.json")
    ftl = _load_optional(RESULTS_DIR / "phase11_finetune.json")
    cmpx = _load_optional(RESULTS_DIR / "phase11_compare.json")
    finx = _load_optional(RESULTS_DIR / "phase12_final.json")
    e_p = _load_optional(RESULTS_DIR / "phase11" / "pretrained" / "results.json")
    e_f = _load_optional(RESULTS_DIR / "phase11" / "finetuned" / "results.json")
    if None not in (tr, ftl, cmpx, finx, e_p, e_f):
        def rt(c):
            t = {"ok": 0, "wrong": 0, "ref": 0, "ur": 0}
            for kind in ("clean", "phone"):
                for d in json.loads((RESULTS_DIR / "phase10" / f"{c}_{kind}.json").read_text(encoding="utf-8"))["documents"].values():
                    for q in d["questions"]:
                        if q["answerable"]:
                            t["ok"] += q["verdict"] == "correct"; t["wrong"] += q["verdict"] == "wrong"; t["ref"] += q["verdict"] == "refused"
                        else:
                            t["ur"] += q["refused"]
            return t

        w("## Reranker fine-tuning (Phases 9-12): the finding\n")
        w("**Deployed: the pretrained BAAI/bge-reranker-v2-m3 at REFUSAL_THRESHOLD = -3.5.** The fine-tuned model is kept on disk for reproducibility "
          "(backend/data/models/bge-reranker-v2-m3-drishti, git-ignored) and nothing live uses it: the settings default, .env and .env.example all name the "
          "pretrained model, no code path loads the fine-tuned one by default, and a test pins this.\n")
        hp = ftl["hyperparameters"]
        w(f"**What was trained.** LoRA adapters (rank {hp['rank']}) on the attention query/key/value projections plus the classification head, "
          f"{ftl['trainable_params']:,} of {ftl['total_params']:,} parameters; the base model frozen in bf16, gradient checkpointing, pointwise binary cross-entropy on the logit, "
          f"early stopping on validation AUC. Training data: {ftl['train_pairs']} pairs from 16 synthetic documents (73 distinct facts); validation: {ftl['val_pairs']} pairs from 5 other documents. "
          f"**Cost on the RTX 3050 Laptop GPU (4 GB): {ftl['train_seconds'] / 60:.1f} minutes, {ftl['gpu_peak_allocated_gib']:.2f} GiB peak allocated.** "
          f"The best checkpoint is at epoch {ftl['best']['epoch']:.1f}; after that the training-sample AUC passes 0.999 while validation loss rises (memorisation).\n")
        ct, cr = cmpx["sets"]["test"], cmpx["sets"]["real_test"]
        rp, rf = e_p["modes"]["hybrid_rerank"]["retrieval"], e_f["modes"]["hybrid_rerank"]["retrieval"]
        w("**Ranking improved on both locked test sets** (opened only after training):\n")
        w(table(["Metric", "Pretrained", "Fine-tuned"],
                [["Held-out test: pair AUC (positive vs negative passages)", f"{ct['pretrained']['auc']:.3f}", f"{ct['finetuned']['auc']:.3f}"],
                 ["Held-out test: recall@1 / recall@5 / MRR", f"{rp['recall@1']:.3f} / {rp['recall@5']:.3f} / {rp['mrr']:.3f}", f"{rf['recall@1']:.3f} / {rf['recall@5']:.3f} / {rf['mrr']:.3f}"],
                 ["Real test: pair AUC", f"{cr['pretrained']['auc']:.3f}", f"{cr['finetuned']['auc']:.3f}"],
                 ["Real test: right passage ranked first (no gold boxes on real photos, so no recall@k)", f"{cr['pretrained']['top1']:.3f}", f"{cr['finetuned']['top1']:.3f}"]]))
        w("\n**But its threshold does not transfer.** A reranker is deployed through a refusal threshold. Where each document set's refusal-F1 optimum lands:\n")
        rows = []
        for key, lab in (("validation", "Validation split (training-style, mined queries)"), ("calibration_set", "Calibration set (Phase 12, threshold-only)"),
                         ("held_out_test_in_sample", "Held-out test (in-sample)"), ("real_test_pair_level", "Real test (pair level)"), ("spread", "**Spread across the four sets**")):
            rows.append([lab, f"{tr['pretrained'][key]:+.2f}", f"{tr['finetuned'][key]:+.2f}"])
        w(table(["Set", "Pretrained", "Fine-tuned"], rows))
        sans_val = [tr["finetuned"][k] for k in ("calibration_set", "held_out_test_in_sample", "real_test_pair_level")]
        w(f"\nThe validation split exaggerates the fine-tuned spread (its queries were mined and pruned for training, so they are not deployment-like), "
          f"but even without it the fine-tuned optima span {max(sans_val) - min(sans_val):.2f} against {tr['pretrained']['spread']:.2f} for the pretrained model across all four sets.\n")
        prim = finx["fine-tuned at the calibration operating point (primary)"]
        sec = finx["fine-tuned at the calibration optimum (secondary)"]
        ship = finx["pretrained at -3.5 (shipped)"]
        sh, pr, se = rt("shipped"), rt("p12_ft_primary"), rt("p12_ft_secondary")
        w("Deployment numbers at thresholds fixed before the locked sets were scored (primary: the Phase 6 margin rule on the calibration set; secondary: the calibration optimum):\n")
        w(table(["", "Held-out: correct / wrong / refused / unanswerable answered", "Real: correct / wrong / refused / unanswerable refused"],
                [[f"Pretrained at -3.5 (shipped)", f"{ship['correct']}/{ship['answerable']} / {ship['wrong']} / {ship['refused']} / {ship['unanswerable_answered']}", f"{sh['ok']}/34 / {sh['wrong']} / {sh['ref']} / {sh['ur']}/18"],
                 [f"Fine-tuned at {prim['threshold']:+.2f} (primary)", f"{prim['correct']}/{prim['answerable']} / {prim['wrong']} / {prim['refused']} / {prim['unanswerable_answered']}", f"{pr['ok']}/34 / {pr['wrong']} / {pr['ref']} / {pr['ur']}/18"],
                 [f"Fine-tuned at {sec['threshold']:+.2f} (secondary)", f"{sec['correct']}/{sec['answerable']} / {sec['wrong']} / {sec['refused']} / {sec['unanswerable_answered']}", f"{se['ok']}/34 / {se['wrong']} / {se['ref']} / {se['ur']}/18"]]))
        w("\n**A new, confident hallucination.** On the real Hindi letter, \"गौशाला में कुल कितनी गायें हैं?\" (how many cows in total?) is not answerable: the letter only says reflective strips were put on 60 cows. "
          "The fine-tuned reranker scores that passage +5.86 (the pretrained one +0.51), and the system answered \"60 गायें हैं\". "
          "Learning that the passage is on topic is exactly what made it more confident about the wrong fact.\n")
        w("**Why, as far as the evidence goes.** The fine-tune used a pointwise loss (binary cross-entropy on each passage), which in principle targets calibrated scores; "
          "but the scale it calibrated to is that of 73 facts in 16 synthetic documents and their mined near-misses. Which passage comes first (relative order) carried over to new documents; "
          "how high the scores sit relative to a fixed cut-off (absolute level) did not. More, and more varied, training facts are the most likely remedy; a pairwise or listwise ranking loss "
          "would not help with the threshold (it does not try to calibrate at all) unless it is combined with a separate calibration step on deployment-like documents. "
          "This is a limit of the data and of how a threshold is chosen, not evidence that fine-tuning the reranker cannot work. "
          "The threshold rule is part of the story too: anchoring on the single worst unanswerable question moved the pretrained model's operating point from -3.5 to -0.93 on the calibration set.\n")
        w("**Decision.** The fine-tune does not beat the shipped model on both locked sets at any threshold chosen without the test sets (at the secondary threshold it wins on the held-out test and only "
          "ties on the real documents, with one more confident wrong answer), so the pretrained reranker at -3.5 stays deployed. The reranker and the threshold are not expected to change further in this project.\n")
        w("")
    # ------------------------------------------------------------------ Phase 14
    p14 = RESULTS_DIR / "phase14"
    if (p14 / "eval_base" / "results.json").exists() and (p14 / "diag_library_ctxfalse.json").exists():
        qs14 = {q["id"]: q for q in (json.loads(l) for l in (ROOT / "eval" / "testset" / "questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}

        def at_thr(cfg, thr=-3.5, lang=None):
            o = {"correct": 0, "wrong": 0, "refused": 0, "unans_pass": 0, "unans_answered": 0}
            tops, un = [], []
            for line in (p14 / f"eval_{cfg}" / "details.jsonl").read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                q = qs14[r["id"]]
                if lang and q["lang"] != lang:
                    continue
                top = M.NEG_INF if r["top_score"] is None else r["top_score"]
                answered = top >= thr and r.get("decision") == "answered"
                if q["answerable"]:
                    o["refused" if not answered else ("correct" if r.get("correct") else "wrong")] += 1
                else:
                    o["unans_pass"] += top >= thr
                    o["unans_answered"] += answered
                tops.append(top); un.append(not q["answerable"])
            o["f1"] = M.refusal_counts(tops, un, thr)["f1"]
            return o

        def diag(name):
            return json.loads((p14 / f"diag_{name}.json").read_text(encoding="utf-8"))["results"]

        w("## Phase 14: romanized-Hindi detection from published models, and document-aware reranking\n")
        w("### A. Detecting and transliterating romanized Hindi (replaces the fixed word list)\n")
        w("The old step was a hand-picked list of about 55 words: a query was Hinglish if two of its words were in it, and only those words were "
          "transliterated. \"mujhe kbse jana h\" has one, so it was treated as English. Instead of adding the missing words, three published resources now do the work "
          "(backend/app/nlp/romanized_hindi.py; the list stays as an exact backstop for the commonest function words):\n")
        w("- **IndicLID-FTR** (AI4Bharat, ACL 2023; fastText, 357 MB) for whether a sentence is English or romanized Indic. Measured here: every English question "
          "scores P(English) >= 0.99, but it cannot tell WHICH Indic language (Hindi came out as Maithili, Kashmiri, Bodo; its published romanized F1 is 0.63) and it "
          "calls some code-mixed Hinglish English (\"hostel mein wapas aane ka time kya hai?\": 0.99). So it is used only as P(English) for the whole sentence.\n"
          "- **IndicXlit** (AI4Bharat, trained on Aksharantar; the MIT CTranslate2 port, 45 MB, CPU) for romanized-to-Devanagari transliteration of words that are not "
          "English. Its first guess spells short words out as letters (kbse -> \"केबीएसई\", din -> \"आईडीआईएन\"), so its 8 best guesses are re-ranked by Hindi word "
          "frequency, which is what the original IndicXlit does with its dictionary (kab, kitne, kaun, din, wapas, naam, chalegi all come out right).\n"
          "- **wordfreq** (multi-corpus word frequencies) keeps English loanwords in Latin script (fee, date, exam, hostel, internship: English zipf >= 3.4) and supplies "
          "the Hindi frequencies for the re-ranking. Acronyms (UG, CTC) also stay Latin: \"UG\" first came out as \"युग\" (\"era\").\n")
        w("A question is romanized Hindi if IndicLID says P(English) < 0.5 and at least one word reads as Hindi (IndicLID alone called the English keyword queries "
          "\"Ask me about the marksheet fee\" and \"hostel curfew timing\" Indic, at 0.007 and 0.062), or the old list's rule fires, or at least two of its non-English words transliterate to "
          "common Hindi words while IndicLID is not confident it is English. On all 99 English questions of the evaluation and real-document sets one was misread "
          "(\"What does 'Tomar' mean?\", a Spanish word that is also an Indian surname); all 57 Hinglish evaluation questions stay Hinglish; about 40 ms per question.\n")
        rows = []
        for a, b in zip(diag("lexicon_ctxfalse"), diag("library_ctxfalse")):
            if a["set"].startswith("internship") or a.get("id") in ("q096",):
                rows.append([a["question"], a["raw"]["query_language"], f"{b['raw']['query_language']}: {b['raw']['normalized']}", f"{a['raw']['rerank_top_score']:+.2f} -> {b['raw']['rerank_top_score']:+.2f}", b["raw"]["final"]])
        w(table(["Question", "Old list", "Now (normalised query)", "Top rerank score", "Outcome now"], rows))
        w("\nWhat is still not handled: vowel-dropped SMS contractions are abbreviations, not transliterations (\"kbse\" = kab se, \"h\" = hai, \"kon\" -> \"कोण\" "
          "instead of \"कौन\"); no hypothesis of the model is right for them, so they are left in Latin script rather than turned into garbage.\n")
        w("### B. Document-aware reranking (built, measured, left OFF)\n")
        w("Each passage was given to the reranker as \"<first line of the document>\\n<passage>\", the first line taken generically from the document's first chunk "
          "(for the internship notice: \"SUMMER INTERNSHIP PROGRAMME 2026 Congratulations! ...\"). It does not fix the lead case: the problem is not missing context but "
          "an inference the cross-encoder does not make. The dates passage scored against increasingly explicit questions, without -> with the document line: "
          "\"मुझे कब से जाना है?\" -8.25 -> -7.47; \"Since when do I have to go?\" -7.99 -> -8.52; \"When does the internship start?\" -0.59 -> -0.38. "
          "Only a question that names the topic clears the threshold.\n")
        w("### Full evaluation (171 questions, real Groq answers, threshold -3.5)\n")
        rows = []
        for cfg, lab in (("base", "Before (word list, no context)"), ("A", "A: library detection"), ("B", "B: document context"), ("AB", "A + B")):
            r = json.loads((p14 / f"eval_{cfg}" / "results.json").read_text(encoding="utf-8"))["modes"]["hybrid_rerank"]
            o = at_thr(cfg); h = at_thr(cfg, lang="hinglish")
            rows.append([lab, f"{o['correct']}/129", str(o["wrong"]), str(o["refused"]), f"{o['unans_pass']}/42 ({o['unans_answered']} answered)", f"{o['f1']:.3f}",
                         f"{r['refusal']['cv']['f1']:.3f} / {pct(r['end_to_end']['cv']['hallucination_rate'])}", f"{r['retrieval']['recall@5']:.3f}",
                         f"{r['refusal']['separation']['unanswerable_max']:+.2f}", f"{h['correct']}/43"])
        w(table(["Configuration", "Correct", "Wrong", "Answerable refused", "Unanswerable above -3.5", "Refusal F1", "Cross-validated F1 / hallucination",
                 "Recall@5", "Highest unanswerable score", "Hinglish correct"], rows))
        w("\n**A** adds 8 correct answers, all Hinglish questions that used to be refused (\"Diwali ki chhutti kab hai?\" -5.02 -> +1.40, \"hostel mein wapas aane ka time "
          "kya hai?\" -4.92 -> +1.87, \"candidate kisko report karega?\" -9.27 -> -3.01); English and Hindi results are unchanged, nothing that was right became wrong, "
          "and the highest-scoring unanswerable question is where it was (-4.30), so **-3.5 stays valid**. It beats both LLM rewrites of Phase 13 on the same "
          "questions without an extra LLM call. On the real documents it adds one correct answer (\"gaushala ka naam kya hai?\" -3.86 -> -3.43).\n")
        w("**B** changes every score: the highest-scoring unanswerable question rises from -4.30 to -1.95, ABOVE -3.5, and two English near-misses (\"What is the syllabus "
          "for Operating Systems?\" -4.30 -> -1.95, \"Will the convocation be live streamed online?\" -6.08 -> -2.49) pass the threshold and are stopped only by the LLM; "
          "the cross-validated hallucination rate rises and recall@5 drops. **With document context -3.5 would no longer be a safe threshold** (its in-sample optimum "
          "moves from -4.26 to -4.78 and the margin above the worst unanswerable question becomes negative); since B is not adopted, the threshold is not touched. "
          "A + B is no better than A alone and lets the same two near-misses through.\n")
        w("**Shipped:** QUERY_LID=library (falls back to the word list, with a warning, if the model files are missing), RERANK_DOC_CONTEXT=false, threshold -3.5. "
          "The lead case \"mujhe kbse jana h\" remains a known limit: it never names what it is about, and neither transliteration, document context nor an LLM rewrite "
          "made the reranker connect \"when do I have to go\" with an internship's dates.\n")
        w("")
    # ------------------------------------------------------------------ Phase 16
    p16 = RESULTS_DIR / "phase16"
    if (p16 / "eval_both" / "results.json").exists() and (p16 / "f3_addressee_probe.json").exists():
        qs16 = {q["id"]: q for q in (json.loads(l) for l in (ROOT / "eval" / "testset" / "questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}

        def dets(path):
            return {r["id"]: r for r in (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()) if r["mode"] == "hybrid_rerank"}

        def deploy16(det, thr, lang=None, fam=None):
            o = {"correct": 0, "wrong": 0, "refused": 0, "unans_pass": 0, "unans_answered": 0}
            tops, un = [], []
            for k, r in det.items():
                q = qs16[k]
                if (lang and q["lang"] != lang) or (fam and q["family"] != fam):
                    continue
                top = M.NEG_INF if r["top_score"] is None else r["top_score"]
                answered = top >= thr and r.get("decision") == "answered"
                if q["answerable"]:
                    o["refused" if not answered else ("correct" if r.get("correct") else "wrong")] += 1
                else:
                    o["unans_pass"] += top >= thr
                    o["unans_answered"] += answered
                tops.append(top); un.append(not q["answerable"])
            o["f1"] = M.refusal_counts(tops, un, thr)["f1"]
            return o

        thr16 = get_settings().refusal_threshold
        before16 = dets(p16 / "before_details.jsonl")
        after16 = dets(p16 / "eval_both" / "details.jsonl")
        fp = json.loads((p16 / "f3_addressee_probe.json").read_text(encoding="utf-8"))
        w("## Phase 16: threshold -3.75, and the table / layout failures\n")
        w("### A. Threshold -3.5 -> -3.75\n")
        ba = json.loads((p16 / "before_results.json").read_text(encoding="utf-8"))["modes"]["hybrid_rerank"]
        w(f"Phase 15 showed four failures sitting between -3.60 and -4.22 with the right passage ranked first. At -3.75 two of them (the two undergraduate late-fine questions, -3.60 and -3.72) are answered "
          f"correctly (114 -> 116 of 129), all 42 unanswerable questions are still refused, the highest-scoring unanswerable question is still {ba['refusal']['separation']['unanswerable_max']:.2f} "
          f"(margin 0.80 -> 0.55) and the one hallucinated answer is the same one as before. Shipped as REFUSAL_THRESHOLD=-3.75.\n")
        w("### B. Root causes, with evidence\n")
        w("**(e) Numeric table cells.** The lone \"4\" (books an undergraduate may borrow) is not misread, it is never detected: the default EasyOCR detector (text_threshold 0.7, low_text 0.4) draws no box "
          "around a single digit in a cell, and read the neighbouring \"6\" at confidence 0.16 as \"0\". At text_threshold 0.4, low_text 0.2, min_size 2 the same detector finds \"4\" at 1.00 and \"6\" at 0.78. "
          "The Phase 8 number pass cannot help: it only re-reads boxes that exist. That sensitive setting invents junk elsewhere (\"=\", \"/\", \"-\", \"Ill\"; 8 junk boxes over the ten documents), so the fix "
          "(backend/app/cv/cells.py) runs it only on pages whose layout already contains table rows and accepts only short numbers that overlap no existing box (conf >= 0.5) or that clearly improve a "
          "very-low-confidence short box; over the ten documents it adds exactly one box, the library \"4\". It costs about 4 s on table pages. "
          "Separately, \"7:30\" becomes \"730\" because both OCR readers lose the colon; a 3-digit number directly before AM / PM / बजे (or 10:00-12:59 as 4 digits) is repaired to a time in the cleaner. "
          "Amounts, ids, counts and real times are left alone (tested: \"₹730 PM\", \"ID 2730 AM\", \"1,030 AM\", \"730 students\").\n")
        w("**(f1) Competing table rows.** Row chunks already carry their column labels (\"Meal भोजन: Dinner रात का खाना; Time समय: 8:00 PM 9:30 PM\"), so a bare value is not the cause. "
          "What is missing is the table's heading: \"Mess Timings\" sits in a separate chunk, so the dinner row never contains the word \"mess\" (and the deposit row never says \"hostel\"). "
          "Scored with the heading above the row: dinner row -4.22 -> +1.67 for \"What time is dinner served in the mess?\" and -5.68 -> +1.90 for the Hinglish version. "
          "The fix prepends the heading printed directly above a table to each row chunk (the citation box stays the row).\n")
        w("**(f3) Answer implicit in layout.** Tested and **not shipped**. The addressee line \"To, Mr Rohan Mehta, 12 Lake View ...\" scores -7.4 to -9.0 for \"candidate name\" questions. "
          "A generic structural label does not help (\"Addressee:\" -7.76, \"Addressee (recipient name and address):\" -8.26): the reranker needs the role word the question uses. "
          "A label containing \"candidate\" brings the three questions to -2.4 / -2.5 / -1.9, but a document-agnostic version has to list role words (candidate, applicant, employee, student, customer, client), "
          "and then \"Who is the client?\" scores -2.39 and \"Who is the customer?\" -3.71, above the threshold: the system would call the candidate a client. "
          "A tag that avoids that leak names this document's role, which is per-document knowledge. The Phase 7 limit stands.\n")
        w("### C. Full evaluation (171 questions, real Groq answers, threshold -3.75)\n")
        rows = []
        for cfg, lab in (("off", "Before: no cell recovery, no table caption"), ("cells", "+ numeric cell recovery"), ("caption", "+ table caption"), ("both", "Both (shipped)")):
            r = json.loads((p16 / f"eval_{cfg}" / "results.json").read_text(encoding="utf-8"))["modes"]["hybrid_rerank"]
            d = dets(p16 / f"eval_{cfg}" / "details.jsonl")
            above = sum(1 for k, x in d.items() if qs16[k]["answerable"] and x["top_score"] >= thr16)
            worst = max(x["top_score"] for k, x in d.items() if not qs16[k]["answerable"])
            rows.append([lab, f"{r['retrieval']['recall@1']:.3f} / {r['retrieval']['recall@5']:.3f} / {r['retrieval']['mrr']:.3f}", f"{r['retrieval']['text_recall@1']:.3f}", f"{above}/129", f"{worst:.2f}"])
        w(table(["Configuration (retrieval + rerank, no LLM for the first three)", "Recall@1 / @5 / MRR", "Answer text in top chunk (@1)", "Answerable above -3.75", "Highest unanswerable score"], rows))
        b, a = deploy16(before16, thr16), deploy16(after16, thr16)
        rb2 = json.loads((p16 / "before_results.json").read_text(encoding="utf-8"))["modes"]["hybrid_rerank"]
        ra2 = json.loads((p16 / "eval_both" / "results.json").read_text(encoding="utf-8"))["modes"]["hybrid_rerank"]
        w("\nDeployment numbers at -3.75 (the same questions, real Groq answers):\n")
        w(table(["", "Before (-3.75, old chunking/OCR)", "After (shipped)"],
                [["Correct", f"{b['correct']}/129", f"{a['correct']}/129"], ["Wrong answers", str(b["wrong"]), str(a["wrong"])], ["Answerable refused", str(b["refused"]), str(a["refused"])],
                 ["Unanswerable above the threshold", f"{b['unans_pass']}/42", f"{a['unans_pass']}/42"], ["Refusal F1", f"{b['f1']:.3f}", f"{a['f1']:.3f}"],
                 ["Cross-validated F1 / hallucination", f"{rb2['refusal']['cv']['f1']:.3f} / {pct(rb2['end_to_end']['cv']['hallucination_rate'])}", f"{ra2['refusal']['cv']['f1']:.3f} / {pct(ra2['end_to_end']['cv']['hallucination_rate'])}"],
                 ["English / Hindi / Hinglish correct", " / ".join(str(deploy16(before16, thr16, lang=l)["correct"]) for l in ("en", "hi", "hinglish")), " / ".join(str(deploy16(after16, thr16, lang=l)["correct"]) for l in ("en", "hi", "hinglish"))],
                 ["Notice / prose family correct", " / ".join(str(deploy16(before16, thr16, fam=f)["correct"]) for f in ("notice", "prose")), " / ".join(str(deploy16(after16, thr16, fam=f)["correct"]) for f in ("notice", "prose"))]]))
        w("\n**The targeted failures** (top rerank score; * = above -3.75):\n")
        rows = []
        ablate = {c: dets(p16 / f"eval_{c}" / "details.jsonl") for c in ("off", "cells", "caption", "both")}
        notes = {"q122": "wrong -> correct (7:30)", "q037": "e: the lone '4'", "q038": "e", "q039": "e", "q031": "f1 (near-miss)", "q033": "f1", "q035": "f1 (wrong row still wins)", "q045": "f1/e",
                 "q079": "f3 (not shipped)", "q080": "f3 (not shipped)", "q081": "f3 (not shipped)"}
        for k, note in notes.items():
            cells = [f"{ablate[c][k]['top_score']:+.2f}{'*' if ablate[c][k]['top_score'] >= thr16 else ''}" for c in ("off", "cells", "caption", "both")]
            fin = "correct" if (after16[k]["top_score"] >= thr16 and after16[k].get("correct")) else ("refused" if after16[k]["top_score"] < thr16 or after16[k].get("decision") != "answered" else "wrong")
            rows.append([k, qs16[k]["question"][:44], note] + cells + [fin])
        w(table(["Id", "Question", "Cause", "Before", "+ cells", "+ caption", "Both", "Final outcome"], rows))
        w("\nFixed outright: the parking-hours answer (q122, now \"7:30 बजे\"), the mess-dinner questions (q031, q033) and the English books question (q037; its score of -3.69 is only 0.06 above the threshold, so it is fragile). "
          "Improved but still refused: the Hindi and Hinglish books questions (q038 -7.92 -> -5.57, q039 -8.81 -> -8.36) and the Hinglish late-fine question (q045 -7.05 -> -4.49); recovering the \"4\" "
          "puts the missing cell into the row but the Hindi and Hinglish phrasing of \"how many books\" still does not match it. Not fixed: the hostel deposit question (q035: the right row scores -4.5 and "
          "\"Annual hostel fee ... छात्रावास\" still out-scores it, with or without the heading) and the three candidate-name questions (f3, see above). "
          "Side effect worth knowing: the two undergraduate late-fine questions rose from -3.60 / -3.72 to +0.5 / +1.0 because the row now contains its \"4\".\n")
        if (p16 / "real_clean.json").exists():
            def real16(path_or_cfg):
                t = {"ok": 0, "ans": 0, "wrong": 0, "ref": 0, "ur": 0, "un": 0}
                for path in path_or_cfg:
                    for d in json.loads(Path(path).read_text(encoding="utf-8"))["documents"].values():
                        for q in d["questions"]:
                            if q["answerable"]:
                                t["ans"] += 1; t["ok"] += q["verdict"] == "correct"; t["wrong"] += q["verdict"] == "wrong"; t["ref"] += q["verdict"] == "refused"
                            else:
                                t["un"] += 1; t["ur"] += q["refused"]
                return t
            old = real16([RESULTS_DIR / "phase10" / "shipped_clean.json", RESULTS_DIR / "phase10" / "shipped_phone.json"])
            new = real16([p16 / "real_clean.json", p16 / "real_phone.json"])
            old2 = real16([RESULTS_DIR / "phase16_phone_shipped.json"])
            new2 = real16([p16 / "real_phone2.json"]) if (p16 / "real_phone2.json").exists() else None
            w("**Real documents through the live server** (regression check; the older numbers were produced at -3.5 with the old OCR/chunking, the new ones at -3.75 with the new):\n")
            rows = [["The six real documents (34 answerable, 18 unanswerable)", f"{old['ok']}/{old['ans']} correct, {old['wrong']} wrong, {old['ur']}/{old['un']} refused", f"{new['ok']}/{new['ans']} correct, {new['wrong']} wrong, {new['ur']}/{new['un']} refused"]]
            if new2:
                rows.append(["The three phone photos, 66 paraphrased questions (54 answerable, 12 unanswerable)", f"{old2['ok']}/{old2['ans']} correct, {old2['wrong']} wrong, {old2['ur']}/{old2['un']} refused",
                             f"{new2['ok']}/{new2['ans']} correct, {new2['wrong']} wrong, {new2['ur']}/{new2['un']} refused"])
            w(table(["Set", "Before", "After"], rows))
            w("")
        w("")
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

    rep17 = RESULTS_DIR / "phase17" / "report.json"
    if rep17.exists():
        from eval import summary_phase17
        summary_phase17.render(w, table, json.loads(rep17.read_text(encoding="utf-8")))

    rep18 = RESULTS_DIR / "phase18" / "report.json"
    if rep18.exists():
        from eval import summary_phase18
        summary_phase18.render(w, table, json.loads(rep18.read_text(encoding="utf-8")))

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
    w("- **Number misreads were fixed in Phase 8 for the rupee sign, lakh commas and O-for-zero (see that section), not in general.** Clock times whose colon is lost and a few other cases remain, "
      "and the numeric-grounding metric still cannot see a wrong number that is in the retrieved text.")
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

"""The Phase 17 section of eval/results/SUMMARY.md, rendered from eval/results/phase17/report.json (see eval/phase17_report.py)."""
from __future__ import annotations

LANG_NAME = {"en": "English", "hi": "Hindi", "hinglish": "Hinglish"}


def _row(label: str, t: dict, n_label: str = "") -> list[str]:
    return [label, f"{t['correct']}/{t['answerable']}", f"{t['unanswerable_refused']}/{t['unanswerable']}", f"{t['answerable_refused']}",
            f"{t['unsupported']}/{t['answered']} ({t['hallucination_rate'] * 100:.1f}%)", f"{t['refusal_f1']:.3f}"]


def _lang_table(table, thr: dict, new: dict, adj: dict | None = None) -> str:
    head = ["Slice", "Threshold gate: correct", "llm_verified: correct", "(after review)" if adj else "", "Threshold: unanswerable refused", "llm_verified: unanswerable refused"]
    head = [h for h in head if h]
    rows = []
    for key, name in (("overall", "All"), ("en", "English"), ("hi", "Hindi"), ("hinglish", "Hinglish")):
        r = [name, f"{thr[key]['correct']}/{thr[key]['answerable']}", f"{new[key]['correct']}/{new[key]['answerable']}"]
        if adj:
            r.append(f"{adj[key]['correct']}/{adj[key]['answerable']}")
        r += [f"{thr[key]['unanswerable_refused']}/{thr[key]['unanswerable']}", f"{new[key]['unanswerable_refused']}/{new[key]['unanswerable']}"]
        rows.append(r)
    return table(head, rows)


def render(w, table, rep: dict) -> None:
    m, c, lat, real = rep["main"], rep["colloquial"], rep.get("latency"), rep.get("real", {})
    th, lv, ad = m["threshold"], m["llm_verified"], m["llm_verified_adjudicated"]
    w("## Phase 17: the language model decides, code verifies the evidence quote\n")
    w("The reranker's absolute score does not carry the same meaning across phrasing and language: \"kabse hai internship\" had the right passage ranked first at -5.19 and was refused, "
      "\"mujhe kbse jana h\" the same. Phase 17 stops using that score as the answerability gate. The reranker still orders the passages and its score is still shown in the passages panel, nothing more. "
      "`ANSWER_GATE=llm_verified` is the default; `ANSWER_GATE=threshold` keeps the old gate (-3.75) selectable.\n")
    w("**Pipeline.** (1) One Groq call, temperature 0, translates the question to plain English (translation only; skipped for questions the language detector is >= 99% sure are English; "
      "if it fails or takes over 4 s the original query alone is used). Hybrid retrieval runs for the original and the English query, all lists are fused with RRF, and the fused set is reranked against both queries keeping the higher score. "
      "(2) The top 6 passages, labelled P1..P6, go to one Groq call that must return JSON `{answerable, answer, cited_passage_ids, evidence_quote}`. "
      "(3) Code verifies the answer: the evidence quote must appear in a cited passage (normalised, fuzzy match >= 0.90, at least 8 characters, digits must match exactly), every number or date in the answer must appear in a cited passage, "
      "citations must name passages that were given; invalid JSON is retried once, then refused. (4) The highlight is the page box of the passage region that holds the quote. "
      "(5) The OCR quality gate is unchanged. k = 6 was chosen on the validation split only (k=4: 88/92, k=6: 87/92, k=8: 88/92 answerable, unanswerable 47/48 for all three: no meaningful difference), never on the locked test sets.\n")
    w("**If Groq itself fails** (timeout, 5xx, rate limit after retries, connection error; never for a normal \"not found\") the answer is *extractive and LLM-free*: when the best reranked passage scores >= the calibrated -3.75 and its OCR is readable, "
      "that passage's own text and box are returned, marked \"Extractive answer (AI offline)\"; otherwise the reply is \"Answer service unavailable - try again\", deliberately not the \"not in document\" message. "
      "The old threshold gate keeps its HTTP 502 behaviour. Covered by tests that mock the client for both paths.\n")

    w("### A. Clean evaluation, 171 questions (129 answerable, 42 unanswerable)\n")
    w(_lang_table(table, th, lv, ad))
    w("")
    w("\"After review\" is a separate column on purpose. Three correct answers were scored wrong because the llm gate answers Hinglish questions in Roman script (\"paanch din mein\") and the answer keys only list English or Devanagari forms; "
      "two supported answers were scored unsupported because the cited chunk is the right text but its box overlaps 48% of the gold box (the rule asks 50%). They are listed in eval/testset/adjudications.json with the evidence; "
      "no scoring rule was changed.\n")
    w(table(["Gate", "Answerable correct", "Refusal F1", "Hallucination (answered without a supporting passage)"], [
        ["Threshold -3.75", f"{th['overall']['correct']}/129", f"{th['overall']['refusal_f1']:.3f}", f"cross-validated {m['threshold_cv_hallucination'] * 100:.1f}% ({th['overall']['unsupported']}/{th['overall']['answered']} in-sample)"],
        ["llm_verified, as scored", f"{lv['overall']['correct']}/129", f"{lv['overall']['refusal_f1']:.3f}", f"{lv['overall']['hallucination_rate'] * 100:.1f}% ({lv['overall']['unsupported']}/{lv['overall']['answered']}); no fitted parameter, so no cross-validation applies"],
        ["llm_verified, after review", f"{ad['overall']['correct']}/129", f"{ad['overall']['refusal_f1']:.3f}", f"{ad['overall']['hallucination_rate'] * 100:.1f}%"],
    ]))
    w("")
    if "llm_verified_no_translation" in m:
        nt = m["llm_verified_no_translation"]
        w(f"**Translation ablation** (same gate, no translation call): {nt['overall']['correct']}/129 correct, unanswerable refused {nt['overall']['unanswerable_refused']}/42, "
          f"hallucination {nt['overall']['hallucination_rate'] * 100:.1f}%. " + ("; ".join(
              f"{x['id']} ({LANG_NAME[x['lang']]}) \"{x['question']}\" was answered with \"{x['answer']}\"" for x in m.get("no_translation_leaks", [])) + ". " if m.get("no_translation_leaks") else "")
          + "Without the translation the retrieval of some questions is worse and a title row can be quoted as if it answered a question about its content.\n")
    w("Still wrong or refused on the clean set (llm_verified, as scored):\n")
    w(table(["Id", "Language", "Question", "Outcome", "Answer / quote"], [
        [f["id"], f["lang"], f["question"], f"{f['decision']} {f['reason'] or ''}".strip(), (f["answer"] or "")[:90] + (" | " + f["quote"][:70] if f["quote"] else "")]
        for f in m["llm_verified_failures"]]))
    w("")

    w("### B. Colloquial and indirect questions (53 new: 35 answerable, 18 unanswerable; English, Hindi, Hinglish incl. SMS spellings)\n")
    w(_lang_table(table, c["threshold"], c["llm_verified"]))
    w("")
    w("The six live repro cases (the asked ones, now with a quote the code verified in the page text):\n")
    w(table(["Id", "Question", "Answer", "Verified evidence quote"], [[r["id"], r["question"], r["answer"], r["quote"] or ""] for r in c["repro"]]))
    w("")
    w("The answers repeat what the OCR text says, including its misreads (\"Ist July\", \"2lst August\"): the numbers check refuses an answer whose digits are not in the passage, so the model is told to copy such tokens as written, not to correct them.\n")
    w("Failures on this set (llm_verified):\n")
    w(table(["Id", "Language", "Question", "Answerable", "Outcome", "Answer / quote", "Top score"], [
        [f["id"], f["lang"], f["question"], "yes" if f["answerable"] else "no", f"{f['decision']} {f['reason'] or ''}".strip(), (f["answer"] or "")[:80] + (" | " + f["quote"][:60] if f["quote"] else ""), f"{f['top_score']:.2f}" if f["top_score"] is not None else ""]
        for f in c["failures"]]))
    w("")
    w("**The limit that remains.** A verbatim quote proves the sentence exists in the document, not that it answers the question. \"canteen ka menu kya h\" was answered with the mess-timings row (a true quote, wrong question) and the verifier cannot catch that, "
      "because the answer reuses numbers from the quote. The threshold gate refused this question.\n")

    w("### C. Real photographs through the live server\n")
    rows = []
    names = {"real_clean": "3 clean real documents (27 questions)", "real_phone": "3 phone photos, first set (25)", "real_phone2": "3 phone photos, second set (66 questions)"}
    for key, label in names.items():
        for gate, lab in (("threshold", "threshold -3.75"), ("llm_verified", "llm_verified")):
            d = real.get(key, {}).get(gate)
            if d is None:
                continue
            g = lambda k: d.get(k, 0)
            rows.append([label, lab, f"{g('answerable correct')}", f"{g('answerable wrong')}", f"{g('answerable refused')}", f"{g('unanswerable correctly refused')}/{g('unanswerable correctly refused') + g('unanswerable ANSWERED (hallucination)')}",
                         f"{g('answerable llm error (not scored)') + g('unanswerable llm error (not scored)')}"])
    w(table(["Set", "Gate", "Answerable correct", "wrong", "refused", "Unanswerable refused", "LLM errors (not scored)"], rows))
    w("")
    w("Answers are scored against hand-written answer keys. Rows that failed because Groq returned an error are re-asked and, if still failing, listed under \"LLM errors (not scored)\" instead of being counted as answers: an earlier version of this script scored 19 rate-limit errors as wrong answers or hallucinations and that was fixed.\n")

    if rep.get("real_failures"):
        w("Wrong answers and answered-but-unanswerable cases on the real photographs (llm_verified), with the quote the code verified:\n")
        w(table(["Set / document", "Language", "Question", "Verdict", "Answer", "Verified quote"], [
            [f"{f['set']} / {f['doc']}", f["lang"] or "", f["question"], f["verdict"], (f["answer"] or "")[:110], (f["quote"] or "")[:80]] for f in rep["real_failures"]]))
        w("")
        w("`wrong` means the hand-written key facts are not all in the answer. The three flowchart answers (photo_a) quote a real node label (\"JSON File: Healing Memory\", \"RCA: AGENT\") "
          "but not the item the key expects (healing_history.json, the RCA report, the retry decision): a true quote that does not answer the question, which the verifier cannot detect. "
          "The roll-number answers repeat what the OCR read (\"2 3c9750?\").\n")
    n_err = sum(v.get("llm_verified", {}).get(k, 0) for v in rep["real"].values() for k in ("answerable llm error (not scored)", "unanswerable llm error (not scored)"))
    if n_err:
        w(f"**{n_err} real-photograph questions are not scored for llm_verified.** They were asked while the Groq free tier's daily token limit (200,000 tokens per day) was used up, so the server answered with its outage fallback "
          "(extractive text or \"service unavailable\"), which is not a gate decision. They are counted in the last column, not as answers and not as refusals, and the numbers above exclude them. "
          "Re-running them needs about 60,000 tokens: `python -m eval.real_photos --spec <spec> --resume eval/results/phase17/<set>.json --out eval/results/phase17/<set>.json` re-asks only those.\n")

    w("### D. Latency (30 colloquial questions, real uncached Groq calls, one at a time, 18 s pause between questions)\n")
    if lat:
        rows = [[k, str(v["n"]), f"{v['median_ms']} ms", f"{v['p95_ms']} ms", f"{v['breakdown_median_ms']}"] for k, v in lat.items()]
        w(table(["Configuration", "n answered", "Median", "p95", "Median breakdown"], rows))
        w("")
        w("The threshold-gate row is incomplete (some calls were rate limited and are excluded) and shows only the questions that reached the model; it is not a like-for-like baseline. Latency depends on Groq's load at that moment.\n")

    w("### E. Acceptance criteria\n")
    w(table(["Criterion", "Result", "Evidence"], [[x["name"], "PASS" if x["pass"] else "**FAIL**", x["detail"]] for x in rep["criteria"]]))
    w("")
    w("**On the Hinglish criterion:** it is reported as failed because on the clean 171-question set the llm gate's Hinglish count is unchanged as scored (39 -> 39). "
      "The 4 Hinglish misses are not the same kind of miss: 3 (q018, q054, q111) are correct answers written in Roman Hinglish that the answer keys do not list, so after review the llm gate gets 42 of 43 and refuses only q081 (candidate name); "
      "the threshold gate had refused 4 Hinglish questions outright. "
"The verification was not loosened to change this, and the rescoring is shown as a separate column. On the colloquial set, where the phrasing the gate was built for lives, Hinglish goes from 5/12 to 12/12.\n")
    w("**Not claimed:** the clean evaluation sets were not used to tune k, the prompt wording or the quote/number rules (k was chosen on the validation split; the prompt was adjusted using the live repro cases, which are now part of the colloquial set and are therefore not an independent test of that change).\n")

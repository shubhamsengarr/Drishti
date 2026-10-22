"""The Phase 18 section of eval/results/SUMMARY.md, rendered from eval/results/phase18/report.json (see eval/phase18_report.py)."""
from __future__ import annotations

LANG_NAME = {"en": "English", "hi": "Hindi", "hinglish": "Hinglish"}


def _t(text, n: int = 90) -> str:
    """Text for a table cell: no pipes, no line breaks, shortened."""
    return str(text or "").replace("|", "/").replace("\n", " ")[:n]


def _cell(t: dict) -> str:
    return f"{t['correct']}/{t['answerable']}"


def _gate_table(table, cols: list[tuple[str, dict]]) -> str:
    head = ["Slice"] + [f"{name}: correct" for name, _ in cols] + [f"{name}: unanswerable refused" for name, _ in cols]
    rows = []
    for key, name in (("overall", "All"), ("en", "English"), ("hi", "Hindi"), ("hinglish", "Hinglish")):
        rows.append([name] + [_cell(t[key]) for _, t in cols] + [f"{t[key]['unanswerable_refused']}/{t[key]['unanswerable']}" for _, t in cols])
    return table(head, rows)


def _fail_table(table, fs: list[dict]) -> str:
    return table(["Id", "Language", "Question", "Answerable", "Outcome", "Answer / quote the model gave", "Relevance"], [
        [f["id"], f["lang"], f["question"], "yes" if f["answerable"] else "no", f"{f['decision']} {f['reason']}".strip(),
         _t(f["answer"], 80) + (" / quote: " + _t(f["quote"], 60) if f["quote"] else ""), f"{f['relevance']:.2f}" if f.get("relevance") is not None else ""] for f in fs])


def render(w, table, rep: dict) -> None:
    m, c, rel, sp, real = rep["main"], rep["colloquial"], rep["relevance"], rep["span"], rep["real"]
    th, p17, lv = m["threshold"], m["phase17_gate_rescored"], m["llm_verified"]
    w("## Phase 18: honest scoring, quote-level checks, token budget\n")
    w("Five changes, evaluated with the same questions as Phase 17 and **as-scored numbers only** (the reviewed \"after review\" column of Phase 17 is gone; its evidence is kept as an appendix).\n")
    w("1. **Script-agnostic answer scoring** (evaluation fix, not a model change). A correct Roman-Hinglish answer now matches a Devanagari key and the other way round: both sides are compared in Devanagari space "
      "with the existing IndicXlit model (each Latin word expands into its 8 best transliterations, whole words only, and the old substring check still runs first). The same function scores both gates; "
      "the 50% box-overlap rule is unchanged. Effect: the threshold gate is unchanged on the clean set (it never produced Roman-script answers), and the Phase 17 gate's Hinglish count moves 39 -> 42, exactly the three answers "
      "previously adjudicated by hand (q018, q054, q111) and nothing else.\n")
    w("2. **Relevance of the evidence quote.** The answer prompt gets a sixth rule (a related but different thing is not an answer: menu vs timings, syllabus vs course title, a diagram step's name vs what it outputs), and the cross-encoder scores "
      "(question, quote), the higher of original question and translation, against a floor. No extra LLM call.\n")
    w("3. **Span-level OCR check.** The garble and confidence rules are applied to the raw OCR boxes the quote was read from (each region now stores its boxes with their confidence). "
      "An answer that repeats a garbled token carrying a digit, or a quote whose boxes are mostly garbled or have confidence below 0.20, is refused as \"the document text here is unclear\" (its own chip).\n")
    w("4. **Token budget.** The translation runs on `openai/gpt-oss-20b` (the planned llama-3.1-8b-instant no longer exists on Groq), every question logs the tokens it used and what is left of each model's 200,000-token daily budget, "
      "and `GROQ_API_KEY_FALLBACK` takes over automatically when the first key's daily quota is spent (tested with a mocked client).\n")
    w("5. The 17 real-photograph questions left unscored in Phase 17 are scored: every real-photograph question was re-run with the Phase 18 pipeline.\n")

    w("### A. Clean evaluation, 171 questions (129 answerable, 42 unanswerable), both gates, one scorer\n")
    w(_gate_table(table, [("Threshold -3.75", th), ("Phase 17 gate, new scorer", p17), ("Phase 18", lv)]))
    w("")
    w(table(["Gate", "Answerable correct", "Wrong", "Refusal F1", "Hallucination (answered without a supporting passage)"], [
        ["Threshold -3.75", f"{th['overall']['correct']}/129", str(th['overall']['wrong']), f"{th['overall']['refusal_f1']:.3f}", f"cross-validated {m['threshold_cv_hallucination'] * 100:.1f}% ({th['overall']['unsupported']}/{th['overall']['answered']} in-sample)"],
        ["Phase 17 gate, new scorer", f"{p17['overall']['correct']}/129", str(p17['overall']['wrong']), f"{p17['overall']['refusal_f1']:.3f}", f"{p17['overall']['hallucination_rate'] * 100:.1f}% ({p17['overall']['unsupported']}/{p17['overall']['answered']})"],
        ["Phase 18", f"{lv['overall']['correct']}/129", str(lv['overall']['wrong']), f"{lv['overall']['refusal_f1']:.3f}", f"{lv['overall']['hallucination_rate'] * 100:.1f}% ({lv['overall']['unsupported']}/{lv['overall']['answered']}); no fitted parameter, so no cross-validation applies"],
    ]))
    w("")
    w(f"Refusal reasons (Phase 18): {m['reasons']}. The hallucination figure is computed with the unchanged 50% box-overlap rule: the answers it counts as unsupported are listed below with the quote the model gave.\n")
    w("Not answered correctly, or answered when the document does not say (Phase 18, as scored):\n")
    w(_fail_table(table, m["failures"]))
    w("")
    if m.get("unsupported"):
        w("The answers counted as unsupported (right text, but its box overlaps the gold box by less than the 50% the rule asks):\n")
        w(table(["Id", "Language", "Question", "Answer", "Quote"], [[u["id"], u["lang"], u["question"], _t(u["answer"], 70), _t(u["quote"], 70)] for u in m["unsupported"]]))
        w("")

    w("### B. Does the evidence quote answer the question? (relevance check and prompt rule)\n")
    cal = rel.get("calibration")
    if cal:
        w(f"Calibrated on the **validation split only** ({cal['n_val_answered']} answers, {cal['n_correct']} correct): the lowest cross-encoder score of a correct (question, quote) is {cal['lowest_correct_relevance']:.2f}, "
          f"so the floor is {cal['relevance_floor']:.2f} (minus a margin of 1.0). Correct quotes spread over a wide range (5th percentile {cal['relevance_percentiles_correct']['5']:.2f}, median {cal['relevance_percentiles_correct']['50']:.2f}) "
          f"because a short question and a long table row rarely score high even when the row is exactly the answer.\n")
    w("What any floor would do on the Phase 18 answers (the model's answers before any check; correct answers it would refuse, against wrong or unanswerable-but-answered ones it would catch):\n")
    rows = []
    for f1, f2 in zip(rel["floors_clean"], rel["floors_colloquial"]):
        rows.append([f"{f1['floor']:.2f}", f"{f1['correct_lost']}/{f1['of_correct']}", f"{f2['correct_lost']}/{f2['of_correct']}", f"{f1['bad_caught'] + f2['bad_caught']}/{f1['of_bad'] + f2['of_bad']}",
                     ", ".join(f1['caught_ids'] + f2['caught_ids'])])
    w(table(["Floor", "Correct refused, clean set", "Correct refused, colloquial", "Wrong / unanswerable caught (both sets)", "Which"], rows))
    w("")
    cases = rel.get("cases")
    if cases:
        w("The cases the check was meant to catch, with their (question, quote) scores, next to the lowest scores of CORRECT answers (the first eight are answers the model gave and the verifier accepted in Phase 17, or in Phase 18 on the real photographs):\n")
        w(table(["Case", "Question", "Quote", "Score"], [[x["case"], _t(x["question"], 60), _t(x["quote"], 60), f"{x['score']:.2f}"] for x in cases["cases"] + cases["lowest_correct"]]))
        w("")
    fl = {f["floor"]: f for f in rel["floors_colloquial"]}
    w("**Result.** The reranker cannot tell a real-but-irrelevant quote from a relevant one on this kind of question: the leak cases score between -6.96 and +4.4, the four lowest correct answers between -11.02 and -8.81. "
      f"A floor high enough to catch even one of them (-6.96 and above) refuses {rel['floors_clean'][4]['correct_lost']}+ correct clean-set answers and {fl[-7.0]['correct_lost']}+ correct colloquial answers; "
      "the floor calibrated the specified way (validation split, lowest correct score minus a margin) refuses none and catches none. "
      "What fixed c048 and q134 is the prompt rule alone: the model itself now replies answerable=false for both (no quote was ever produced to score). "
      "So the answer to \"if the floor costs more than one correct answer, try the prompt alone\" is that the prompt alone is what works; the floor stays in as a safety net at the calibrated value and is a no-op in every run reported here.\n")
    render_rest(w, table, rep)


def render_rest(w, table, rep: dict) -> None:
    c, real = rep["colloquial"], rep["real"]
    w("### C. Colloquial and indirect questions, both gates\n")
    w(_gate_table(table, [("Threshold -3.75", c["threshold"]), ("Phase 18", c["llm_verified"])]))
    w("")
    w(f"Refusal reasons (Phase 18): {c['reasons']}.\n")
    if c["failures"]:
        w(_fail_table(table, c["failures"]))
        w("")
    tr = rep.get("translation")
    if tr:
        w(f"**Translation on gpt-oss-20b instead of the 120B:** of {tr['translated']} questions translated both times, {tr['identical']} translations are identical and {len(tr['different'])} differ in wording; "
          f"the final decision changed for {len(tr['outcome_changed'])} question(s) ({', '.join(tr['outcome_changed']) or 'none'}), and in both cases the cause is the Phase 18 prompt rule (c048) or the span check (c026), not the translation. "
          "The 20B model is slightly less literal on the shortest SMS-style questions (\"mujhe kbse jana h\": 120B \"When should I go?\", 20B \"I want to go from where?\"); that question was still answered correctly because the answering call trusts the original question.\n")
        if tr["different"]:
            w(table(["Id", "Question", "120B translation", "20B translation", "Decision 120B -> 20B"],
                    [[d["id"], d["question"], d["old"] or "", d["new"] or "", f"{d['old_decision']} -> {d['new_decision']}"] for d in tr["different"][:12]]))
            w("")

    w("### D. Real photographs through the live server, both gates\n")
    names = {"real_clean": "3 clean real documents (27 questions)", "real_phone": "3 phone photos, first set (25)", "real_phone2": "3 phone photos, second set (66 questions)"}
    rows = []
    for key, label in names.items():
        for gate, lab in (("threshold", "threshold -3.75"), ("llm_verified", "llm_verified")):
            d = real[key][gate]
            if not d:
                continue
            g = lambda k: d.get(k, 0)
            rows.append([label, lab, str(g("answerable correct")), str(g("answerable wrong")), str(g("answerable refused")),
                         f"{g('unanswerable correctly refused')}/{g('unanswerable correctly refused') + g('unanswerable ANSWERED (hallucination)')}",
                         str(g("answerable llm error (not scored)") + g("unanswerable llm error (not scored)"))])
    w(table(["Set", "Gate", "Answerable correct", "wrong", "refused", "Unanswerable refused", "LLM errors (not scored)"], rows))
    w("")
    tu = sum(real[k]["threshold"].get("unanswerable correctly refused", 0) for k in real)
    tn = tu + sum(real[k]["threshold"].get("unanswerable ANSWERED (hallucination)", 0) for k in real)
    lu = sum(real[k]["llm_verified"].get("unanswerable correctly refused", 0) for k in real)
    ln = lu + sum(real[k]["llm_verified"].get("unanswerable ANSWERED (hallucination)", 0) for k in real)
    tc = sum(real[k]["threshold"].get("answerable correct", 0) for k in real)
    lc = sum(real[k]["llm_verified"].get("answerable correct", 0) for k in real)
    w(f"**On the real photographs the trade is visible:** answerable questions answered correctly {tc} (threshold) -> {lc} (llm_verified), but unanswerable questions refused {tu}/{tn} (threshold) -> {lu}/{ln} (llm_verified). "
      "The threshold gate never answered one of the real photographs' unanswerable questions; the llm gate answered three, each time with a quote that exists in the document (see the table and section G).\n")
    bad = [r for n in real.values() for r in n["rows"] if r["verdict"] in ("wrong", "ANSWERED (hallucination)")]
    if bad:
        w("Wrong or answered-but-unanswerable on the real photographs (Phase 18):\n")
        w(table(["Question", "Verdict", "Route / reason", "Answer", "Verified quote"], [[r["q"], r["verdict"], f"{r['route']} {r.get('refusal_reason') or ''}".strip(), _t(r["answer"], 90), _t(r.get("evidence_quote"), 70)] for r in bad]))
        w("")
    sp = rep["span"]
    w(f"**Span-level OCR check:** clean-set answers refused as unclear text: {sp['refused_clean'] or 'none'}; colloquial: {sp['refused_colloquial'] or 'none'}; correct answers lost to it: {sp['correct_lost'] or 'none'}.\n")

    w("### E. Latency and token cost\n")
    lat = rep.get("latency")
    if lat:
        w(table(["Configuration", "n", "Median", "p95", "Median breakdown"], [[k, str(v["n"]), f"{v['median_ms']} ms", f"{v['p95_ms']} ms", str(v["breakdown_median_ms"])] for k, v in lat.items()]))
        w("")
    if rep.get("tokens"):
        w("Tokens used by this phase's own runs (from the accounting file, which also includes the Phase 18 development calls): " +
          "; ".join(f"{k}: {v['tokens']:,} tokens in {v['calls']} calls" for k, v in rep["tokens"].items()) + ". A question costs about 1,100 tokens on the 120B and about 200 on the 20B.\n")

    w("### F. Acceptance criteria\n")
    w(table(["Criterion", "Result", "Evidence"], [[x["name"], "PASS" if x["pass"] else "**FAIL**", x["detail"]] for x in rep["criteria"]]))
    w("")
    w("### G. What did not pass, and why\n")
    w("Nothing below was loosened to change a number. Every item is a trace of an answer the pipeline gave (or refused).\n")
    w("**1. c026 \"kab tak hai internship\" (live repro, and the span check losing a correct answer).** The OCR read the end date of the letter as the Devanagari two followed by \"lst\", so the line says "
      "\"internship will be from Ist july to 2lst august\". The model answered \"Internship 2lst August tak hai\", which matches the answer key (\"2lst\"), but that is a garbled date repeated verbatim, so the span check refused it as unclear text: "
      "exactly what item 3 of the specification asks for, and exactly what the live-repro criterion forbids. The two requirements contradict each other on this one date, so both criteria are reported as failed rather than choosing one. "
      "The start-date questions that share the line (c021, c024, c025) are answered, because their answers do not repeat the garbled token. "
      "A first version of the rule refused every quote that contained a garbled digit token and lost c021 and c024 as well; it was narrowed to \"the answer repeats the token\" after that run. That change was made after seeing those results, and the earlier outputs are kept in eval/results/phase18/_floor9/.\n")
    w("**2. photo_a flowchart (2 of 3 still wrong).** \"What file stores the healing memory?\" is answered \"JSON File\" from the node label \"JSON File: Healing Memory\"; \"retry agent ka output kya hai?\" is answered \"RETRY: AGENT\" from the node label. "
      "The answer keys expect \"healing_history.json\" and \"retry decision\", which the quoted labels do not contain. The label contains the question's words, the relevance scores are +4.4 and -0.77, and the prompt rule about a diagram step's name did not stop the model. "
      "\"What does the RCA Agent output?\" is now correct. This is the limit of a verifier that checks that a quote exists, not that it answers.\n")
    w("**3. The group-number question on the phone lab sheet.** \"What is the group number and class?\" is answered \"Group number is 2 and class is classAtG mmLD\" from \"Group Number Roll Number 2 3c9750? and classAtG mmLD\". "
      "The roll-number questions are refused (the answer repeats the token the OCR read as Devanagari digits with a Latin letter), but this answer does not repeat that token; the junk it does repeat, \"classAtG mmLD\", mixes case inside a word and is not caught by the garble rules (which flag digit/script mixtures and stray symbols). It was a wrong answer in Phase 17 too.\n")
    w("**4. Three unanswerable real-photograph questions answered** (the threshold gate refused all 30 of its kind): \"What fee has been agreed with the lawyer?\" and \"vakeel ki fees kitni tay hui hai?\" are answered \"20\" from OCR noise (\"...for the.20 to the agreed\"; the question set marks the agreed fee as not stated in the document), "
      "and \"case kis court mein chal raha hai?\" is answered with \"Distt. & Sessions Court, Gurugram\", the court named in the advocate's address line, which is not stated as the court of this case (the question set marks it unanswerable). "
      "All three quotes exist in the document, none is flagged as garbled by the rules, and their relevance scores (-4.5, -6.38, -5.48) are higher than those of several correct answers. They are the same kind of failure as the Phase 17 canteen case, on noisier input.\n")
    w("**What this means for the shipped default.** On the 171 clean questions and the colloquial set the llm gate is clearly better and has no wrong answers. On real phone photographs it answers many more questions correctly "
      "(the second phone set: 25 vs 12) but it is the less conservative gate, answering 3 of the 30 unanswerable questions where the threshold gate answered none. "
      "ANSWER_GATE=threshold remains available if refusing everything unsupported matters more than coverage.\n")
    w("### Appendix: the Phase 17 adjudications\n")
    w("eval/testset/adjudications.json still lists the five cases reviewed by hand in Phase 17 (three Roman-Hinglish answers, two box-overlap artifacts). With the script-agnostic scorer the first three are now scored correct automatically. "
      "The two box-overlap cases (q028, q030: the cited chunk is the right text but its box overlaps 48% of the gold box) remain counted as unsupported answers, because the 50% rule is unchanged. No number above comes from the file.\n")

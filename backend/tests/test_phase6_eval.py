"""Phase 6: the evaluation harness, its labeled test set, and the guarantees that the numbers shown to people
(landing page, written summary, config threshold) are the numbers the evaluation actually produced.

Nothing here calls Groq. The real-pipeline test runs EasyOCR + e5 + BM25 + the reranker on a document subset;
the committed LLM answers are checked against the committed LLM cache instead of being re-generated.
"""
import json
import re
from pathlib import Path
from unittest import mock

import pytest

from backend.app.config import get_settings
from eval import documents as D
from eval import metrics as M
from eval import run_eval as RE
from eval import summarize as S
from eval import update_landing as U
from eval.build_testset import TESTSET, build_questions, doc_path, load_docs_json, load_questions, pipeline_doc_id, render_all

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "eval" / "results"
MODES = RE.MODES


@pytest.fixture(scope="module")
def results():
    return json.loads((RESULTS_DIR / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def details():
    return [json.loads(l) for l in (RESULTS_DIR / "details.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


@pytest.fixture(scope="module")
def questions():
    return load_questions()


# ------------------------------------------------------------------ the labeled test set
class TestTestSet:
    def test_size_balance_and_unanswerable_share(self, questions):
        n = len(questions)
        assert 120 <= n <= 250
        langs = {l: sum(q["lang"] == l for q in questions) for l in ("en", "hi", "hinglish")}
        assert max(langs.values()) - min(langs.values()) <= 2, langs
        share = sum(not q["answerable"] for q in questions) / n
        assert 0.20 <= share <= 0.30
        assert {q["kind"] for q in questions} == {"answerable", "near_miss", "off_topic"}
        assert len({q["doc"] for q in questions}) >= 6

    def test_committed_questions_are_not_stale(self, questions):
        generated, _ = build_questions()
        assert generated == questions, "questions.jsonl differs from the generator; run python -m eval.build_testset"
        assert load_docs_json() == build_questions()[1]

    def test_gold_labels_are_well_formed(self, questions):
        docs = load_docs_json()
        for q in questions:
            if not q["answerable"]:
                assert q["gold"] is None and q["answer_keys"] == [] and q["expected_answer"] is None
                continue
            assert q["gold"] and q["answer_keys"] and q["expected_answer"]
            for g in q["gold"]:
                x0, y0, x1, y1 = g["bbox"]
                assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 and g["page"] >= 1
                assert docs[q["doc"]]["blocks"][g["block"]]["bbox"] == g["bbox"]

    def test_every_fact_is_asked_in_all_three_languages(self, questions):
        by_fact = {}
        for q in questions:
            by_fact.setdefault(q["fact"], set()).add(q["lang"])
        assert all(langs == {"en", "hi", "hinglish"} for langs in by_fact.values())

    def test_answer_keys_really_appear_in_the_gold_text(self):
        """The label says where the answer is; make sure the document text there actually contains it."""
        for f in D.FACTS:
            doc = D.DOC_BY_ID[f["doc"]]
            text = " ".join(" ".join(b.cells) if b.cells else b.text for b in doc.blocks if b.id in f["blocks"])
            assert M.answer_has_keys(text, f["keys"]), (f["fact"], f["keys"], text[:120])

    def test_unanswerable_questions_are_really_unanswerable(self):
        """None of the distinguishing terms of an unanswerable ask appears anywhere in its document."""
        absent = {"un_fee_curfew": ["curfew", "छात्रावास"], "un_tt_syllabus": ["syllabus", "पाठ्यक्रम"],
                  "un_sch_hostel": ["छात्रावास", "hostel"], "un_hostel_damage": ["damage", "नुकसान", "जुर्माना", "fine"],
                  "un_lib_journals": ["journal", "e-book", "पत्रिका"], "un_cv_stream": ["stream", "प्रसारण", "online broadcast"],
                  "un_bus_menu": ["menu", "canteen", "कैंटीन", "cafeteria"], "un_cal_pm": ["minister", "प्रधानमंत्री"]}
        assert set(absent) == {u["uid"] for u in D.UNANSWERABLE}
        for u in D.UNANSWERABLE:
            doc = D.DOC_BY_ID[u["doc"]]
            text = " ".join(" ".join(b.cells) if b.cells else b.text for b in doc.blocks).lower()
            for term in absent[u["uid"]]:
                assert term.lower() not in text, (u["uid"], term)

    def test_documents_render_deterministically(self, tmp_path):
        a, b = D.render_doc(D.DOCS[0]), D.render_doc(D.DOCS[0])
        assert a.tobytes() == b.tobytes()
        assert a.size[0] > 1500


# ------------------------------------------------------------------ metrics (pure functions)
class TestMetrics:
    def test_gold_matching_semantics(self):
        gold = {"page": 1, "bbox": [0.08, 0.40, 0.92, 0.43]}
        chunk = lambda box, page=1: {"page": page, "bbox": box}
        assert M.chunk_hits_gold(chunk([0.08, 0.40, 0.60, 0.425]), gold)             # lies inside the block
        assert M.chunk_hits_gold(chunk([0.08, 0.30, 0.92, 0.45]), gold)              # larger merged chunk containing it
        assert M.chunk_hits_gold(chunk([0.08, 0.30, 0.50, 0.42]), gold)              # partial-width region, enough height overlap
        assert not M.chunk_hits_gold(chunk([0.08, 0.44, 0.92, 0.47]), gold)          # the next table row
        assert not M.chunk_hits_gold(chunk([0.08, 0.40, 0.92, 0.43], page=2), gold)  # other page
        assert not M.chunk_hits_gold(chunk([0.95, 0.40, 0.99, 0.43]), gold)          # no horizontal overlap
        assert not M.chunk_hits_gold(chunk([0.08, 0.30, 0.92, 0.405]), gold)         # touches < 50% of the shorter box

    def test_any_of_several_gold_regions_counts(self):
        golds = [{"page": 1, "bbox": [0, .1, 1, .2]}, {"page": 1, "bbox": [0, .5, 1, .6]}]
        hits = [{"chunk": {"page": 1, "bbox": [0, .9, 1, .95]}}, {"chunk": {"page": 1, "bbox": [0, .52, 1, .58]}}]
        assert M.first_hit_rank(hits, golds) == 2 and M.first_hit_rank(hits[:1], golds) is None

    def test_recall_and_mrr(self):
        ranks = [1, 3, None, 5, 2]
        assert M.recall_at(ranks, 1) == 0.2 and M.recall_at(ranks, 3) == 0.6 and M.recall_at(ranks, 5) == 0.8
        assert M.mrr(ranks) == pytest.approx((1 + 1 / 3 + 0 + 1 / 5 + 1 / 2) / 5)
        assert M.recall_at([], 5) == 0.0

    def test_refusal_counts_and_threshold_choice(self):
        scores = [5, 4, 3, -1, -2, -3, M.NEG_INF]
        unans = [False, False, False, True, True, True, True]
        c = M.refusal_counts(scores, unans, 0.0)
        assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (4, 0, 0, 3) and c["f1"] == 1.0 and c["accuracy"] == 1.0
        best = M.best_threshold(scores, unans)
        assert -1 < best["thr"] < 3 and best["f1"] == 1.0                              # lands in the clean gap
        # overlapping scores: the sweep's optimum beats the extremes
        s2 = [3, 1, 2, 0, 2.5, -1]
        u2 = [False, False, False, True, True, True]
        b2 = M.best_threshold(s2, u2)
        assert b2["f1"] >= max(M.refusal_counts(s2, u2, t)["f1"] for t in (-5, 10))

    def test_numbers_and_answer_keys(self):
        assert M.numbers("₹14,000 और १० Nov 2025, 10:00") == ["14000", "10", "2025", "10", "00"]
        assert M.answer_has_keys("The exam fee is ₹1200.", ["1200"])
        assert not M.answer_has_keys("In 2025 it opens", ["5"])                        # "5" must not match "2025"
        assert M.answer_has_keys("5 December 2025", ["5", "dec|दिसंबर"])
        assert M.answer_has_keys("5 दिसंबर 2025", ["5", "dec|दिसंबर"])
        assert not M.answer_has_keys("5 January", ["5", "dec|दिसंबर"])
        assert M.answer_has_keys("छात्राओं को ₹14000 मिलते हैं", ["14000"])

    def test_numeric_grounding_catches_an_invented_number(self):
        assert M.numeric_grounding("The fee is ₹1200 [1]", "Exam Fee ₹1200 15 November") == 1.0
        assert M.numeric_grounding("income below ₹22.5 lakh and 75 % marks", "आय 22 5 लाख से कम, 75% अंक") == 0.5
        assert M.numeric_grounding("Closed on Sundays", "Library hours 9 to 7") is None    # nothing checkable
        assert M.numeric_grounding("[1] it is 10", "at 10:00") == 1.0                      # citation numbers are not claims


# ------------------------------------------------------------------ generation cache semantics (no network)
def test_generation_is_cached_and_no_call_is_made_without_permission(tmp_path, monkeypatch):
    from backend.app.llm import groq_client
    from backend.app.llm.groq_client import LLMResult

    monkeypatch.setattr(RE, "CACHE_PATH", tmp_path / "cache.json")                 # never touch the committed cache
    calls = []
    monkeypatch.setattr(groq_client, "generate", lambda m: (calls.append(m), LLMResult(True, text="₹500【1】"))[1])
    cache, msgs = {}, [{"role": "user", "content": "hi"}]
    assert RE.generate_cached(msgs, cache, allow_calls=False) == {"error": "not_cached"} and calls == []
    first = RE.generate_cached(msgs, cache)
    assert first["answer"] == "₹500[1]" and len(calls) == 1                         # citation brackets normalized
    second = RE.generate_cached(msgs, cache)
    assert second["answer"] == "₹500[1]" and second["cached"] is True and len(calls) == 1
    assert json.loads((tmp_path / "cache.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ the committed results are internally consistent
class TestResultsFile:
    def test_has_every_mode_and_section(self, results):
        assert set(results["modes"]) == set(MODES)
        for m in MODES:
            assert {"retrieval", "refusal", "end_to_end"} <= set(results["modes"][m])
        assert results["meta"]["llm"] is True and results["meta"]["k"] == 5
        assert results["testset"]["n_questions"] == len(load_questions())

    def test_details_reproduce_retrieval_metrics(self, results, details, questions):
        n_answerable = sum(q["answerable"] for q in questions)
        for mode in MODES:
            rows = [r for r in details if r["mode"] == mode]
            assert len(rows) == len(questions)
            ranks = [r["gold_rank"] for r in rows if r["answerable"]]
            assert len(ranks) == n_answerable
            rt = results["modes"][mode]["retrieval"]
            assert M.recall_at(ranks, 5) == pytest.approx(rt["recall@5"])
            assert M.recall_at(ranks, 1) == pytest.approx(rt["recall@1"])
            assert M.mrr(ranks) == pytest.approx(rt["mrr"])

    def test_details_reproduce_end_to_end_metrics(self, results, details):
        for mode in MODES:
            rows = [r for r in details if r["mode"] == mode]
            e = results["modes"][mode]["end_to_end"]
            answered = [r for r in rows if r["decision"] == "answered"]
            assert len(answered) == e["answered"] and e["llm_errors"] == 0
            assert sum(1 for r in answered if not r["supported"]) == e["hallucinated_answers"]
            assert sum(1 for r in rows if r["answerable"] and r.get("correct")) / sum(r["answerable"] for r in rows) == pytest.approx(e["answer_accuracy"])
            g = [r["grounding"] for r in answered if r.get("grounding") is not None]
            assert sum(g) / len(g) == pytest.approx(e["faithfulness"])
            # an unanswerable question that was answered can never count as supported
            assert all(not r["supported"] for r in answered if not r["answerable"])

    def test_every_generated_answer_is_a_real_cached_llm_output(self, details):
        cache = json.loads((RE.CACHE_PATH).read_text(encoding="utf-8"))
        cached = {v["answer"] for v in cache.values()}
        answers = [r["answer"] for r in details if "answer" in r]
        assert len(answers) >= 150 and all(a in cached for a in answers)
        assert {v["model"] for v in cache.values()} <= {results_model for results_model in {get_settings().groq_model, "openai/gpt-oss-120b"}}

    def test_calibrated_threshold_is_the_sweep_optimum(self, results):
        sweep = results["refusal_sweep"]["hybrid_rerank"]
        tc = results["threshold_comparison"]
        best_f1 = max(r["f1"] for r in sweep)
        assert tc["calibrated_metrics"]["f1"] == pytest.approx(best_f1, abs=1e-4)
        assert tc["calibrated"] == results["modes"]["hybrid_rerank"]["refusal"]["best"]["thr"]
        assert tc["calibrated_metrics"]["f1"] >= tc["placeholder_metrics"]["f1"] if "placeholder_metrics" in tc else True

    def test_shipped_threshold_is_the_chosen_operating_point(self, results, details):
        """-3.75 (Phase 16; -3.5 before) is deliberately NOT the measured optimum (-4.26 on the 171-question set after the Phase 8 number fix). Config, .env.example and the documented numbers must agree.

        The optimum is documented in results.json / SUMMARY.md as the thing that was measured and not shipped, for
        demo safety: only 0.04 above the worst unanswerable score; cross-validated by document it refuses 90.5% of unanswerable questions."""
        SHIPPED = -3.75
        assert get_settings().refusal_threshold == SHIPPED
        env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
        assert re.search(r"^REFUSAL_THRESHOLD=-3\.75$", env_example, re.M)
        # the measured optimum is recorded, is different, and is the sweep's best
        tc = results["threshold_comparison"]
        assert tc["calibrated"] == pytest.approx(-4.26, abs=0.01) and SHIPPED != tc["calibrated"]
        # -3.75 sits above the worst unanswerable score (the point of choosing it) and below the answerable median
        sep = results["modes"]["hybrid_rerank"]["refusal"]["separation"]
        assert SHIPPED - sep["unanswerable_max"] >= 0.5 and 0 < tc["calibrated"] - sep["unanswerable_max"] < 0.1
        assert SHIPPED < sep["answerable_median"]
        # at the shipped value every unanswerable question in the labeled set is refused (exact, from stored scores)
        rows = [r for r in details if r["mode"] == "hybrid_rerank"]
        scores = [M.NEG_INF if r["top_score"] is None else r["top_score"] for r in rows]
        c = M.refusal_counts(scores, [not r["answerable"] for r in rows], SHIPPED)
        assert c["fn"] == 0 and c["tp"] == results["testset"]["unanswerable"]
        # and the cross-validated figure that motivated the choice is the one on record
        assert results["modes"]["hybrid_rerank"]["refusal"]["cv"]["recall"] < 1.0

    def test_summary_states_the_decision_and_the_numbers(self, results, details):
        text = (RESULTS_DIR / "SUMMARY.md").read_text(encoding="utf-8")
        assert "The calibrated optimum is -4.26, but -3.75 is what ships." in text
        assert "only 0.04 below -4.26" in text and "At -3.75 the margin is 0.55" in text
        assert "refuses 97.6% of unanswerable questions" in text
        rows = [r for r in details if r["mode"] == "hybrid_rerank"]
        scores = [M.NEG_INF if r["top_score"] is None else r["top_score"] for r in rows]
        c = M.refusal_counts(scores, [not r["answerable"] for r in rows], -3.75)
        assert f"| -3.75 (deployed) | {c['tp']} | {c['fp']} | {c['fn']} | {c['precision']:.2f} | {c['recall']:.2f} | {c['f1']:.3f} | {c['accuracy']:.3f} |" in text

    def test_hybrid_rerank_wins_where_the_summary_says_it_does(self, results):
        r = {m: results["modes"][m]["retrieval"] for m in MODES}
        assert r["hybrid_rerank"]["recall@5"] >= max(r[m]["recall@5"] for m in MODES)
        assert r["hybrid_rerank"]["mrr"] >= max(r[m]["mrr"] for m in MODES)

    def test_summary_markdown_is_in_sync(self, results, details):
        assert (RESULTS_DIR / "SUMMARY.md").read_text(encoding="utf-8") == S.render(results, details)


# ------------------------------------------------------------------ the landing page cannot drift from the results
def landing_problems(html: str, landing: dict, testset: dict) -> list[str]:
    sec = html[html.index('<section id="evaluation"'):html.index("<!-- SHOWCASE -->")]
    problems = []
    found = dict(re.findall(r'data-eval="([^"]+)"[^>]*>([^<]*)<', sec))
    expected = U.expected_values(landing)
    if set(found) != set(expected):
        problems.append(f"data-eval keys differ: {set(found) ^ set(expected)}")
    for k, v in expected.items():
        if found.get(k) != v:
            problems.append(f"{k}: page shows {found.get(k)!r}, results say {v!r}")
    # the bars drawn under each metric
    widths = [int(w) for w in re.findall(r'class="ebar" style="height:8px;border-radius:4px;width:(\d+)%', sec)]
    want = []
    for m in MODES:
        c = landing["cards"][m]
        want += [c["recall5_pct"], 0 if c["faithfulness"] is None else int(round(c["faithfulness"] * 100)), min(100, c["hallucination_pct"] * 3)]
    if widths != want:
        problems.append(f"bar widths {widths} != {want}")
    # the footnote's own numbers
    note = re.search(r"Measured on (\d+) questions over (\d+) synthetic scanned documents \(\d+ notices, \d+ dense-prose; hi · en · hinglish, (\d+)% unanswerable\)", sec)
    if not note:
        problems.append("measured-on footnote missing")
    elif note.groups() != (str(testset["n_questions"]), str(testset["documents"]), str(round(testset["unanswerable_fraction"] * 100))):
        problems.append(f"footnote numbers {note.groups()} do not match the test set")
    # no number may appear anywhere else
    rest = re.sub(r"<span[^>]*data-eval[^>]*>[^<]*</span>", " ", sec)
    rest = re.sub(r"Measured on.*?SUMMARY\.md", " ", rest, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", rest)
    for label in ("BM25", "E5", "@5"):
        text = text.replace(label, " ")
    if re.search(r"\d", text):
        problems.append(f"untagged numbers in the evaluation section: {re.findall(r'.{0,20}\d.{0,12}', text)}")
    for banned in ("pending", "Example figures", "+29", "100 questions"):
        if banned.lower() in sec.lower():
            problems.append(f"leftover placeholder text {banned!r}")
    return problems


class TestLandingMatchesResults:
    def test_every_number_on_the_page_comes_from_results_json(self, results):
        html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
        assert landing_problems(html, results["landing"], results["testset"]) == []

    def test_page_is_exactly_what_the_updater_generates(self):
        assert U.main(["--check"]) == 0

    def test_landing_numbers_are_derived_from_the_modes(self, results):
        assert RE.landing_numbers(results) == results["landing"]

    def test_the_drift_check_actually_detects_drift(self, results):
        """Guard the guard: a hand-edited number, bar or leftover must be reported."""
        html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
        landing, ts = results["landing"], results["testset"]
        edited = html.replace(f'data-eval="hybrid_rerank.recall5_pct" style="font-weight:600;font-size:18px;color:var(--accent)">{landing["cards"]["hybrid_rerank"]["recall5_pct"]}%',
                              'data-eval="hybrid_rerank.recall5_pct" style="font-weight:600;font-size:18px;color:var(--accent)">100%')
        assert edited != html and any("hybrid_rerank.recall5_pct" in p for p in landing_problems(edited, landing, ts))
        sneaky = html.replace("Here is what each stage actually did.", "Here is what each stage actually did (97% better).")
        assert any("untagged numbers" in p for p in landing_problems(sneaky, landing, ts))
        assert any("pending" in p for p in landing_problems(html.replace("Hybrid + reranker", "Hybrid + reranker pending"), landing, ts))

    def test_best_badge_is_only_shown_when_earned(self, results):
        html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
        cards = results["landing"]["cards"]
        rr = cards["hybrid_rerank"]
        earned = all(rr["recall5_pct"] >= c["recall5_pct"] and rr["hallucination_pct"] <= c["hallucination_pct"] for c in cards.values())
        assert (">BEST</span>" in html) == earned and (">DEFAULT</span>" in html) == (not earned)


# ------------------------------------------------------------------ the harness really runs the real pipeline
def test_eval_runs_the_real_pipeline_on_a_subset(tmp_path, results, details, ocr_reader):
    """OCR -> NLP -> chunk -> embed -> FAISS+BM25 -> four retrieval modes, on the library notice, with no fixtures."""
    from backend.app.llm import groq_client
    from backend.app.pipeline import process_document
    from backend.app.rag.retrieve import retrieve
    from backend.app.store.documents import doc_dir

    render_all()                                                                    # deterministic; creates the PNG if missing
    qs = [q for q in load_questions() if q["doc"] == "library"]
    with mock.patch("backend.app.pipeline.process_document", wraps=process_document) as pd, \
         mock.patch("backend.app.rag.retrieve.retrieve", wraps=retrieve) as rt, \
         mock.patch.object(groq_client, "generate", wraps=groq_client.generate) as gen:
        out = RE.run(doc_ids=["library"], use_llm=False, reuse_docs=False, out_dir=tmp_path, verbose=False)

    # real pipeline, really invoked on the rendered scan
    assert pd.call_count == 1 and Path(pd.call_args.args[0]) == doc_path("library")
    stats = out["meta"]["documents_processed"]["library"]
    assert stats["action"] == "processed" and stats["regions"] > 5 and stats["seconds"] > 0
    # real retrieval for every question in every mode; no LLM calls with --no-llm
    assert rt.call_count == len(qs) * len(MODES) and gen.call_count == 0
    # the artifacts are genuine OCR output on disk, not fixtures
    d = doc_dir(pipeline_doc_id("library"))
    chunks = json.loads((d / "index" / "chunks.json").read_text(encoding="utf-8"))
    text = " ".join(c["text"] for c in chunks)
    assert "Undergraduate" in text and re.search(r"[ऀ-ॿ]", text) and (d / "index" / "dense.faiss").exists()
    # every chunk the harness used came from that real index
    rows = [json.loads(l) for l in (tmp_path / "details.jsonl").read_text(encoding="utf-8").splitlines()]
    ids = {c["id"] for c in chunks}
    assert rows and all(set(r.get("context_chunks", [])) <= ids for r in rows)
    # the subset reproduces what the committed full run measured for the same document (OCR/GPU are near-deterministic)
    committed = {(r["id"], r["mode"]): r["gold_rank"] for r in details if r["doc"] == "library"}
    now = {(r["id"], r["mode"]): r["gold_rank"] for r in rows}
    assert set(committed) == set(now)
    same = sum(committed[k] == now[k] for k in committed) / len(committed)
    assert same >= 0.9, f"only {same:.0%} of gold ranks match the committed results"
    for mode in MODES:
        assert 0.0 <= out["modes"][mode]["retrieval"]["recall@5"] <= 1.0

"""Phase 18: the recorded evaluation (eval/results/phase18) is consistent with itself and with SUMMARY.md. Reads stored files only."""
import json
from pathlib import Path

from eval import metrics as M
from eval import phase18_report as R
from eval.phase17_report import jl

ROOT = Path(__file__).resolve().parents[2]
P18 = ROOT / "eval" / "results" / "phase18"


def test_report_json_is_what_the_stored_runs_compute():
    assert json.loads((P18 / "report.json").read_text(encoding="utf-8")) == json.loads(json.dumps(R.build(), ensure_ascii=False))


def test_every_question_is_in_the_runs_exactly_once_and_none_lost_to_an_llm_error():
    for name, n in (("main_llm_verified", 171), ("colloquial_llm_verified", 53), ("main_llm_verified_unans_notrans", 42)):
        rows = jl(P18 / f"{name}.jsonl")
        assert len(rows) == n and len({r["id"] for r in rows}) == n, name
        assert all(not r.get("llm_error") and r["decision"] in ("answered", "refused") for r in rows), name


def test_the_scorer_is_the_same_for_both_gates_and_recomputes_every_correct_flag():
    keys = R._main_keys()
    for r in jl(P18 / "main_llm_verified.jsonl"):
        if r["decision"] == "answered" and keys[r["id"]]["answerable"]:
            assert bool(r["correct"]) == M.answer_has_keys(r["answer"], keys[r["id"]]["answer_keys"]), r["id"]


def test_the_headline_numbers_and_that_no_wrong_answer_is_hiding_in_the_clean_eval():
    rep = json.loads((P18 / "report.json").read_text(encoding="utf-8"))
    lv, th = rep["main"]["llm_verified"]["overall"], rep["main"]["threshold"]["overall"]
    assert th["correct"] == 120 and th["unanswerable_refused"] == 42            # the threshold gate is unchanged by the scorer
    assert lv["answerable"] == 129 and lv["unanswerable_refused"] == 42 and lv["wrong"] == 0 and lv["correct"] >= 120


def test_every_real_photograph_question_is_scored_or_listed_as_unscored():
    rep = json.loads((P18 / "report.json").read_text(encoding="utf-8"))
    for name, n in (("real_clean", 27), ("real_phone", 25), ("real_phone2", 66)):
        assert len(rep["real"][name]["rows"]) == n
        s = rep["real"][name]["llm_verified"]
        assert sum(s.values()) == n


def test_the_calibration_was_done_on_validation_questions_only():
    cal = json.loads((P18 / "calibration.json").read_text(encoding="utf-8"))
    ids = {q["id"] for q in R._main_keys().values()} | {q["id"] for q in R._colloquial_keys().values()}
    assert not (ids & {x["id"] for x in cal["not_correct"]})                    # no clean-eval or colloquial question in the calibration set
    from backend.app.config import get_settings
    s = get_settings()
    assert s.relevance_floor == cal["relevance_floor"] and s.span_conf_min == cal["span_conf_min"]

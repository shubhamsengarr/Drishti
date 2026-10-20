"""Phase 17: the recorded evaluation (eval/results/phase17) is consistent with itself, with the specification's criteria and with SUMMARY.md.
These read stored files only (no models, no network); they fail if someone edits a number by hand or re-runs one part without the report."""
import json
from pathlib import Path

from eval import phase17_report as R

ROOT = Path(__file__).resolve().parents[2]
P17 = ROOT / "eval" / "results" / "phase17"


def test_report_json_is_what_the_stored_runs_compute():
    assert json.loads((P17 / "report.json").read_text(encoding="utf-8")) == json.loads(json.dumps(R.build(), ensure_ascii=False))


def test_every_question_of_the_clean_and_colloquial_sets_is_in_the_runs_exactly_once():
    for name, n in (("main_llm_verified", 171), ("main_llm_verified_notrans", 171), ("colloquial_llm_verified", 53), ("colloquial_threshold", 53)):
        ids = [r["id"] for r in R.jl(P17 / f"{name}.jsonl")]
        assert len(ids) == n and len(set(ids)) == n, name


def test_no_llm_failure_is_hiding_inside_the_scored_eval_runs():
    for name in ("main_llm_verified", "main_llm_verified_notrans", "colloquial_llm_verified", "colloquial_threshold"):
        assert all(not r.get("llm_error") for r in R.jl(P17 / f"{name}.jsonl")), name


def test_headline_numbers_and_the_criteria_the_specification_asks_for():
    rep = json.loads((P17 / "report.json").read_text(encoding="utf-8"))
    m, c = rep["main"], rep["colloquial"]
    assert m["threshold"]["overall"]["correct"] == 120 and m["llm_verified"]["overall"]["correct"] == 125
    assert m["llm_verified"]["overall"]["unanswerable_refused"] == 42 and m["threshold"]["overall"]["unanswerable_refused"] == 42
    assert c["llm_verified"]["overall"]["unanswerable"] == 18 and c["llm_verified"]["overall"]["answerable"] == 35
    names = [x["name"] for x in rep["criteria"]]
    assert len(names) == 6 and any("Hinglish" in n for n in names)
    hinglish = [x for x in rep["criteria"] if "Hinglish" in x["name"]][0]
    assert hinglish["pass"] is False          # reported as failed on purpose: 39 -> 39 as scored on the clean set (see SUMMARY.md); nothing was loosened


def test_adjudications_name_real_questions_and_change_only_the_reviewed_ones():
    adj = json.loads((ROOT / "eval" / "testset" / "adjudications.json").read_text(encoding="utf-8"))
    ids = {r["id"] for r in R.jl(P17 / "main_llm_verified.jsonl")}
    assert set(adj["correct"]) | set(adj["supported"]) <= ids
    rep = json.loads((P17 / "report.json").read_text(encoding="utf-8"))
    assert rep["main"]["llm_verified_adjudicated"]["overall"]["correct"] - rep["main"]["llm_verified"]["overall"]["correct"] == len(adj["correct"])


def test_real_photograph_rows_from_an_llm_outage_are_never_counted_as_answers():
    for name in ("real_clean", "real_phone", "real_phone2"):
        scored = R.real_set()[name]["llm_verified"]
        total = sum(scored.values())
        rows = [q for d in json.loads((P17 / f"{name}.json").read_text(encoding="utf-8"))["documents"].values() for q in d["questions"]]
        assert total == len(rows)
        outage = sum(1 for q in rows if q["route"] in ("extractive_fallback", "llm_unavailable") or "llm_error" in q["route"])
        assert scored.get("answerable llm error (not scored)", 0) + scored.get("unanswerable llm error (not scored)", 0) == outage

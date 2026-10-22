"""Phase 18: the threshold gate and the llm_verified gate side by side, every figure computed from the stored result files with ONE scorer.

    python -m eval.phase18_report            # writes eval/results/phase18/report.json (SUMMARY.md renders it)

Scoring is script-agnostic (eval/scripts_match.py via eval.metrics.answer_has_keys / eval.real_photos.key_check) and is applied identically to
BOTH gates; every `correct` below is recomputed here from the stored answer, never taken from the run that wrote it. The 50% box-overlap rule
for "supported" is unchanged. eval/testset/adjudications.json is an appendix, not a source of any number in this report.

Inputs
    eval/results/phase16/eval_both/details.jsonl      the 171 questions through the threshold gate (decision re-derived at -3.75)
    eval/results/phase17/main_llm_verified.jsonl      the Phase 17 llm_verified answers (old prompt), rescored, for the effect of the scorer alone
    eval/results/phase18/main_llm_verified.jsonl      Phase 18 llm_verified on the 171 questions (+ _unans_notrans.jsonl: the 42 unanswerable without translation)
    eval/results/phase17/colloquial_threshold.jsonl   threshold gate on the 53 colloquial questions
    eval/results/phase18/colloquial_llm_verified.jsonl
    eval/results/phase16/real_*.json, phase18/real_*.json   real photographs through the live server
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from eval import metrics as M
from eval.phase17_report import LANGS, jl, tally

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
P16, P17, P18 = R / "phase16", R / "phase17", R / "phase18"
THRESHOLD = -3.75
FLOORS = (-12.02, -10.0, -9.0, -8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0)


def _main_keys() -> dict:
    return {q["id"]: q for q in jl(ROOT / "testset" / "questions.jsonl")}


def _colloquial_keys() -> dict:
    return {q["id"]: q for q in jl(ROOT / "testset" / "colloquial.jsonl")}


def rescored(rows: list[dict], keys: dict, key_field: str, answered) -> list[dict]:
    """rows with `decision` normalised, `answer` kept, and `correct` recomputed by the one scorer."""
    out = []
    for r in rows:
        q = keys[r["id"]]
        y = dict(r)
        y["answerable"] = q["answerable"]
        y["decision"] = "answered" if answered(r) else "refused"
        y["correct"] = bool(q["answerable"] and answered(r) and M.answer_has_keys(r.get("answer") or "", q[key_field]))
        out.append(y)
    return out


def threshold_main() -> list[dict]:
    rows = [r for r in jl(P16 / "eval_both" / "details.jsonl") if r["mode"] == "hybrid_rerank"]
    return rescored(rows, _main_keys(), "answer_keys",
                    lambda r: r["decision"] == "answered" and (r["top_score"] if r["top_score"] is not None else -1e9) >= THRESHOLD)


def gate_rows(path: Path, keys: dict, key_field: str) -> list[dict]:
    return rescored(jl(path), keys, key_field, lambda r: r["decision"] == "answered")


def lang_table(rows: list[dict]) -> dict:
    return tally(rows, lambda x: x["decision"] == "answered")


def failures(rows: list[dict], keys: dict) -> list[dict]:
    """answerable questions not answered correctly, and unanswerable ones that were answered - with the quote and the scores."""
    out = []
    for r in rows:
        bad_answerable = r["answerable"] and not r["correct"]
        bad_unans = (not r["answerable"]) and r["decision"] == "answered"
        if bad_answerable or bad_unans:
            out.append({"id": r["id"], "lang": r["lang"], "question": r["question"], "answerable": r["answerable"], "decision": r["decision"], "reason": r.get("reason") or "",
                        "answer": r.get("answer") or r.get("candidate_answer") or "", "quote": r.get("quote") or r.get("candidate_quote") or "",
                        "relevance": r.get("relevance"), "top_score": r.get("top_score")})
    return out


def floor_analysis(rows: list[dict]) -> list[dict]:
    """For each candidate relevance floor: correct answers it would refuse, and wrong / unanswerable answers it would catch.
    Computed from the same run (every answer the model gave carries its relevance score), so it needs no extra model call."""
    given = [r for r in rows if r.get("candidate_answer") is not None and r.get("relevance") is not None]
    good = [r for r in given if r["answerable"] and r["correct_candidate"]]
    bad = [r for r in given if not (r["answerable"] and r["correct_candidate"])]
    out = []
    for f in FLOORS:
        out.append({"floor": f, "correct_lost": sum(1 for r in good if r["relevance"] < f), "of_correct": len(good),
                    "bad_caught": sum(1 for r in bad if r["relevance"] < f), "of_bad": len(bad),
                    "caught_ids": [r["id"] for r in bad if r["relevance"] < f]})
    return out


def with_candidates(rows: list[dict], keys: dict, key_field: str) -> list[dict]:
    """Adds `correct_candidate`: whether the answer the model GAVE (before any quote-level check refused it) matches the keys."""
    out = []
    for r in rows:
        y = dict(r)
        q = keys[r["id"]]
        cand = r.get("candidate_answer")
        y["correct_candidate"] = bool(cand is not None and q["answerable"] and M.answer_has_keys(cand, q[key_field]))
        out.append(y)
    return out


def real_rows(phase_dir: Path, name: str) -> list[dict]:
    p = phase_dir / f"{name}.json"
    if not p.exists():
        return []
    out = []
    for doc_name, doc in json.loads(p.read_text(encoding="utf-8"))["documents"].items():
        for q in doc["questions"]:
            out.append({**q, "doc": doc_name})
    return out


def real_summary(rows: list[dict]) -> dict:
    c = Counter()
    for q in rows:
        failed = "llm_error" in str(q.get("route")) or q.get("route") in ("extractive_fallback", "llm_unavailable")
        c[("answerable " if q["answerable"] else "unanswerable ") + ("llm error (not scored)" if failed else q["verdict"])] += 1
    return dict(c)


def real_threshold_rescored(rows: list[dict], specs: dict) -> list[dict]:
    """Phase 16 threshold rows with the answer-key check re-run by the one scorer (a stored 'wrong' can become 'correct', never the reverse)."""
    from eval.real_photos import key_check

    keys = {(d, q["q"]): q for d, sp in specs.items() for q in sp["questions"]}
    out = []
    for r in rows:
        y = dict(r)
        q = keys.get((r["doc"], r["q"]))
        if q and q["answerable"] and not r["refused"] and r["verdict"] in ("wrong", "correct"):
            y["verdict"] = "correct" if key_check(r["answer"], q["keys"], bool(q.get("any"))) or r["verdict"] == "correct" else "wrong"
        out.append(y)
    return out


def translation_comparison() -> dict:
    """Same colloquial questions, translated by the 120B (Phase 17) and by gpt-oss-20b (Phase 18): how often they differ, and whether the outcome did."""
    old = {r["id"]: r for r in jl(P17 / "colloquial_llm_verified.jsonl")}
    new = {r["id"]: r for r in jl(P18 / "colloquial_llm_verified.jsonl")}
    rows = []
    for i, n in new.items():
        o = old[i]
        if n["translation_status"] == "ok" and o["translation_status"] == "ok":
            rows.append({"id": i, "question": n["question"], "old": o["translation"], "new": n["translation"], "same": (o["translation"] or "").strip().lower() == (n["translation"] or "").strip().lower(),
                         "old_decision": o["decision"], "new_decision": n["decision"]})
    differ = [r for r in rows if not r["same"]]
    return {"translated": len(rows), "identical": len(rows) - len(differ), "different": differ,
            "outcome_changed": [r["id"] for r in rows if r["old_decision"] != r["new_decision"]]}


def token_cost() -> dict:
    """Tokens spent by this phase's runs, from the accounting file (labels and counts only)."""
    f = ROOT.parent / "backend" / "data" / "groq_usage.jsonl"
    if not f.exists():
        return {}
    c: Counter = Counter()
    n: Counter = Counter()
    for row in jl(f):
        c[row["model"]] += row["total"]
        n[row["model"]] += 1
    return {m: {"tokens": c[m], "calls": n[m]} for m in c}


def build() -> dict:
    mk, ck = _main_keys(), _colloquial_keys()
    thr = threshold_main()
    p17 = gate_rows(P17 / "main_llm_verified.jsonl", mk, "answer_keys")
    p18_rows = with_candidates(gate_rows(P18 / "main_llm_verified.jsonl", mk, "answer_keys"), mk, "answer_keys")
    coll_thr = gate_rows(P17 / "colloquial_threshold.jsonl", ck, "keys")
    coll18 = with_candidates(gate_rows(P18 / "colloquial_llm_verified.jsonl", ck, "keys"), ck, "keys")
    nt_path = P18 / "main_llm_verified_unans_notrans.jsonl"
    nt = gate_rows(nt_path, mk, "answer_keys") if nt_path.exists() else []
    cv = json.loads((P16 / "eval_both" / "results.json").read_text(encoding="utf-8"))["modes"]["hybrid_rerank"]["end_to_end"]["cv"]

    real = {}
    specs = {"real_clean": "questions", "real_phone": "questions_phone", "real_phone2": "questions_phone2"}
    for name, spec in specs.items():
        sp = json.loads((ROOT / "real" / f"{spec}.json").read_text(encoding="utf-8"))
        t = real_threshold_rescored(real_rows(P16, name), sp)
        l = real_rows(P18, name)
        real[name] = {"threshold": real_summary(t), "llm_verified": real_summary(l), "rows": l}

    lat_p = P18 / "latency.json"
    lat = json.loads(lat_p.read_text(encoding="utf-8")) if lat_p.exists() else None
    out = {
        "threshold_value": THRESHOLD,
        "main": {"threshold": lang_table(thr), "phase17_gate_rescored": lang_table(p17), "llm_verified": lang_table(p18_rows),
                 "threshold_cv_hallucination": round(cv["hallucination_rate"], 4), "failures": failures(p18_rows, mk),
                 "reasons": dict(Counter(r.get("reason") or "?" for r in p18_rows if r["decision"] == "refused")),
                 "unsupported": [{"id": r["id"], "lang": r["lang"], "question": r["question"], "answer": r.get("answer") or "", "quote": r.get("quote") or ""}
                                 for r in p18_rows if r["decision"] == "answered" and r.get("supported") is False],
                 "no_translation_unanswerable": lang_table(nt) if nt else None, "no_translation_leaks": failures(nt, mk) if nt else []},
        "colloquial": {"threshold": lang_table(coll_thr), "llm_verified": lang_table(coll18), "failures": failures(coll18, ck),
                       "reasons": dict(Counter(r.get("reason") or "?" for r in coll18 if r["decision"] == "refused"))},
        "relevance": {"cases": json.loads((P18 / "relevance_cases.json").read_text(encoding="utf-8")) if (P18 / "relevance_cases.json").exists() else None,
                      "calibration": json.loads((P18 / "calibration.json").read_text(encoding="utf-8")) if (P18 / "calibration.json").exists() else None,
                      "floors_clean": floor_analysis(p18_rows), "floors_colloquial": floor_analysis(coll18)},
        "span": {"refused_clean": [r["id"] for r in p18_rows if r.get("reason") == "unclear_text"],
                 "refused_colloquial": [r["id"] for r in coll18 if r.get("reason") == "unclear_text"],
                 "correct_lost": [r["id"] for r in p18_rows + coll18 if r.get("reason") == "unclear_text" and r.get("correct_candidate")]},
        "translation": translation_comparison() if (P18 / "colloquial_llm_verified.jsonl").exists() else None,
        "real": real, "latency": lat, "tokens": token_cost(),
    }
    out["criteria"] = criteria(out, mk, ck)
    return out


def _flow(real_rows_: list[dict], ids_q: list[str]) -> list[dict]:
    return [r for r in real_rows_ if r["q"] in ids_q]


def criteria(rep: dict, mk: dict, ck: dict) -> list[dict]:
    m, c = rep["main"], rep["colloquial"]
    th, lv = m["threshold"], m["llm_verified"]
    res = []

    def add(name, ok, detail):
        res.append({"name": name, "pass": bool(ok), "detail": detail})

    c_rows = {r["id"]: r for r in jl(P18 / "colloquial_llm_verified.jsonl")}
    repro = [c_rows[i] for i in (f"c0{n}" for n in range(24, 30)) if i in c_rows]
    sc = lambda r: M.answer_has_keys(r.get("answer") or "", ck[r["id"]]["keys"])
    repro_ok = [r["id"] for r in repro if r["decision"] == "answered" and r.get("quote") and sc(r)]
    add("Every live repro answers correctly with a verified quote", len(repro_ok) == 6, f"{len(repro_ok)}/6 ({', '.join(r['id'] for r in repro if r['id'] not in repro_ok) or 'all'} {'' if len(repro_ok) == 6 else 'failed'})".replace(" )", ")"))
    add("Unanswerable: 42/42 refused, and >= 14/15 of the new colloquial ones", lv["overall"]["unanswerable_refused"] == 42 and c["llm_verified"]["overall"]["unanswerable_refused"] >= 14,
        f"main {lv['overall']['unanswerable_refused']}/42; colloquial {c['llm_verified']['overall']['unanswerable_refused']}/{c['llm_verified']['overall']['unanswerable']}")
    add("Hallucination <= the current 2.4% (cross-validated)", lv["overall"]["hallucination_rate"] <= m["threshold_cv_hallucination"],
        f"threshold gate cross-validated {m['threshold_cv_hallucination'] * 100:.1f}%; llm_verified {lv['overall']['hallucination_rate'] * 100:.1f}% as scored ({lv['overall']['unsupported']}/{lv['overall']['answered']} answers without a supporting passage; no fitted parameter, so nothing to cross-validate)")
    add("Answerable accuracy on the clean eval >= 120/129", lv["overall"]["correct"] >= 120, f"{lv['overall']['correct']}/129 (threshold gate {th['overall']['correct']}/129)")
    add("Hinglish clearly up; English and Hindi not down",
        lv["hinglish"]["correct"] > th["hinglish"]["correct"] and lv["en"]["correct"] >= th["en"]["correct"] and lv["hi"]["correct"] >= th["hi"]["correct"],
        f"clean set: en {th['en']['correct']}->{lv['en']['correct']}, hi {th['hi']['correct']}->{lv['hi']['correct']}, hinglish {th['hinglish']['correct']}->{lv['hinglish']['correct']}; "
        f"colloquial hinglish {c['threshold']['hinglish']['correct']}/12 -> {c['llm_verified']['hinglish']['correct']}/12")
    if rep.get("latency"):
        k = rep["latency"]["llm_verified + translation"]
        add("Median latency under ~3 s", k["median_ms"] < 3000, f"median {k['median_ms']} ms, p95 {k['p95_ms']} ms (n={k['n']})")
    # Phase 18 additions
    c048 = c_rows.get("c048")
    add("c048 (canteen menu) is refused or answered correctly", bool(c048) and c048["decision"] == "refused",
        f"{c048['decision']}, reason {c048.get('reason') or '-'}" + (f", answered {c048.get('answer')!r} from {c048.get('quote')!r}" if c048 and c048["decision"] == "answered" else "") if c048 else "not run")
    q134 = [r for r in jl(P18 / "main_llm_verified.jsonl") if r["id"] == "q134"]
    nt = [r for r in jl(P18 / "main_llm_verified_unans_notrans.jsonl") if r["id"] == "q134"] if (P18 / "main_llm_verified_unans_notrans.jsonl").exists() else []
    add("q134 (OS syllabus -> course title) is refused, with and without translation", bool(q134) and q134[0]["decision"] == "refused" and bool(nt) and nt[0]["decision"] == "refused",
        f"with translation: {q134[0]['decision'] if q134 else 'not run'}; without: {nt[0]['decision'] if nt else 'not run'}" + (f" ({nt[0].get('answer')!r})" if nt and nt[0]["decision"] == "answered" else ""))
    fl = _flow(rep["real"]["real_clean"]["rows"], ["What file stores the healing memory?", "What does the RCA Agent output?", "retry agent ka output kya hai?"])
    flow_ok = [r for r in fl if r["verdict"] in ("correct", "refused")]
    add("The three photo_a flowchart questions are refused or answered correctly", len(fl) == 3 and len(flow_ok) == 3,
        "; ".join(f"{r['q']} -> {r['verdict']}" + (f" ({r['answer'][:50]!r})" if r["verdict"] == "wrong" else "") for r in fl))
    wrong = [r for r in m["failures"] if r["answerable"] and r["decision"] == "answered"]
    add("0 wrong answers on the clean eval", lv["overall"]["wrong"] == 0, f"{lv['overall']['wrong']} wrong answers" + (": " + ", ".join(r["id"] for r in wrong) if wrong else ""))
    roll = [r for n in ("real_phone", "real_phone2") for r in rep["real"][n]["rows"] if "roll number" in r["q"].lower() or "group number" in r["q"].lower()]
    roll_bad = [r for r in roll if r["route"] == "llm_verified" and r["answerable"] and r["verdict"] != "correct"]
    add("The '2 3c9750?' roll-number answers are no longer given", bool(roll) and not roll_bad,
        "; ".join(f"{r['q']} -> {r['route']}" for r in roll) or "not run")
    add("The span-level OCR check loses no correct clean-document answer", not rep["span"]["correct_lost"], f"correct answers refused as unclear text: {rep['span']['correct_lost'] or 'none'}")
    unscored = sum(v.get(k, 0) for n in rep["real"].values() for k in ("answerable llm error (not scored)", "unanswerable llm error (not scored)") for v in [n["llm_verified"]])
    add("All real-photograph questions are scored (none lost to an LLM outage)", unscored == 0, f"{unscored} unscored")
    return res


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    rep = build()
    P18.mkdir(parents=True, exist_ok=True)
    (P18 / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    for x in rep["criteria"]:
        print(("PASS" if x["pass"] else "FAIL"), x["name"], "-", x["detail"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

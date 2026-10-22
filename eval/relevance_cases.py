"""Phase 18: the cross-encoder score of (question, evidence quote) for the cases the relevance check was meant to catch, next to correct answers.

    python -m eval.relevance_cases      # writes eval/results/phase18/relevance_cases.json

The leak cases come from the Phase 17 runs (the prompt rule of Phase 18 refuses them before any score is needed), so the scores show whether a
FLOOR could have caught them: it could not, they sit among the scores of correct answers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from backend.app.rag.retrieve import prepare_query
    from backend.app.rag.spans import relevance_score

    def score(question, translation, quote):
        qs = [prepare_query(question)] + ([prepare_query(translation)] if translation else [])
        return round(relevance_score(qs, quote), 2)

    cases = []
    jl = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in jl(R / "phase17" / "colloquial_llm_verified.jsonl"):
        if r["id"] == "c048":
            cases.append({"case": "c048 canteen menu -> meal timings row (Phase 17 answer)", "question": r["question"], "quote": r["quote"], "score": score(r["question"], r.get("translation"), r["quote"])})
    for r in jl(R / "phase17" / "main_llm_verified_notrans.jsonl"):
        if r["id"] == "q134":
            cases.append({"case": "q134 OS syllabus -> course title, no translation (Phase 17 answer)", "question": r["question"], "quote": r["quote"], "score": score(r["question"], None, r["quote"])})
    doc = json.loads((R / "phase17" / "real_clean.json").read_text(encoding="utf-8"))["documents"]["photo_a"]
    for q in doc["questions"]:
        if q["verdict"] == "wrong" and q.get("evidence_quote"):
            cases.append({"case": "photo_a flowchart node label (Phase 17 answer)", "question": q["q"], "quote": q["evidence_quote"], "score": score(q["q"], None, q["evidence_quote"])})
    for name in ("real_phone", "real_phone2"):
        for d in json.loads((R / "phase18" / f"{name}.json").read_text(encoding="utf-8"))["documents"].values():
            for q in d["questions"]:
                if q["verdict"].startswith("ANSWERED") and q.get("evidence_quote"):
                    cases.append({"case": f"{name}: unanswerable question answered (Phase 18)", "question": q["q"], "quote": q["evidence_quote"], "score": score(q["q"], None, q["evidence_quote"])})
    ok = [r for f in ("main_llm_verified", "colloquial_llm_verified") for r in jl(R / "phase18" / f"{f}.jsonl") if r.get("candidate_correct") and r.get("relevance") is not None]
    ok.sort(key=lambda r: r["relevance"])
    lowest = [{"case": "correct answer (Phase 18), among the lowest scores", "question": r["question"], "quote": r["candidate_quote"], "score": r["relevance"]} for r in ok[:4]]
    out = {"cases": cases, "lowest_correct": lowest}
    (R / "phase18" / "relevance_cases.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for c in cases + lowest:
        print(c["score"], "|", c["case"], "|", c["question"], "|", c["quote"][:60])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

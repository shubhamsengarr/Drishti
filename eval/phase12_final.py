"""Phase 12: deployment numbers on the held-out test at FIXED thresholds (chosen on the calibration documents, never on the test).

    python -m eval.phase12_final

Uses the per-question records of the Phase 11 end-to-end runs (eval/results/phase11/{pretrained,finetuned}/details.jsonl): every question
carries its top rerank score and, when it was answered at the lower in-sample threshold, its real Groq answer and correctness. At any
higher threshold t a question is refused if its top score < t, otherwise it keeps that answer (or the LLM's own refusal). No new LLM
calls are needed as long as t is not below the in-sample threshold of that run (checked).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from eval import metrics as M

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "phase12_final.json"


def deploy(details: list[dict], qs: dict, thr: float, run_thr: float) -> dict:
    assert thr >= run_thr - 1e-9, "threshold below the run's own; answers for newly answered questions do not exist"
    rows = [r for r in details if r["mode"] == "hybrid_rerank"]
    out = {"threshold": thr, "answerable": 0, "correct": 0, "wrong": 0, "refused": 0, "unanswerable": 0, "unanswerable_refused": 0, "unanswerable_answered": 0}
    tops, unans = [], []
    by_family = {}
    for r in rows:
        q = qs[r["id"]]
        top = M.NEG_INF if r["top_score"] is None else r["top_score"]
        answered = top >= thr and r.get("decision") == "answered"
        f = by_family.setdefault(q["family"], {"answerable": 0, "correct": 0, "wrong": 0, "refused": 0, "unanswerable_answered": 0})
        if q["answerable"]:
            out["answerable"] += 1; f["answerable"] += 1
            if not answered:
                out["refused"] += 1; f["refused"] += 1
            elif r.get("correct"):
                out["correct"] += 1; f["correct"] += 1
            else:
                out["wrong"] += 1; f["wrong"] += 1
        else:
            out["unanswerable"] += 1
            if answered:
                out["unanswerable_answered"] += 1; f["unanswerable_answered"] += 1
            else:
                out["unanswerable_refused"] += 1
        tops.append(top); unans.append(not q["answerable"])
    rc = M.refusal_counts(tops, unans, thr)
    out["refusal_f1_score_threshold"] = round(rc["f1"], 3)
    out["refusal_accuracy"] = round(rc["accuracy"], 3)
    out["by_family"] = by_family
    return out


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    qs = {q["id"]: q for q in map(json.loads, (ROOT / "testset" / "questions.jsonl").read_text(encoding="utf-8").splitlines())}
    cal = json.loads((ROOT / "results" / "phase12_calibration.json").read_text(encoding="utf-8"))["models"]
    res = {}
    plan = [("pretrained at -3.5 (shipped)", "pretrained", -3.5),
            ("fine-tuned at the calibration operating point (primary)", "finetuned", cal["finetuned"]["operating_threshold"]),
            ("fine-tuned at the calibration optimum (secondary)", "finetuned", cal["finetuned"]["optimum"])]
    for label, run, thr in plan:
        d = ROOT / "results" / "phase11" / run
        details = [json.loads(l) for l in (d / "details.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        r = json.loads((d / "results.json").read_text(encoding="utf-8"))
        run_thr = r["modes"]["hybrid_rerank"]["end_to_end"]["threshold"]
        out = deploy(details, qs, thr, run_thr)
        out["recall@5"] = r["modes"]["hybrid_rerank"]["retrieval"]["recall@5"]
        out["recall@1"] = r["modes"]["hybrid_rerank"]["retrieval"]["recall@1"]
        out["mrr"] = r["modes"]["hybrid_rerank"]["retrieval"]["mrr"]
        res[label] = out
        print(f"{label:58} thr={thr:+.2f}  correct {out['correct']}/{out['answerable']}  wrong {out['wrong']}  refused {out['refused']}  "
              f"unanswerable answered {out['unanswerable_answered']}/{out['unanswerable']}  refusal F1 {out['refusal_f1_score_threshold']}  "
              f"notice {out['by_family']['notice']}")
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

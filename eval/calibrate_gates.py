"""Phase 18: calibrate the two quote-level gates on the VALIDATION split only (never on the locked evaluation sets).

    python -m eval.calibrate_gates

Input: eval/results/phase17/val_llm_verified_k6.jsonl (validation questions answered by the llm_verified gate, stored quotes and translations).
  relevance floor   = the lowest cross-encoder score of (question, quote) over the CORRECT answers, minus a margin of 1.0 logit
  span confidence   = the lowest OCR-box confidence behind a correct quote, minus a margin of 0.05
  garble            = no correct validation quote may contain a garbled token that carries a digit (checked, not tuned)
It also lists what the floor does to the validation answers that were wrong / unanswerable-but-answered, for transparency.
Output: eval/results/phase18/calibration.json. The chosen values are written into backend/app/config.py by hand, with this file as the evidence.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "phase18"
REL_MARGIN, CONF_MARGIN = 1.0, 0.05


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from backend.app.config import get_settings
    from backend.app.pipeline import process_document
    from backend.app.rag.retrieve import prepare_query
    from backend.app.rag.spans import region_for_quote, relevance_score, span_stats
    from backend.app.store.documents import load_regions
    from eval import build_traindata as B

    s = get_settings()
    rows = [json.loads(l) for l in (ROOT / "results" / "phase17" / "val_llm_verified_k6.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    answered = [r for r in rows if r["decision"] == "answered" and r["quote"]]
    for doc in sorted({r["doc"] for r in answered}):             # attach per-box OCR confidence to the validation documents (same OCR, same chunks)
        pid = f"train_{doc}"
        if not any(r.get("cells") for r in load_regions(pid)["regions"]):
            process_document(B.DOCS_DIR / f"{doc}.png", doc_id=pid)
    recs = []
    for r in answered:
        queries = [prepare_query(r["question"])] + ([prepare_query(r["translation"])] if r.get("translation") else [])
        reg = region_for_quote(load_regions(f"train_{r['doc']}")["regions"], r["quote"], s.quote_min_ratio)
        st = span_stats(reg, r["quote"])
        recs.append({"id": r["id"], "question": r["question"], "quote": r["quote"], "answerable": r["answerable"], "correct": bool(r.get("correct")),
                     "relevance": round(relevance_score(queries, r["quote"]), 3), "span": st})
    good = [x for x in recs if x["correct"]]
    rel_min = min(x["relevance"] for x in good)
    confs = [x["span"]["min_conf"] for x in good if x["span"] and x["span"]["min_conf"] is not None]
    out = {"n_val_answered": len(recs), "n_correct": len(good), "lowest_correct_relevance": rel_min, "relevance_floor": round(rel_min - REL_MARGIN, 2),
           "lowest_correct_span_conf": min(confs), "span_conf_min": round(min(confs) - CONF_MARGIN, 2),
           "correct_with_digit_garbled_token": [x["id"] for x in good if x["span"] and x["span"]["digit_garbled"]],
           "not_correct": [{k: x[k] for k in ("id", "question", "quote", "answerable", "relevance")} for x in recs if not x["correct"]],
           "relevance_percentiles_correct": {p: sorted(x["relevance"] for x in good)[int(p / 100 * (len(good) - 1))] for p in (0, 5, 25, 50)}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "not_correct"}, ensure_ascii=False, indent=1))
    for x in out["not_correct"]:
        print("not correct:", x)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

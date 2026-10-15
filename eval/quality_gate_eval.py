"""Phase 10: evidence for the OCR-quality gate, and its cost on documents that already work.

    python -m eval.quality_gate_eval

  1. Distribution: OCR confidence and garble ratio of the top passage behind every ANSWERED question whose answer was correct vs wrong
     (synthetic evaluation + the real documents).
  2. Cost: how many correctly answered synthetic questions, and how many training-set positives, the gate would have refused.
  3. Benefit: how many of the Phase 8b wrong / hallucinated answers it catches (from the three real-document runs of eval/results/phase10/).
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "phase10_gate.json"


def auc(pos, neg):
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg)) if pos and neg else None


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from backend.app.config import get_settings
    from backend.app.rag.index import get_index
    from backend.app.rag.quality import chunk_ocr_conf, garble_ratio, passage_is_trustworthy
    from backend.app.store.documents import load_regions

    s = get_settings()
    cmin, gmax = s.ocr_conf_min, s.garble_ratio_max
    by_doc: dict = {}

    def chunk_of(doc, cid):
        if doc not in by_doc:
            by_doc[doc] = (get_index(doc), {r["id"]: r for r in load_regions(doc)["regions"]})
        idx, regs = by_doc[doc]
        c = next(c for c in idx.chunks if c["id"] == cid)
        return c, chunk_ocr_conf(c, regs)

    # ---- synthetic: every answered, answerable question (hybrid + rerank), correctness as recorded by the evaluation
    qs = {q["id"]: q for q in map(json.loads, (ROOT / "testset" / "questions.jsonl").read_text(encoding="utf-8").splitlines())}
    rows = []
    for r in map(json.loads, (ROOT / "results" / "details.jsonl").read_text(encoding="utf-8").splitlines()):
        if r["mode"] != "hybrid_rerank" or r.get("decision") != "answered" or not qs[r["id"]]["answerable"]:
            continue
        c, conf = chunk_of("eval_" + r["doc"], r["context_chunks"][0])
        rows.append({"id": r["id"], "correct": bool(r.get("correct")), "conf": conf, "garble": round(garble_ratio(c["text"]), 3),
                     "gate_refuses": not passage_is_trustworthy({**c, "ocr_conf": conf}, cmin, gmax)[0]})
    ok = [r for r in rows if r["correct"]]
    bad = [r for r in rows if not r["correct"]]

    # ---- training-set positives: would the gate refuse the passage that actually holds the answer?
    train_pos = []
    for name in ("train", "val"):
        for line in (ROOT / "trainset" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            p = json.loads(line)
            if p["label"] == 1 and p["lang"] == "en":
                c, conf = chunk_of(f"train_{p['doc']}", p["chunk_id"])
                train_pos.append(not passage_is_trustworthy({**c, "ocr_conf": conf}, cmin, gmax)[0])

    # ---- real documents: the three configurations
    def load(cfg, kind):
        return json.loads((ROOT / "results" / "phase10" / f"{cfg}_{kind}.json").read_text(encoding="utf-8"))["documents"]

    bad_verdicts = ("wrong", "ANSWERED (hallucination)")
    real = {}
    for cfg in ("base", "deskew", "final"):
        qsr = [(k, n, q) for k in ("clean", "phone") for n, d in load(cfg, k).items() for q in d["questions"]]
        real[cfg] = {"answerable": sum(q["answerable"] for _, _, q in qsr), "correct": sum(q["verdict"] == "correct" for _, _, q in qsr),
                     "wrong_or_hallucinated": sum(q["verdict"] in bad_verdicts for _, _, q in qsr),
                     "unanswerable_refused": sum((not q["answerable"]) and q["refused"] for _, _, q in qsr),
                     "unanswerable": sum(not q["answerable"] for _, _, q in qsr),
                     "gate_refusals": sum(q["route"] == "refused_low_ocr_quality" for _, _, q in qsr)}
    base_bad = {(n, q["q"]) for k in ("clean", "phone") for n, d in load("base", k).items() for q in d["questions"] if q["verdict"] in bad_verdicts}
    gate_hit = {(n, q["q"]) for k in ("clean", "phone") for n, d in load("final", k).items() for q in d["questions"] if q["route"] == "refused_low_ocr_quality"}
    lost_correct = [(n, q["q"]) for k in ("clean", "phone") for n, d in load("base", k).items() for q in d["questions"]
                    if q["verdict"] == "correct" and (n, q["q"]) in gate_hit]

    res = {"thresholds": {"ocr_conf_min": cmin, "garble_ratio_max": gmax},
           "synthetic": {"answered_correct": len(ok), "answered_wrong": len(bad),
                         "conf_auc_correct_vs_wrong": round(auc([r["conf"] for r in ok], [r["conf"] for r in bad]) or 0, 3) if bad else None,
                         "conf_min_correct": min(r["conf"] for r in ok), "conf_median_correct": round(st.median(r["conf"] for r in ok), 3),
                         "garble_max_correct": max(r["garble"] for r in ok), "gate_would_refuse_correct": sum(r["gate_refuses"] for r in ok),
                         "gate_would_refuse_wrong": sum(r["gate_refuses"] for r in bad)},
           "train_positives": {"checked": len(train_pos), "gate_would_refuse": sum(train_pos)},
           "real": real, "phase8b_bad_answers_in_base": len(base_bad), "caught_by_gate": sorted(f"{n}: {q}" for n, q in base_bad & gate_hit),
           "correct_answers_lost_to_gate": lost_correct}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

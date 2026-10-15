"""Phase 8: how often does the OCR -> clean -> chunk pipeline keep a number correct?

Independent of retrieval, reranking, the LLM and the refusal threshold: every document is run through the real pipeline
(EasyOCR -> layout -> NLP cleaning -> chunking), and for each fact whose answer is a number (a date, a count, an amount,
a time) we ask whether the number is present, exactly, in the text of the chunk(s) that sit on the answer's gold box.

  python -m eval.ocr_numbers [--repeats 2] [--out eval/results/ocr_numbers.json]

Two variants, run back to back in the same process on the same page images:
  primary only      the hi+en recognizer alone (the Phase 1-7 behaviour; ocr_number_pass = False)
  + number reading  digit-bearing lines are re-read by the English-only recognizer and its numbers adopted where the two
                    readings differ only by a known confusion (backend/app/cv/numeric.py; ocr_number_pass = True)
EasyOCR is not bit-for-bit deterministic across runs (batching), so each variant is repeated; the JSON keeps every run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import documents as D
from . import metrics as M
from .run_eval import doc_path, pipeline_doc_id

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "ocr_numbers.json"


def numeric_keys(keys: list[str]) -> list[str]:
    """The key groups that are plain numbers (the month-name / word groups are not what is being measured)."""
    return [g for g in keys if all(a.isdigit() for a in g.split("|"))]


def numeric_facts():
    qs = [json.loads(l) for l in (ROOT / "testset" / "questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    first = {}
    for q in qs:
        if q["answerable"] and q["fact"] not in first and numeric_keys(q["answer_keys"]):
            first[q["fact"]] = q
    out = []
    for fact, q in first.items():
        out.append({"fact": fact, "doc": q["doc"], "family": q["family"], "gold": q["gold"], "keys": numeric_keys(q["answer_keys"]),
                    "expected": q["expected_answer"], "money": "₹" in q["expected_answer"]})
    return out


def read_doc(doc: str) -> list[dict]:
    from backend.app.pipeline import process_document
    from backend.app.rag.index import get_index

    pid = pipeline_doc_id(doc)
    process_document(doc_path(doc), doc_id=pid)
    return get_index(pid).chunks


def measure(facts, flag: bool) -> list[dict]:
    from backend.app.config import get_settings

    get_settings().ocr_number_pass = flag
    chunks = {d: read_doc(d) for d in sorted({f["doc"] for f in facts})}
    rows = []
    for f in facts:
        near = [c for c in chunks[f["doc"]] if M.chunk_hits_any(c, f["gold"])]
        text = " ".join(c["text"] for c in near)
        rows.append({"fact": f["fact"], "ok": M.answer_has_keys(text, f["keys"]), "text": text[:300]})
    return rows


def summarize(runs: dict, facts) -> dict:
    meta = {f["fact"]: f for f in facts}
    out = {}
    for name, reps in runs.items():
        def rate(pred):
            sel = [f for f in meta if pred(meta[f])]
            vals = [sum(r["ok"] for r in rep if r["fact"] in sel) / len(sel) for rep in reps]
            return {"n_facts": len(sel), "accuracy_per_run": [round(v, 4) for v in vals], "accuracy_mean": round(sum(vals) / len(vals), 4)}
        out[name] = {"all": rate(lambda f: True), "money": rate(lambda f: f["money"]), "other_numbers": rate(lambda f: not f["money"]),
                     "notice": rate(lambda f: f["family"] == "notice"), "prose": rate(lambda f: f["family"] == "prose")}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    facts = numeric_facts()
    runs = {"primary only": [], "+ number reading": []}
    for i in range(a.repeats):
        for name, flag in (("primary only", False), ("+ number reading", True)):
            print(f"run {i + 1}/{a.repeats}: {name}", flush=True)
            runs[name].append(measure(facts, flag))
    summary = summarize(runs, facts)
    Path(a.out).write_text(json.dumps({"facts": facts, "summary": summary, "runs": runs}, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, s in summary.items():
        print(f"{name:18}", {k: f"{v['accuracy_mean']:.3f} (n={v['n_facts']})" for k, v in s.items()})
    for f in facts:
        a_ = [r["ok"] for rep in runs["primary only"] for r in rep if r["fact"] == f["fact"]]
        b_ = [r["ok"] for rep in runs["+ number reading"] for r in rep if r["fact"] == f["fact"]]
        if not all(b_) or not all(a_):
            print(f"  {f['fact']:24} primary {a_}  with number reading {b_}   keys={f['keys']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

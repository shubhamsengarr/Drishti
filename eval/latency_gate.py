"""Phase 17: per-question latency of the answer gates, with real (uncached) Groq calls, one question at a time.

    python -m eval.latency_gate [--n 53]

The 53 colloquial questions (35 answerable, 18 unanswerable; English / Hindi / Hinglish) are asked through qa.answer_question - the
same function /ask calls, minus HTTP - in three configurations:
    llm_verified + translation     the shipped default
    llm_verified, no translation   (ANSWER_GATE=llm_verified TRANSLATE_QUERY=false)
    threshold                      the old gate (LLM called only when the reranker score clears -3.75)
Each question is asked once per configuration after a warm-up question; median and p95 of the wall-clock time are reported, with the
breakdown the pipeline records (translate / retrieve / answer). Latency depends on Groq's load at that moment: treat the figures as
indicative, not as guarantees. Output: eval/results/phase17/latency.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "phase18" / "latency.json"


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=53)
    ap.add_argument("--default-only", action="store_true", help="only the shipped configuration (saves ~2/3 of the tokens)")
    ap.add_argument("--pause", type=float, default=0.0, help="seconds to wait between questions (outside the timer), so Groq's tokens-per-minute cap does not turn into retry delays")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    from backend.app import qa
    from backend.app.config import get_settings
    from backend.app.rag.index import get_index
    from eval.colloquial import load

    rows = load()[: a.n]
    for p in {r["pipe"] for r in rows}:
        get_index(p)
    s = get_settings()
    qa.answer_question(rows[0]["pipe"], rows[0]["question"])         # warm-up: models, first connection
    res = {}
    configs = (("llm_verified + translation", "llm_verified", True), ("llm_verified, no translation", "llm_verified", False), ("threshold gate", "threshold", True))
    for name, gate, translate in configs[:1] if a.default_only else configs:
        s.answer_gate, s.translate_query = gate, translate
        times, parts, errors = [], {"translate": [], "retrieve": [], "answer": []}, 0
        for r in rows:
            time.sleep(a.pause)
            t = time.perf_counter()
            try:
                out = qa.answer_question(r["pipe"], r["question"])
            except qa.LLMFailure:
                errors += 1
                continue
            times.append((time.perf_counter() - t) * 1000)
            for k in parts:
                if out.get("timings_ms") and k in out["timings_ms"]:
                    parts[k].append(out["timings_ms"][k])
        res[name] = {"n": len(times), "errors": errors, "median_ms": round(st.median(times)), "p95_ms": round(pct(times, 0.95)), "mean_ms": round(st.mean(times)),
                     "max_ms": round(max(times)), "breakdown_median_ms": {k: round(st.median(v)) for k, v in parts.items() if v}}
        print(f"{name:30} n={len(times)} median {res[name]['median_ms']} ms  p95 {res[name]['p95_ms']} ms  max {res[name]['max_ms']} ms  {res[name]['breakdown_median_ms']}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

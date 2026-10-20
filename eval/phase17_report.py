"""Phase 17: every figure of the threshold-gate vs llm_verified comparison, computed from the stored result files.

    python -m eval.phase17_report            # writes eval/results/phase17/report.json (SUMMARY.md renders it)

Inputs (all already on disk):
    eval/results/phase16/eval_both/details.jsonl   the 171-question run behind the threshold gate (decision is re-derived at -3.75)
    eval/results/phase17/main_llm_verified*.jsonl  the same 171 questions through the llm_verified gate (+ the no-translation ablation)
    eval/results/phase17/colloquial_*.jsonl        53 colloquial / indirect questions, both gates
    eval/results/phase17/real_*.json, phase16/real_*.json   the real photographs through the live server, both gates
    eval/results/phase17/latency.json
    eval/testset/adjudications.json                reviewed scoring artifacts, reported next to (never inside) the as-scored numbers
Nothing is tuned here; the criteria are the ones in the Phase 17 specification.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
P16, P17 = R / "phase16", R / "phase17"
THRESHOLD = -3.75
LANGS = ("en", "hi", "hinglish")


def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def tally(rows: list[dict], answered) -> dict:
    """rows: dicts with answerable/lang/correct/supported; answered(row) -> bool. Counts overall and per language."""
    def one(sub):
        o = Counter()
        for x in sub:
            a = answered(x)
            if x["answerable"]:
                o["answerable"] += 1
                if a:
                    o["correct" if x.get("correct") else "wrong"] += 1
                else:
                    o["answerable_refused"] += 1
            else:
                o["unanswerable"] += 1
                o["unanswerable_refused" if not a else "unanswerable_answered"] += 1
            if a:
                o["answered"] += 1
                o["unsupported"] += 0 if x.get("supported") in (True, None) else 1
        o = dict(o)
        for k in ("answerable", "correct", "wrong", "answerable_refused", "unanswerable", "unanswerable_refused", "unanswerable_answered", "answered", "unsupported"):
            o.setdefault(k, 0)
        tp, fp, fn = o["unanswerable_refused"], o["answerable_refused"], o["unanswerable_answered"]
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        o["refusal_f1"] = round(2 * p * r / (p + r), 3) if p + r else 0.0
        o["hallucination_rate"] = round(o["unsupported"] / o["answered"], 4) if o["answered"] else 0.0
        return o
    return {"overall": one(rows), **{l: one([x for x in rows if x["lang"] == l]) for l in LANGS}}


def adjudicate(rows: list[dict], adj: dict) -> list[dict]:
    """The same rows with the reviewed artifacts corrected (answer_style -> correct, support_box -> supported)."""
    out = []
    for x in rows:
        y = dict(x)
        if x["id"] in adj.get("correct", {}):
            y["correct"] = True
        if x["id"] in adj.get("supported", {}):
            y["supported"] = True
        out.append(y)
    return out


def main_set() -> dict:
    adj = json.loads((ROOT / "testset" / "adjudications.json").read_text(encoding="utf-8"))
    old = [r for r in jl(P16 / "eval_both" / "details.jsonl") if r["mode"] == "hybrid_rerank"]
    thr = tally(old, lambda x: x["decision"] == "answered" and (x["top_score"] if x["top_score"] is not None else -1e9) >= THRESHOLD)
    new_rows = jl(P17 / "main_llm_verified.jsonl")
    new = lambda rows: tally(rows, lambda x: x["decision"] == "answered")
    cv = json.loads((P16 / "eval_both" / "results.json").read_text(encoding="utf-8"))["modes"]["hybrid_rerank"]["end_to_end"]["cv"]
    out = {"threshold": thr, "threshold_cv_hallucination": round(cv["hallucination_rate"], 4),
           "llm_verified": new(new_rows), "llm_verified_adjudicated": new(adjudicate(new_rows, adj)),
           "adjudications": {"correct": sorted(adj["correct"]), "supported": sorted(adj["supported"])}}
    nt = P17 / "main_llm_verified_notrans.jsonl"
    if nt.exists():
        rows = jl(nt)
        out["llm_verified_no_translation"] = new(rows)
        out["no_translation_leaks"] = [{"id": r["id"], "lang": r["lang"], "question": r["question"], "answer": r["answer"]}
                                       for r in rows if not r["answerable"] and r["decision"] == "answered"]
    out["llm_verified_failures"] = [{"id": r["id"], "lang": r["lang"], "question": r["question"], "decision": r["decision"], "reason": r["reason"],
                                     "answer": r["answer"], "quote": r["quote"], "top_score": r["top_score"]}
                                    for r in new_rows if (r["answerable"] and not (r["decision"] == "answered" and r.get("correct")))
                                    or (r["decision"] == "answered" and r.get("supported") is False)]
    return out


def colloquial_set() -> dict:
    new, old = jl(P17 / "colloquial_llm_verified.jsonl"), jl(P17 / "colloquial_threshold.jsonl")
    f = lambda rows: tally(rows, lambda x: x["decision"] == "answered")
    repro = [r for r in new if r["id"] in {f"c{n:03d}" for n in range(24, 30)}]
    return {"threshold": f(old), "llm_verified": f(new),
            "repro": [{"id": r["id"], "question": r["question"], "answer": r["answer"], "quote": r["quote"], "correct": bool(r.get("correct")),
                       "decision": r["decision"]} for r in repro],
            "failures": [{"id": r["id"], "lang": r["lang"], "question": r["question"], "answerable": r["answerable"], "decision": r["decision"],
                          "reason": r["reason"], "answer": r["answer"], "quote": r["quote"], "top_score": r["top_score"]}
                         for r in new if (r["answerable"] and not (r["decision"] == "answered" and r.get("correct"))) or (not r["answerable"] and r["decision"] == "answered")]}


def real_set() -> dict:
    out = {}
    for name in ("real_clean", "real_phone", "real_phone2"):
        row = {}
        for phase, d in (("threshold", P16), ("llm_verified", P17)):
            p = d / f"{name}.json"
            if not p.exists():
                continue
            c = Counter()
            for doc in json.loads(p.read_text(encoding="utf-8"))["documents"].values():
                for q in doc["questions"]:
                    # an answer produced while Groq was failing (502 route, or the llm_verified outage fallbacks) is not a gate decision
                    failed = "llm_error" in str(q.get("route")) or q.get("route") in ("extractive_fallback", "llm_unavailable")
                    c[("answerable " if q["answerable"] else "unanswerable ") + ("llm error (not scored)" if failed else q["verdict"])] += 1
            row[phase] = dict(c)
        out[name] = row
    return out


def real_failures() -> list[dict]:
    """llm_verified answers on the real photographs that are wrong, or that answer an unanswerable question (with the quote that was verified)."""
    out = []
    for name in ("real_clean", "real_phone", "real_phone2"):
        for doc_name, doc in json.loads((P17 / f"{name}.json").read_text(encoding="utf-8"))["documents"].items():
            for q in doc["questions"]:
                if q["verdict"] in ("wrong", "ANSWERED (hallucination)") and "llm_error" not in str(q.get("route")) and q.get("route") not in ("extractive_fallback", "llm_unavailable"):
                    out.append({"set": name, "doc": doc_name, "lang": q.get("lang"), "question": q["q"], "verdict": q["verdict"], "answer": q["answer"],
                                "quote": q.get("evidence_quote"), "route": q["route"]})
    return out


def criteria(m: dict, c: dict, lat: dict | None, real: dict) -> list[dict]:
    th, lv, ad = m["threshold"], m["llm_verified"], m["llm_verified_adjudicated"]
    cols = [{"id": x["id"], "ok": x["correct"] and x["decision"] == "answered" and bool(x["quote"])} for x in c["repro"]]
    new_unans = c["llm_verified"]["overall"]
    res = []
    res.append({"name": "Every live repro answers correctly with a verified quote", "pass": all(x["ok"] for x in cols),
                "detail": f"{sum(x['ok'] for x in cols)}/{len(cols)} ({', '.join(x['id'] for x in cols)})"})
    res.append({"name": "Unanswerable: 42/42 refused, and >= 14/15 of the new colloquial ones", "pass": lv["overall"]["unanswerable_refused"] == 42 and new_unans["unanswerable_refused"] >= 14,
                "detail": f"main {lv['overall']['unanswerable_refused']}/42; colloquial {new_unans['unanswerable_refused']}/{new_unans['unanswerable']} (the asked minimum was 14 of 15)"})
    res.append({"name": "Hallucination <= the current 2.4% (cross-validated)", "pass": lv["overall"]["hallucination_rate"] <= m["threshold_cv_hallucination"],
                "detail": f"threshold gate cross-validated {m['threshold_cv_hallucination'] * 100:.1f}%; llm_verified {lv['overall']['hallucination_rate'] * 100:.1f}% as scored "
                          f"({ad['overall']['hallucination_rate'] * 100:.1f}% after review). The llm gate has no fitted parameter, so there is nothing to cross-validate"})
    res.append({"name": "Answerable accuracy on the clean eval >= 120/129", "pass": lv["overall"]["correct"] >= 120,
                "detail": f"{lv['overall']['correct']}/129 as scored ({ad['overall']['correct']}/129 after review); threshold gate {th['overall']['correct']}/129"})
    hi_as = lv["hinglish"]["correct"] > th["hinglish"]["correct"]
    ch = c["llm_verified"]["hinglish"]["correct"], c["threshold"]["hinglish"]["correct"]
    res.append({"name": "Hinglish clearly up; English and Hindi not down", "pass": hi_as and lv["en"]["correct"] >= th["en"]["correct"] and lv["hi"]["correct"] >= th["hi"]["correct"],
                "detail": f"clean set as scored: en {th['en']['correct']}->{lv['en']['correct']}, hi {th['hi']['correct']}->{lv['hi']['correct']}, hinglish {th['hinglish']['correct']}->{lv['hinglish']['correct']} "
                          f"(after review {ad['hinglish']['correct']}); colloquial hinglish {ch[1]}/12 -> {ch[0]}/12. "
                          "On the clean set Hinglish is unchanged as scored; the gain is in the colloquial set and, after review, in the clean set"})
    if lat:
        k = lat["llm_verified + translation"]
        res.append({"name": "Median latency under ~3 s", "pass": k["median_ms"] < 3000,
                    "detail": f"median {k['median_ms']} ms, p95 {k['p95_ms']} ms with translation; {lat['llm_verified, no translation']['median_ms']} / {lat['llm_verified, no translation']['p95_ms']} ms without"})
    return res


def build() -> dict:
    m, c, real = main_set(), colloquial_set(), real_set()
    lp = P17 / "latency.json"
    lat = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() else None
    return {"threshold": THRESHOLD, "main": m, "colloquial": c, "real": real, "real_failures": real_failures(), "latency": lat, "criteria": criteria(m, c, lat, real)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    rep = build()
    (P17 / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    for x in rep["criteria"]:
        print(("PASS" if x["pass"] else "FAIL"), x["name"], "-", x["detail"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

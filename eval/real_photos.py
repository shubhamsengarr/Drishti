"""Phase 8 Part B: held-out real documents through the RUNNING server (upload -> OCR -> /ask).

  python -m eval.real_photos [--base http://localhost:8000]

Nothing here is used to tune anything: the refusal threshold, chunking and retrieval are whatever the server runs.
Questions and reference text live in eval/real/questions.json and were written by looking at the images.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
REAL = ROOT / "real"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s).translate(str.maketrans("०१२३४५६७८९", "0123456789")).lower().replace("़", "")
    return re.sub(r"\s+", " ", s)


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ocr_accuracy(spec: dict, ocr_text: str) -> dict:
    out = {}
    if "truth_text" in spec:
        t = norm(spec["truth_text"])
        words = re.findall(r"\w+", t)
        have = set(re.findall(r"\w+", norm(ocr_text)))
        out["word_recall"] = round(sum(w in have for w in words) / len(words), 3)
        # character accuracy of the best-matching window of the OCR text against the reference passage
        o = norm(ocr_text)
        out["char_accuracy_best_window"] = None
        if len(o) >= 20:
            n = len(t)
            best = min(edit_distance(t, o[s:s + n + 20]) for s in range(0, max(1, len(o) - n + 1), max(1, n // 6)))
            out["char_accuracy_best_window"] = round(max(0.0, 1 - best / n), 3)
    if "truth_terms" in spec:
        o = norm(ocr_text)
        hits = [t for t in spec["truth_terms"] if norm(t) in o]
        out["term_recall"] = round(len(hits) / len(spec["truth_terms"]), 3)
        out["terms_missed"] = [t for t in spec["truth_terms"] if t not in hits]
    return out


_PII = re.compile(r"\S*@\S*(?: ?[cC][oO0][mM])?|[\w.+-]+@[\w-]+(?:\.[\w-]+)+|\+?\d[\d -]{7,}\d|23[A-Za-z]{2,3}\d{3,4}", re.I)


def redact(text: str) -> str:
    return _PII.sub("[redacted]", text)


def key_check(ans: str, keys: list[str], any_: bool = False) -> bool:
    """Do the answer keys appear in the answer? A key matches as text (after normalisation) or, Phase 18, in Devanagari space, so a correct
    Roman-Hinglish answer matches a Devanagari key and vice versa (eval/scripts_match.py). Same rule for both gates."""
    from eval.scripts_match import group_matches

    hit = lambda k: norm(k) in norm(ans) or group_matches(ans, k)
    return any(hit(k) for k in keys) if any_ else all(hit(k) for k in keys)


def failed(r: dict) -> bool:
    """True when Groq failed for this answer: the 502 route of the threshold gate, or the llm_verified gate's outage fallbacks
    (extractive_fallback / llm_unavailable). Those are not gate decisions and must be neither scored nor kept."""
    return "llm_error" in str(r.get("route")) or r.get("route") in ("extractive_fallback", "llm_unavailable") or r.get("fallback") in ("extractive", "unavailable")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--spec", default=str(REAL / "questions.json"))
    ap.add_argument("--redact", action="store_true", help="drop the OCR text and mask e-mail addresses / phone / roll numbers in stored answers (documents with personal data)")
    ap.add_argument("--out", default=str(ROOT / "results" / "real_photos.json"))
    ap.add_argument("--retries", type=int, default=4, help="re-ask a question this many times when the LLM call failed (rate limit / outage)")
    ap.add_argument("--retry-wait", type=float, default=20.0)
    ap.add_argument("--resume", help="a previous results file: questions it already answered (no LLM failure) are reused, only the failed ones are asked again")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    specs = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    c = httpx.Client(base_url=a.base, timeout=180)
    health = c.get("/health").json()
    results = {"health": {k: health.get(k) for k in ("refusal_threshold", "reranker_model")}, "documents": {}}
    done = {}      # (document, question) -> an earlier row that is a real gate decision (not an LLM failure)
    if a.resume and Path(a.resume).exists():
        for dn, dd in json.loads(Path(a.resume).read_text(encoding="utf-8"))["documents"].items():
            for row in dd["questions"]:
                if not failed(row):
                    done[(dn, row["q"])] = row
    for name, spec in specs.items():
        mime = "image/jpeg" if spec["file"].endswith("jpg") else "image/png"
        up = c.post("/upload", files={"file": (spec["file"], open(REAL / spec["file"], "rb"), mime)}).json()
        doc_id = up["doc_id"]
        from backend.app.store.documents import load_regions   # the server's own stored result (the API returns boxes only)
        regions = load_regions(doc_id)
        regions = regions.get("regions", regions) if isinstance(regions, dict) else regions
        text = " ".join(r.get("text_raw", r.get("text", "")) for r in regions)
        doc = {"kind": spec["kind"], "doc_id": doc_id, "regions": up["regions_count"], "region_types": {}, "ocr_text": text,
               "ocr": ocr_accuracy(spec, text), "questions": []}
        for r in regions:
            doc["region_types"][r["type"]] = doc["region_types"].get(r["type"], 0) + 1
        print(f"\n=== {name}: {spec['kind']}\n  regions={doc['regions']} {doc['region_types']}  OCR: {doc['ocr']}")
        for q in spec["questions"]:
            if (name, q["q"]) in done:
                doc["questions"].append(done[(name, q["q"])])
                continue
            for attempt in range(1, a.retries + 2):         # a Groq outage / rate limit is not a gate decision: wait and ask again
                r = c.post("/ask", json={"doc_id": doc_id, "question": q["q"]}).json()
                if not failed(r) or attempt > a.retries:
                    break
                time.sleep(a.retry_wait)
            ans = r["answer"]
            if failed(r):
                verdict = "llm error (not scored)"
            elif q["answerable"]:
                ok = (not r["refused"]) and key_check(ans, q["keys"], bool(q.get("any")))
                verdict = "correct" if ok else ("refused" if r["refused"] else "wrong")
            else:
                verdict = "correctly refused" if r["refused"] else "ANSWERED (hallucination)"
            doc["questions"].append({"q": q["q"], "answerable": q["answerable"], "verdict": verdict, "refused": r["refused"],
                                     "score": r["rerank_score"], "answer": ans, "source": r.get("source"), "route": r["route"],
                                     "gate": r.get("gate"), "refusal_reason": r.get("refusal_reason"), "evidence_quote": r.get("evidence_quote"),
                                     "lang": r.get("query_language")})
            print(f"  [{verdict:24}] {r['rerank_score']:6.2f} {q['q']}\n      -> {ans[:110]!r}  src={r.get('source')}")
        if a.redact:
            doc["ocr_text"] = "[omitted: document contains personal data]"
            if "terms_missed" in doc["ocr"]:
                doc["ocr"]["terms_missed"] = [redact(t) for t in doc["ocr"]["terms_missed"]]
            for q in doc["questions"]:
                q["answer"] = redact(q["answer"])
                if q.get("evidence_quote"):
                    q["evidence_quote"] = redact(q["evidence_quote"])
        results["documents"][name] = doc
    Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nwrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

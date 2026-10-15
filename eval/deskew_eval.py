"""Phase 10: does in-plane deskew improve reading order on real photographs?

    python -m eval.deskew_eval

Each real document is run through the real pipeline twice (deskew off / on) and its OCR text is compared with the
hand transcript in eval/real/questions*.json:

  word recall     fraction of reference words present anywhere (order-blind)
  bigram recall   fraction of reference word pairs that appear ADJACENT, in order, in the OCR text (reading-order sensitive)
  LCS ratio       longest common subsequence of words / reference words (reading-order sensitive, tolerant of gaps)

Reading-order damage lowers bigram recall and LCS while word recall stays high, which is the Phase 8b signature.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from eval.real_photos import norm

ROOT = Path(__file__).resolve().parent
REAL = ROOT / "real"
OUT = ROOT / "results" / "deskew.json"


def words(s: str) -> list[str]:
    return re.findall(r"\w+", norm(s))


def lcs(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def order_metrics(truth: str, ocr: str) -> dict:
    t, o = words(truth), words(ocr)
    have = set(o)
    bigrams = set(zip(o, o[1:]))
    tb = list(zip(t, t[1:]))
    return {"word_recall": round(sum(w in have for w in t) / len(t), 3),
            "bigram_recall": round(sum(b in bigrams for b in tb) / len(tb), 3),
            "lcs_ratio": round(lcs(t, o) / len(t), 3)}


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from backend.app.config import get_settings
    from backend.app.pipeline import process_document
    from backend.app.store.documents import load_regions

    specs = {}
    for f in ("questions.json", "questions_phone.json"):
        specs.update(json.loads((REAL / f).read_text(encoding="utf-8")))
    results = {}
    for name, spec in specs.items():
        if "truth_text" not in spec:
            continue
        row = {}
        for flag in (False, True):
            get_settings().deskew_enabled = flag
            payload = process_document(REAL / spec["file"], doc_id=f"deskew_{name}_{'on' if flag else 'off'}")
            regions = load_regions(payload["doc_id"])["regions"]
            text = " ".join(r.get("text_raw", r["text"]) for r in regions)
            row["on" if flag else "off"] = {**order_metrics(spec["truth_text"], text), "regions": len(regions),
                                            "deskew_deg": payload["pages"][0].get("deskew_deg")}
        results[name] = row
        off, on = row["off"], row["on"]
        print(f"{name:20} angle={on['deskew_deg']:+.2f}  bigram {off['bigram_recall']:.3f} -> {on['bigram_recall']:.3f}   "
              f"LCS {off['lcs_ratio']:.3f} -> {on['lcs_ratio']:.3f}   word recall {off['word_recall']:.3f} -> {on['word_recall']:.3f}   regions {off['regions']} -> {on['regions']}")
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

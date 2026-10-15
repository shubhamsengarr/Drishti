"""Phase 11: pretrained vs fine-tuned reranker, pair level, plus the fine-tuned model's refusal threshold.

    python -m eval.compare_rerankers --ft backend/data/models/bge-reranker-v2-m3-drishti

1. Threshold: a fine-tune moves the logit scale, so -3.5 cannot simply be reused. It is calibrated on the VALIDATION split only,
   with the rule the shipped threshold already follows: take the refusal-F1 optimum, then keep the same safety margin the
   pretrained model ships with (-3.5 sits this far above the pretrained model's own validation optimum).
2. Pair level on the two locked test sets (opened here for the first time): AUC of positives vs negatives, positives that would be
   refused, negatives that would pass, and the share of answerable queries whose positive outranks all of its negatives.
End-to-end numbers (recall@5, answer accuracy, refusal F1 on the 171 questions; the real documents through the server) come from
eval/run_eval.py and eval/real_photos.py run with RERANK_MODEL / REFUSAL_THRESHOLD set; see SUMMARY.md, Phase 11.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eval import metrics as M
from eval.finetune_reranker import auc, load, top1_accuracy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "results" / "phase11_compare.json"
PRETRAINED = "BAAI/bge-reranker-v2-m3"
SHIPPED = -3.5


def scores_for(model_name, rows):
    from backend.app.rag.rerank import get_reranker

    m = get_reranker(model_name)
    return [float(s) for s in m.predict([(r["query_norm"], r["passage"]) for r in rows], batch_size=16, show_progress_bar=False)]


def query_top(rows, scores):
    """-> [(top score, unanswerable?)] per query: the score the refusal decision is made on."""
    by_q = {}
    for r, s in zip(rows, scores):
        q = by_q.setdefault(r["qid"], {"top": -1e9, "unans": r["kind"] == "unanswerable_neg" or by_q.get(r["qid"], {}).get("unans", False)})
        q["top"] = max(q["top"], s)
        q["unans"] = q["unans"] or r["kind"] == "unanswerable_neg"
    return [(v["top"], v["unans"]) for v in by_q.values()]


def pair_metrics(rows, scores, thr):
    pos = [s for s, r in zip(scores, rows) if r["label"] == 1]
    neg = [s for s, r in zip(scores, rows) if r["label"] == 0]
    qt = query_top(rows, scores)
    rc = M.refusal_counts([t for t, _ in qt], [u for _, u in qt], thr)
    return {"pairs": len(rows), "auc": round(auc(scores, [r["label"] for r in rows]), 4), "top1": round(top1_accuracy(rows, scores), 4),
            "positives_refused": sum(s < thr for s in pos), "positives": len(pos), "negatives_passing": sum(s >= thr for s in neg), "negatives": len(neg),
            "query_refusal_f1": round(rc["f1"], 3), "query_refusal_recall": round(rc["recall"], 3), "query_refusal_precision": round(rc["precision"], 3)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", required=True)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    val = load("val")
    cal = {}
    for name, model in (("pretrained", PRETRAINED), ("finetuned", a.ft)):
        s = scores_for(model, val)
        qt = query_top(val, s)
        best = M.best_threshold([t for t, _ in qt], [u for _, u in qt])
        cal[name] = {"val_optimum": round(best["thr"], 3), "val_f1_at_optimum": round(best["f1"], 3), "val_scores": s}
    margin = SHIPPED - cal["pretrained"]["val_optimum"]
    thresholds = {"pretrained": SHIPPED, "finetuned": round(cal["finetuned"]["val_optimum"] + margin, 3)}
    print(f"validation optimum: pretrained {cal['pretrained']['val_optimum']}, fine-tuned {cal['finetuned']['val_optimum']}; "
          f"shipped margin {margin:+.2f} -> fine-tuned threshold {thresholds['finetuned']}")

    res = {"thresholds": thresholds, "calibration": {k: {kk: vv for kk, vv in v.items() if kk != "val_scores"} for k, v in cal.items()},
           "margin_kept": round(margin, 3), "sets": {}}
    for split in ("val", "test", "real_test"):
        rows = load(split)
        res["sets"][split] = {}
        for name, model in (("pretrained", PRETRAINED), ("finetuned", a.ft)):
            s = cal[name]["val_scores"] if split == "val" else scores_for(model, rows)
            res["sets"][split][name] = pair_metrics(rows, s, thresholds[name])
            fam = {}
            for f in sorted({r["family"] for r in rows}):
                idx = [i for i, r in enumerate(rows) if r["family"] == f]
                fam[f] = pair_metrics([rows[i] for i in idx], [s[i] for i in idx], thresholds[name])
            res["sets"][split][name]["by_family"] = fam
            print(split, name, {k: v for k, v in res["sets"][split][name].items() if k != "by_family"})
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

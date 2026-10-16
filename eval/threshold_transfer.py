"""Phase 12 wrap-up: where does each document set's refusal-F1 optimum land, for each reranker?

    python -m eval.threshold_transfer --ft backend/data/models/bge-reranker-v2-m3-drishti

Collects the optimum already measured on validation (phase11_compare.json), the calibration set (phase12_calibration.json) and the
held-out test (phase11/*/results.json, in-sample), and adds the real test (pair level: each query's top score over its candidate
passages). A threshold transfers if these land close together; for the fine-tuned model they do not.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eval import metrics as M
from eval.compare_rerankers import PRETRAINED, query_top, scores_for
from eval.finetune_reranker import load

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "phase12_transfer.json"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", required=True)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    cmp_ = json.loads((ROOT / "results" / "phase11_compare.json").read_text(encoding="utf-8"))
    cal = json.loads((ROOT / "results" / "phase12_calibration.json").read_text(encoding="utf-8"))
    res = {}
    real = load("real_test")
    for name, model in (("pretrained", PRETRAINED), ("finetuned", a.ft)):
        held = json.loads((ROOT / "results" / "phase11" / name / "results.json").read_text(encoding="utf-8"))
        qt = query_top(real, scores_for(model, real))
        real_best = M.best_threshold([t for t, _ in qt], [u for _, u in qt])
        res[name] = {"validation": cmp_["calibration"][name]["val_optimum"], "calibration_set": cal["models"][name]["optimum"],
                     "held_out_test_in_sample": round(held["modes"]["hybrid_rerank"]["refusal"]["best"]["thr"], 3),
                     "real_test_pair_level": round(real_best["thr"], 3)}
        v = list(res[name].values())
        res[name]["spread"] = round(max(v) - min(v), 3)
        print(name, res[name])
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

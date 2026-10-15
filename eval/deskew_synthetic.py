"""Phase 10: deskew on pages whose ONLY defect is a known in-plane tilt (the case deskew is designed for).

    python -m eval.deskew_synthetic

The ten single-page evaluation documents are rotated by -6, -3, +3 and +6 degrees (plus 0 as a control), run through the real
pipeline with deskew off and on, and the OCR text is compared with the text the generator drew (word recall, adjacent-pair
"bigram" recall and word-LCS, i.e. reading order). Perspective is absent here, so this isolates what deskew can and cannot do;
the real photographs (eval/deskew_eval.py) mix tilt with keystone and handwriting.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from PIL import Image

from eval import documents as D
from eval.build_testset import DOCS_DIR, doc_path
from eval.deskew_eval import order_metrics

ANGLES = (0, -6, -3, 3, 6)
OUT = Path(__file__).resolve().parent / "results" / "deskew_synthetic.json"


def truth_text(doc) -> str:
    return " ".join(" ".join(b.cells) if b.cells else b.text for b in doc.blocks if b.kind not in ("pagebreak", "stamp"))


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from backend.app.config import get_settings
    from backend.app.pipeline import process_document
    from backend.app.store.documents import load_regions

    tmp = Path(tempfile.mkdtemp(prefix="deskew_syn_"))
    docs = [d for d in D.DOCS if d.n_pages == 1]
    res: dict = {}
    for angle in ANGLES:
        agg = {"off": [], "on": []}
        for doc in docs:
            im = Image.open(doc_path(doc.id)).convert("RGB")
            if angle:
                im = im.rotate(angle, resample=Image.BICUBIC, fillcolor=(244, 241, 234))
            path = tmp / f"{doc.id}_{angle}.png"
            im.save(path)
            for flag in (False, True):
                get_settings().deskew_enabled = flag
                payload = process_document(path, doc_id=f"dsyn_{doc.id}_{angle}_{'on' if flag else 'off'}")
                text = " ".join(r.get("text_raw", r["text"]) for r in load_regions(payload["doc_id"])["regions"])
                agg["on" if flag else "off"].append(order_metrics(truth_text(doc), text) | {"deskew_deg": payload["pages"][0]["deskew_deg"]})
        res[angle] = {k: {m: round(sum(r[m] for r in v) / len(v), 3) for m in ("word_recall", "bigram_recall", "lcs_ratio")} |
                      {"mean_angle_applied": round(sum(r["deskew_deg"] for r in v) / len(v), 2)} for k, v in agg.items()}
        o, n = res[angle]["off"], res[angle]["on"]
        print(f"tilt {angle:+d}: bigram {o['bigram_recall']:.3f} -> {n['bigram_recall']:.3f}   LCS {o['lcs_ratio']:.3f} -> {n['lcs_ratio']:.3f}   "
              f"word recall {o['word_recall']:.3f} -> {n['word_recall']:.3f}   (mean correction applied {n['mean_angle_applied']:+.2f})", flush=True)
    OUT.write_text(json.dumps({"documents": [d.id for d in docs], "by_tilt": {str(k): v for k, v in res.items()}}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

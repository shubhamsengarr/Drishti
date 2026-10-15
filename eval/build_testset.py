"""Build the labeled evaluation test set.

    python -m eval.build_testset                 # render documents + write questions.jsonl / docs.json
    python -m eval.build_testset --check-ocr     # additionally run each document through the REAL pipeline
                                                  # and verify every gold region is actually covered by chunks

Outputs (eval/testset/):
    docs/<doc>.png     the 8 synthetic scanned notices (deterministic; regenerated, not committed)
    docs.json          per-document gold block rectangles (normalized 0-1) - the "expected passage"
    questions.jsonl    one labeled question per line:
        {id, doc, lang, question, answerable, kind, fact, expected_answer, answer_keys, gold:[{page,bbox,block}, ...]}

Design: two document families. "notice" = 8 short structured documents (24 facts + 8 unanswerable asks) and
"prose" = 3 dense-paragraph documents (an offer letter, a circular, a Hindi office order; 19 facts + 6 unanswerable
asks). Every ask is written in en / hi / hinglish -> 171 questions, ~25% unanswerable, 57 per language.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from eval import documents as D

ROOT = Path(__file__).resolve().parent
TESTSET = ROOT / "testset"
DOCS_DIR = TESTSET / "docs"


def doc_path(doc_id: str) -> Path:
    """Single-page notices are PNG scans; multi-page documents are image-only PDFs (like a scanned letter)."""
    return DOCS_DIR / f"{doc_id}.{'pdf' if D.DOC_BY_ID[doc_id].n_pages > 1 else 'png'}"


def pipeline_doc_id(doc_id: str) -> str:
    return f"eval_{doc_id}"


def render_all(force: bool = False) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for doc in D.DOCS:
        p = doc_path(doc.id)
        if p.exists() and not force:
            continue
        imgs = D.render_pages(doc)
        if len(imgs) == 1:
            imgs[0].save(p)
        else:
            import io

            import fitz
            out = fitz.open()
            for im in imgs:
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=90)
                pg = out.new_page(width=D.PAGE_W, height=D.PAGE_H)
                pg.insert_image(pg.rect, stream=buf.getvalue())
            out.save(p)
        print(f"  rendered {p.name} ({len(imgs)} page(s))")


def build_questions() -> tuple[list[dict], dict]:
    docs_json = {d.id: {"title": d.title, "family": d.family, "pages": d.n_pages, "image": f"docs/{doc_path(d.id).name}",
                        "blocks": {b.id: {"kind": b.kind, "page": b.page, "bbox": D.norm_rect(b.rect)}
                                   for b in d.blocks if b.kind != "pagebreak"}}
                 for d in D.DOCS}
    qs: list[dict] = []
    n = 0
    # original notice questions first, so their ids never change when the set grows
    for f in list(D.FACTS) + list(D.FACTS_PROSE):
        doc = D.DOC_BY_ID[f["doc"]]
        golds = [{"page": b.page, "bbox": D.norm_rect(b.rect), "block": b.id} for bid in f["blocks"]
                 for b in doc.blocks if b.id == bid]
        assert len(golds) == len(f["blocks"]), f
        for lang in D.LANGS:
            n += 1
            qs.append({
                "id": f"q{n:03d}", "doc": f["doc"], "family": doc.family, "lang": lang, "question": f["q"][lang],
                "answerable": True, "kind": "answerable", "fact": f["fact"],
                "expected_answer": f["expected"], "answer_keys": f["keys"],
                "gold": golds,       # every region that states the fact; a hit on any one is correct
            })
    for u in list(D.UNANSWERABLE) + list(D.UNANSWERABLE_PROSE):
        for lang in D.LANGS:
            n += 1
            qs.append({
                "id": f"q{n:03d}", "doc": u["doc"], "family": D.DOC_BY_ID[u["doc"]].family, "lang": lang, "question": u["q"][lang],
                "answerable": False, "kind": u["kind"], "fact": u["uid"],
                "expected_answer": None, "answer_keys": [], "gold": None,
            })
    return qs, docs_json


def validate(qs: list[dict]) -> dict:
    stats = {
        "n_questions": len(qs),
        "by_language": dict(Counter(q["lang"] for q in qs)),
        "answerable": sum(q["answerable"] for q in qs),
        "unanswerable": sum(not q["answerable"] for q in qs),
        "by_kind": dict(Counter(q["kind"] for q in qs)),
        "documents": len({q["doc"] for q in qs}),
    }
    stats["unanswerable_fraction"] = round(stats["unanswerable"] / stats["n_questions"], 3)
    assert 120 <= stats["n_questions"] <= 250, stats
    assert 0.20 <= stats["unanswerable_fraction"] <= 0.30, stats
    counts = list(stats["by_language"].values())
    assert max(counts) - min(counts) <= 2, f"languages not roughly even: {stats['by_language']}"
    assert len({q["question"] + q["doc"] for q in qs}) == len(qs), "duplicate question"
    return stats


def write_files() -> dict:
    qs, docs_json = build_questions()
    stats = validate(qs)
    TESTSET.mkdir(parents=True, exist_ok=True)
    (TESTSET / "questions.jsonl").write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in qs) + "\n", encoding="utf-8")
    (TESTSET / "docs.json").write_text(json.dumps(docs_json, ensure_ascii=False, indent=1), encoding="utf-8")
    return stats


def load_questions() -> list[dict]:
    return [json.loads(line) for line in (TESTSET / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def load_docs_json() -> dict:
    return json.loads((TESTSET / "docs.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ OCR sanity check (real pipeline)
def check_ocr(doc_ids: list[str] | None = None) -> bool:
    """Run each document through the real pipeline and verify the gold regions are covered by chunks."""
    from backend.app.pipeline import process_document
    from backend.app.rag.index import get_index
    from eval.metrics import chunk_hits_gold

    ok = True
    docs_json = load_docs_json()
    qs = load_questions()
    for doc in D.DOCS:
        if doc_ids and doc.id not in doc_ids:
            continue
        payload = process_document(doc_path(doc.id), doc_id=pipeline_doc_id(doc.id))
        idx = get_index(pipeline_doc_id(doc.id))
        facts = {q["fact"]: q["gold"] for q in qs if q["doc"] == doc.id and q["answerable"]}
        # a fact is covered if at least one of its gold regions is overlapped by some chunk
        missing = [f for f, golds in facts.items() if not any(chunk_hits_gold(c, g) for g in golds for c in idx.chunks)]
        print(f"  {doc.id:18} regions={payload['regions_count'] if 'regions_count' in payload else len(payload['regions']):3d} "
              f"chunks={len(idx.chunks):3d} gold blocks uncovered={missing or 'none'}")
        ok &= not missing
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-render documents even if they exist")
    ap.add_argument("--check-ocr", action="store_true", help="run the real pipeline and verify gold coverage")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("rendering documents ...")
    render_all(a.force)
    stats = write_files()
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    if a.check_ocr:
        print("running the real pipeline on every document ...")
        if not check_ocr():
            print("SOME GOLD REGIONS ARE NOT COVERED BY ANY CHUNK")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

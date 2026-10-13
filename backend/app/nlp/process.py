"""Phase 2 stage: enrich a Phase 1 regions payload with cleaned text, language spans, entities.

Library use : enrich_payload(payload) -> payload   (called by pipeline.process_document)
CLI (no OCR): python -m backend.app.nlp.process <doc_id> [region_id ...]   -> before/after
"""
from __future__ import annotations

import sys
import time

from .clean import clean_region
from .entities import extract_entities


def enrich_payload(payload: dict) -> dict:
    t0 = time.perf_counter()
    regions = [clean_region(r) for r in payload["regions"]]
    out = dict(payload)
    out["regions"] = regions
    out["entities"] = extract_entities(regions)
    out["timings_s"] = {**payload.get("timings_s", {}), "nlp": round(time.perf_counter() - t0, 3)}
    return out


def _show(doc_id: str, only: list[str]) -> None:
    import json

    from ..store.documents import load_regions

    payload = enrich_payload(load_regions(doc_id))
    for r in payload["regions"]:
        if only and r["id"] not in only:
            continue
        print(f"=== {r['id']} [{r['type']}] lang={r['lang']}")
        print("BEFORE:", r["text_raw"])
        print("AFTER :", r["text"])
        if len(r["spans"]) > 1 and r["type"] != "table_row":
            for s in r["spans"]:
                print(f"   span[{s['lang']}] {s['text']}")
    print("=== ENTITIES")
    for f in payload["entities"]:
        print(json.dumps(f, ensure_ascii=False))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    _show(sys.argv[1], sys.argv[2:])

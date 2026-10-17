"""Pipeline: file -> page images -> OCR -> layout regions -> NLP cleanup/entities -> RAG index -> regions.json."""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

from .cv.cells import recover_numeric_cells
from .cv.deskew import deskew_file
from .config import get_settings
from .cv.layout import build_regions
from .cv.ocr import ocr_device, ocr_image
from .cv.pdf_render import render_document
from .nlp.process import enrich_payload
from .rag.index import build_index
from .store.documents import doc_dir, new_doc_id, save_regions

logger = logging.getLogger(__name__)


def process_document(src: Path, doc_id: str | None = None) -> dict:
    """Run CV + NLP on a PDF/image. Returns the payload that is also written to regions.json."""
    src = Path(src)
    doc_id = doc_id or new_doc_id()
    d = doc_dir(doc_id)
    d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, d / f"source{src.suffix.lower()}")

    t0 = time.perf_counter()
    pages = render_document(src, d / "pages")
    t_render = time.perf_counter() - t0

    t1 = time.perf_counter()
    page_meta, regions = [], []
    for p in pages:
        angle = deskew_file(p.path)      # in-plane rotation only; the page image served to the UI is the straightened one
        boxes, size = ocr_image(p.path)
        page_regions = build_regions(boxes, p.page, size)
        if get_settings().ocr_recover_cells and any(r["type"] == "table_row" for r in page_regions):
            if recover_numeric_cells(p.path, boxes, size):       # a table page: look again for numeric cells the detector missed
                page_regions = build_regions(boxes, p.page, size)
        regions.extend(page_regions)
        page_meta.append({"page": p.page, "width": p.width, "height": p.height,
                          "image": f"pages/{p.path.name}", "ocr_boxes": len(boxes), "deskew_deg": angle})
    t_ocr = time.perf_counter() - t1

    payload = {
        "doc_id": doc_id,
        "filename": src.name,
        "ocr_device": ocr_device(),
        "timings_s": {"render": round(t_render, 3), "ocr_and_layout": round(t_ocr, 3)},
        "pages": page_meta,
        "regions": regions,
    }
    payload = enrich_payload(payload)  # cleaned text, language spans, entities (keeps text_raw)
    t2 = time.perf_counter()
    idx = build_index(doc_id, payload)  # chunks -> embeddings -> FAISS + BM25, persisted
    payload["index"] = {"chunks": len(idx.chunks)}
    payload["timings_s"]["index"] = round(time.perf_counter() - t2, 3)
    save_regions(doc_id, payload)
    logger.info("Processed %s -> %s: %d page(s), %d region(s)",
                src.name, doc_id, len(pages), len(regions))
    return payload

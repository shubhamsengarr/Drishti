import logging
import tempfile
import threading
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from ..config import get_settings
from ..cv.pdf_render import IMAGE_SUFFIXES, PDF_SUFFIXES
from ..pipeline import process_document
from ..schemas import DocumentSummary
from ..store.documents import doc_dir, load_regions
from .common import valid_doc_id

router = APIRouter()
logger = logging.getLogger(__name__)

ALLOWED = PDF_SUFFIXES | IMAGE_SUFFIXES
_pipeline_lock = threading.Lock()   # one document through the GPU at a time (4GB VRAM)


def summarize(payload: dict) -> dict:
    pages = [{"page": p["page"], "width": p["width"], "height": p["height"]} for p in payload["pages"]]
    return {"doc_id": payload["doc_id"], "filename": payload.get("filename"),
            "page_count": len(pages), "pages": pages,
            "stages": {"ocr": "done", "nlp": "done", "indexed": "done"},
            "entities": payload.get("entities", []), "regions_count": len(payload["regions"]),
            "regions": [{"id": r["id"], "page": r["page"], "type": r["type"], "bbox": r["bbox"]}
                        for r in payload["regions"]]}


@router.post("/upload", response_model=DocumentSummary)
async def upload(file: UploadFile = File(...)):
    name = Path(file.filename or "upload").name
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(415, f"Unsupported file type '{suffix}'. Use: {', '.join(sorted(ALLOWED))}")
    limit = get_settings().max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File larger than {get_settings().max_upload_mb} MB")
    if not data:
        raise HTTPException(400, "Empty file")

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / name
        src.write_bytes(data)
        try:
            with _pipeline_lock:
                payload = process_document(src)
        except ValueError as e:               # unreadable / empty document
            raise HTTPException(422, str(e)) from e
        except Exception as e:                # noqa: BLE001
            logger.exception("Pipeline failed for %s", name)
            raise HTTPException(500, f"Processing failed: {type(e).__name__}") from e
    return summarize(payload)


@router.get("/documents/{doc_id}", response_model=DocumentSummary)
def get_document(doc_id: str):
    """Same summary as /upload, for reloading a previously uploaded document."""
    valid_doc_id(doc_id)
    try:
        return summarize(load_regions(doc_id))
    except FileNotFoundError:
        raise HTTPException(404, f"Unknown document: {doc_id}") from None


@router.get("/pages/{doc_id}/{page_number}.png")
def get_page(doc_id: str, page_number: int):
    valid_doc_id(doc_id)
    path = doc_dir(doc_id) / "pages" / f"page_{page_number:03d}.png"
    if page_number < 1 or not path.exists():
        raise HTTPException(404, "Page not found")
    return FileResponse(path, media_type="image/png")

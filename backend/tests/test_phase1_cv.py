"""Phase 1: pdf_render + OCR + layout on the synthetic Hindi/English notice."""
import json
import re

import pytest
from fastapi.testclient import TestClient

from backend.app.cv.ocr import ocr_device
from backend.app.cv.pdf_render import render_document
from backend.app.pipeline import process_document
from backend.app.store.documents import doc_dir

DEVANAGARI = re.compile(r"[ऀ-ॿ]")


@pytest.fixture(scope="module")
def result(sample_png, ocr_reader):
    return process_document(sample_png, doc_id="test_sample_png")


def test_render_pdf_caps_resolution(sample_pdf, tmp_path):
    pages = render_document(sample_pdf, tmp_path, dpi=200, max_side=1200)
    assert len(pages) == 1
    assert max(pages[0].width, pages[0].height) <= 1200
    assert pages[0].path.exists()


def test_render_rejects_unknown_type(tmp_path):
    bad = tmp_path / "x.docx"
    bad.write_bytes(b"x")
    with pytest.raises(ValueError):
        render_document(bad, tmp_path / "out")


def test_gpu_was_used(result):
    import torch

    assert torch.cuda.is_available()
    assert ocr_device() == "cuda"
    assert result["ocr_device"] == "cuda"
    assert torch.cuda.max_memory_allocated() > 0  # tensors really were placed on the GPU


def test_regions_cover_all_types(result):
    types = {r["type"] for r in result["regions"]}
    assert {"heading", "paragraph", "table_row"} <= types


def test_region_schema_and_normalized_bbox(result):
    for r in result["regions"]:
        assert {"id", "page", "type", "text", "bbox", "conf"} <= set(r)  # + NLP fields from Phase 2
        x0, y0, x1, y1 = r["bbox"]
        assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
        assert r["text"].strip()
        assert 0 <= r["conf"] <= 1


def test_both_scripts_recognised(result):
    text = " ".join(r["text"] for r in result["regions"])
    assert DEVANAGARI.search(text), "no Devanagari recognised"
    assert "NOTICE" in text and "November" in text


def test_reading_order_top_to_bottom(result):
    ys = [r["bbox"][1] for r in result["regions"]]
    assert ys == sorted(ys)


def test_table_rows_have_multiple_cells(result):
    rows = [r for r in result["regions"] if r["type"] == "table_row"]
    assert len(rows) >= 3
    assert all(r["text"].count(" | ") >= 2 for r in rows)


def test_regions_json_written(result):
    path = doc_dir("test_sample_png") / "regions.json"
    assert path.exists()
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(result, ensure_ascii=False))
    assert on_disk["pages"][0]["image"] == "pages/page_001.png"
    assert (doc_dir("test_sample_png") / "pages" / "page_001.png").exists()


def test_pdf_input_end_to_end(sample_pdf, ocr_reader):
    out = process_document(sample_pdf, doc_id="test_sample_pdf")
    assert len(out["pages"]) == 1
    assert {"heading", "table_row"} <= {r["type"] for r in out["regions"]}


def test_health_reports_gpu(ocr_reader):
    from backend.app.main import app

    # No lifespan context: models were already loaded by the session fixture.
    client = TestClient(app)
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["gpu"] is True
    assert body["gpu_name"] == "NVIDIA GeForce RTX 3050 Laptop GPU"
    assert body["models"]["ocr"] is True

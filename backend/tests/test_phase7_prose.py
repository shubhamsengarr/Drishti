"""Phase 7: dense-paragraph documents (letters, circulars, office orders).

Root cause found on a real offer-letter-style document: the layout step fused whole pages of prose into ONE region
because its paragraph-break limit (1.0 x the median OCR line-box height = 42px at 200dpi) was larger than a normal
paragraph gap (~25px), so the chunker had to slice a 1,500-character region by length: a fact like the candidate's
name or the joining date was diluted in a 500-600 character chunk, and every chunk carried the box of half the page.
These tests pin the mechanisms; the measured effect on retrieval is in eval/results/SUMMARY.md.
"""
import pytest

from backend.app.config import get_settings
from backend.app.cv.layout import build_regions, paragraph_gap_limit
from backend.app.cv.ocr import OCRBox
from backend.app.rag.chunking import _sentences, build_chunks

W, H = 1653, 2339
LINE_H = 42.0


def prose_page(para_gap_px: float, intra_gap_px: float = -2.0, paragraphs=((5, "alpha"), (4, "bravo"), (6, "charlie"))):
    """OCR boxes for single-spaced prose: tall boxes that nearly touch inside a paragraph, `para_gap_px` between paragraphs."""
    boxes, y = [], 300.0
    for n_lines, word in paragraphs:
        for i in range(n_lines):
            boxes.append(OCRBox([200 / W, y / H, 1450 / W, (y + LINE_H) / H], f"{word} line {i} of the paragraph text", 0.9))
            y += LINE_H + intra_gap_px
        y += para_gap_px - intra_gap_px
    return boxes


class TestParagraphBreaks:
    def test_dense_prose_is_split_into_paragraphs(self):
        regions = build_regions(prose_page(para_gap_px=26), 1, (W, H))
        assert [r["type"] for r in regions] == ["paragraph"] * 3
        assert [r["text"].split()[0] for r in regions] == ["alpha", "bravo", "charlie"]

    def test_the_old_fixed_limit_fused_them(self, monkeypatch):
        """margin=100 reproduces the pre-Phase-7 rule exactly (limit = 1.0 x line-box height = 42px)."""
        monkeypatch.setattr(get_settings(), "layout_para_margin", 100.0)
        regions = build_regions(prose_page(para_gap_px=26), 1, (W, H))
        assert len(regions) == 1 and regions[0]["text"].count("line") == 15

    def test_double_spaced_text_is_not_shredded_into_lines(self):
        """When every gap is large (double spacing) there is no jump, so lines must stay together."""
        regions = build_regions(prose_page(para_gap_px=60, intra_gap_px=30), 1, (W, H))
        assert [r["text"].count("line") for r in regions] == [5, 4, 6]

    def test_never_more_lenient_than_the_fixed_limit(self):
        from backend.app.cv.layout import _Cell, _Line
        lines = [_Line([_Cell(0, i * 200, 100, i * 200 + 40, "x", 1.0)]).finalize() for i in range(12)]   # all gaps 160px
        assert paragraph_gap_limit(lines, 40.0) <= get_settings().layout_gap_factor * 40.0

    def test_short_pages_fall_back_to_the_fixed_limit(self):
        from backend.app.cv.layout import _Cell, _Line
        lines = [_Line([_Cell(0, i * 60, 100, i * 60 + 40, "x", 1.0)]).finalize() for i in range(5)]
        assert paragraph_gap_limit(lines, 40.0) == get_settings().layout_gap_factor * 40.0


def test_sentence_splitter_handles_dates_times_and_initials():
    t = ("Your date of joining will be 30 June 2026. Please report at 10:00 AM. Bring the documents listed in Annexure A. "
         "Signed by Dr. S. K. Deshpande. The B.Sc. students must submit Form No. 5 today.")
    assert _sentences(t) == ["Your date of joining will be 30 June 2026.", "Please report at 10:00 AM.",
                             "Bring the documents listed in Annexure A.", "Signed by Dr. S. K. Deshpande.",
                             "The B.Sc. students must submit Form No. 5 today."]

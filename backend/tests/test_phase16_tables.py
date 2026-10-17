"""Phase 16: table / layout failures found in Phase 15. Every string and number below is real output from the evaluation documents."""
from pathlib import Path

import pytest

from backend.app.config import get_settings
from backend.app.cv.cells import _NUM, _overlap, is_interior_cell
from backend.app.nlp.clean import clean_text
from backend.app.rag.chunking import build_chunks

LIBRARY = Path(__file__).resolve().parents[2] / "eval" / "testset" / "docs" / "library.png"


class TestLostColon:
    @pytest.mark.parametrize("raw,fixed", [
        ("730 AM - 9:00 AM", "7:30 AM - 9:00 AM"),                                   # hostel mess breakfast row
        ("प्रातः ७३० बजे से सायं ६:३० बजे तक", "प्रातः 7:30 बजे से सायं 6:30 बजे तक"),   # the parking order's one wrong answer
        ("at 1030 PM", "at 10:30 PM"),
        ("page 530 pm and 12:30 PM", "page 5:30 pm and 12:30 PM"),
    ])
    def test_a_three_digit_number_before_a_time_marker_is_a_time(self, raw, fixed):
        assert clean_text(raw) == fixed

    @pytest.mark.parametrize("text", ["fee of ₹730 PM", "ID 2730 AM", "1,030 AM", "Room 204", "8:00 PM 9:30 PM", "730 students", "1500 per course"])
    def test_amounts_ids_counts_and_real_times_are_left_alone(self, text):
        assert clean_text(text) == text


class TestNumericCellRecovery:
    @pytest.mark.parametrize("text", ["4", "10", "6", "75%", "10:00", "2.5", "१४"])
    def test_short_numbers_are_accepted(self, text):
        assert _NUM.match(text)

    @pytest.mark.parametrize("text", ["=", "/", "-", "Ill", "14 days", "2026-27", "abc", "12345"])
    def test_junk_and_longer_text_are_rejected(self, text):
        assert not _NUM.match(text)

    def test_overlap_is_a_fraction_of_the_smaller_box(self):
        assert _overlap((0, 0, 10, 10), (0, 0, 100, 100)) == pytest.approx(1.0)
        assert _overlap((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0

    def test_a_cell_between_two_cells_is_interior_but_a_badge_or_an_edge_cell_is_not(self):
        row = [(0.08, 0.17, 0.19, 0.19), (0.55, 0.17, 0.62, 0.19), (0.74, 0.17, 0.76, 0.19)]      # library row: 'Undergraduate', '14 days', fine
        assert is_interior_cell((0.40, 0.17, 0.42, 0.19), row)                                      # the lone '4' with space on both sides
        assert not is_interior_cell((0.545, 0.17, 0.55, 0.19), row)                                 # a badge touching its right neighbour
        badge_row = row + [(0.56, 0.17, 0.70, 0.19), (0.30, 0.17, 0.51, 0.19)]
        assert not is_interior_cell((0.52, 0.17, 0.535, 0.19), badge_row)                           # nearest right neighbour is 0.025 away although others are far
        assert not is_interior_cell((0.02, 0.17, 0.04, 0.19), row)                                  # the row-number column: nothing on its left
        assert not is_interior_cell((0.40, 0.30, 0.42, 0.32), row)                                  # a different row

    @pytest.mark.skipif(not LIBRARY.exists(), reason="evaluation page not rendered (python -m eval.build_testset)")
    def test_the_library_four_is_recovered_and_nothing_else_is_invented(self, tmp_path):
        """The default detector draws no box around the lone '4'; the recovery pass adds it, and only it."""
        from backend.app.cv.cells import recover_numeric_cells
        from backend.app.cv.ocr import ocr_image
        boxes, size = ocr_image(LIBRARY)
        before = {b.text for b in boxes}
        assert "4" not in before
        n = recover_numeric_cells(LIBRARY, boxes, size)
        added = [b for b in boxes if b.text not in before]
        assert n >= 1 and any(b.text == "4" and b.conf >= 0.9 for b in added)
        assert all(_NUM.match(b.text) for b in added)


def region(i, kind, text, y, page=1):
    return {"id": f"r{i}", "page": page, "type": kind, "text": text, "text_raw": text, "bbox": [0.1, y, 0.9, y + 0.02], "conf": 0.9, "lang": "en",
            "spans": [{"text": text, "lang": "en"}]}


MESS = [region(0, "heading", "Mess Timings मेस समय", 0.1),
        region(1, "table_row", "Meal भोजन | Time समय", 0.13),
        region(2, "table_row", "Dinner रात का खाना | 8:00 PM 9:30 PM", 0.16)]


class TestTableCaption:
    def test_a_row_chunk_starts_with_the_heading_above_its_table(self, monkeypatch):
        monkeypatch.setattr(get_settings(), "chunk_table_caption", True)
        chunks = build_chunks({"doc_id": "d", "regions": MESS})
        row = next(c for c in chunks if c["type"] == "table_row")
        assert row["text"] == "Mess Timings मेस समय\nMeal भोजन: Dinner रात का खाना; Time समय: 8:00 PM 9:30 PM"
        assert row["bbox"] == MESS[2]["bbox"]                           # the citation box is still the row, not the heading
        assert "r0" in row["source_region_ids"]
        assert any(c["text"] == "Mess Timings मेस समय" for c in chunks)  # the heading keeps its own chunk

    def test_can_be_switched_off(self, monkeypatch):
        monkeypatch.setattr(get_settings(), "chunk_table_caption", False)
        row = next(c for c in build_chunks({"doc_id": "d", "regions": MESS}) if c["type"] == "table_row")
        assert row["text"] == "Meal भोजन: Dinner रात का खाना; Time समय: 8:00 PM 9:30 PM"

    def test_no_caption_without_a_heading_directly_above(self, monkeypatch):
        monkeypatch.setattr(get_settings(), "chunk_table_caption", True)
        regions = [region(0, "paragraph", "Some preceding paragraph.", 0.1)] + MESS[1:]
        row = next(c for c in build_chunks({"doc_id": "d", "regions": regions}) if c["type"] == "table_row")
        assert row["text"].startswith("Meal भोजन")


def test_phase16_results_are_recorded_and_the_unshipped_addressee_fix_is_justified():
    import json
    res = Path(__file__).resolve().parents[2] / "eval" / "results"
    probe = json.loads((res / "phase16" / "f3_addressee_probe.json").read_text(encoding="utf-8"))
    leak = probe["wrong_role_questions_vs_the_role_synonym_tag"]
    assert leak["Who is the client?"]["tagged"] > get_settings().refusal_threshold         # the reason the fix was not shipped
    assert max(probe["tags"]["Addressee (recipient name and address): "]) < get_settings().refusal_threshold   # generic tags do not help
    both = json.loads((res / "phase16" / "eval_both" / "results.json").read_text(encoding="utf-8"))["modes"]["hybrid_rerank"]
    assert both["refusal"]["separation"]["unanswerable_max"] < get_settings().refusal_threshold - 0.5          # margin kept
    text = (res / "SUMMARY.md").read_text(encoding="utf-8")
    assert "## Phase 16: threshold -3.75, and the table / layout failures" in text and "| Correct | 116/129 | 120/129 |" in text

"""Phase 10: in-plane deskew and the OCR-quality gate. Every OCR string below is real output from the Phase 8b photographs."""
import json
from pathlib import Path

import pytest
from PIL import Image

from backend.app import qa
from backend.app.config import get_settings
from backend.app.cv.deskew import deskew_image, estimate_skew
from backend.app.rag.quality import garble_ratio, is_garbled_token, passage_is_trustworthy

RES = Path(__file__).resolve().parents[2] / "eval" / "results"
PAGE = Path(__file__).resolve().parents[2] / "eval" / "testset" / "docs" / "fee_notice.png"


@pytest.fixture(scope="module")
def page():
    if not PAGE.exists():
        pytest.skip("evaluation page image not rendered (python -m eval.build_testset)")
    return Image.open(PAGE).convert("RGB")


class TestDeskew:
    @pytest.mark.parametrize("tilt", [-6, -3, 3, 6])
    def test_a_known_tilt_is_recovered(self, page, tilt):
        rotated = page.rotate(tilt, resample=Image.BICUBIC, fillcolor=(244, 241, 234))
        angle, gain = estimate_skew(rotated)
        assert angle == pytest.approx(-tilt, abs=0.5) and gain > 5

    def test_a_flat_page_is_left_alone(self, page):
        out, angle, _ = deskew_image(page)
        assert angle == 0.0 and out is page          # the scan's own +-0.3 degree rotation is below the 0.75 degree floor

    def test_a_tilted_page_is_straightened(self, page):
        rotated = page.rotate(5, resample=Image.BICUBIC, fillcolor=(244, 241, 234))
        out, angle, _ = deskew_image(rotated)
        assert angle == pytest.approx(-5, abs=0.5)
        left, _ = estimate_skew(out)
        assert abs(left) < 0.5

    def test_can_be_switched_off(self, page, monkeypatch, tmp_path):
        from backend.app.cv.deskew import deskew_file

        p = tmp_path / "tilted.png"
        page.rotate(5, resample=Image.BICUBIC, fillcolor=(244, 241, 234)).save(p)
        before = p.read_bytes()
        monkeypatch.setattr(get_settings(), "deskew_enabled", False)
        assert deskew_file(p) == 0.0 and p.read_bytes() == before


class TestGarbleMeasure:
    @pytest.mark.parametrize("text,flagged", [
        ("Loe~cvm President Saciv", True),                                        # handwritten signature
        ("ब्लैँ Gaushala Reg8xo ब्ै", True),                                      # circular stamp: digit buried in a word
        ("Name of Student Snb2nimm S6^/ ७०२", True),                              # handwritten name
        ("In case of fire use the exit near Room 204 and call the lab assistant at extension 3141.", False),
        ("P/346/2017 U72200MH2018PTC000000 23CSU408 HC-05/HC-06", False),         # real identifiers mix letters and digits
        ("Contact sunny200878@gmail.com or 92121-34140", False),
        ("$ Sharma Properties\nResidential Commercial leasing", False),            # a logo mark read as "$" is not a garbled word
        ("पंजीकरण के लिए ₹150 वार्षिक शुल्क देय होगा।", False),
    ])
    def test_flags_junk_and_not_legible_text(self, text, flagged):
        assert (garble_ratio(text) >= get_settings().garble_ratio_max) == flagged

    def test_token_rules(self):
        assert is_garbled_token("Snb2nimm") and is_garbled_token("S6^/") and is_garbled_token("३c९७५०")
        assert not is_garbled_token("2150") and not is_garbled_token("$") and not is_garbled_token("a@b.com")


class TestGate:
    def test_thresholds(self):
        s = get_settings()
        good = {"text": "The monthly mess fee is ₹3,500.", "ocr_conf": 0.32}        # legible but low confidence (digits and the rupee sign)
        assert passage_is_trustworthy(good, s.ocr_conf_min, s.garble_ratio_max)[0]
        assert not passage_is_trustworthy({**good, "ocr_conf": 0.22}, s.ocr_conf_min, s.garble_ratio_max)[0]
        assert not passage_is_trustworthy({"text": "Loe~cvm President Saciv", "ocr_conf": 0.9}, s.ocr_conf_min, s.garble_ratio_max)[0]
        assert passage_is_trustworthy({"text": "plain text, no confidence stored"}, s.ocr_conf_min, s.garble_ratio_max)[0]   # pre-Phase-10 index

    def _ask(self, monkeypatch, chunk, score=2.0):
        monkeypatch.setattr(qa, "get_index", lambda doc: object())
        monkeypatch.setattr(qa, "retrieve", lambda idx, q, mode, k, query=None: [{"chunk": {"page": 1, "bbox": [0, 0, 1, 1], **chunk}, "rerank_score": score, "score": score, "rank": 1}])

        def boom(*a, **k):
            raise AssertionError("the LLM must not be called for a refused question")

        monkeypatch.setattr(qa.groq_client, "generate", boom)
        return qa.answer_question("doc", "What is the registration number?")

    def test_a_garbled_top_passage_is_refused_without_calling_the_llm(self, monkeypatch):
        r = self._ask(monkeypatch, {"text": "ब्लैँ Gaushala Reg8xo ब्ै", "ocr_conf": 0.22})
        assert r["refused"] and r["route"] == "refused_low_ocr_quality" and r["source"] is None

    def test_the_gate_can_be_switched_off(self, monkeypatch):
        monkeypatch.setattr(get_settings(), "ocr_quality_gate", False)
        with pytest.raises(AssertionError, match="LLM must not be called"):
            self._ask(monkeypatch, {"text": "ब्लैँ Gaushala Reg8xo ब्ै", "ocr_conf": 0.22})     # reaches the (booby-trapped) LLM


class TestRecordedResults:
    def test_deskew_restores_order_on_pure_tilt_and_leaves_flat_pages_alone(self):
        d = json.loads((RES / "deskew_synthetic.json").read_text(encoding="utf-8"))["by_tilt"]
        assert d["0"]["off"] == {**d["0"]["on"], "mean_angle_applied": d["0"]["off"]["mean_angle_applied"]}
        for t in ("-6", "6", "-3", "3"):
            assert d[t]["on"]["lcs_ratio"] > 0.95 and d[t]["on"]["lcs_ratio"] - d[t]["off"]["lcs_ratio"] > 0.15

    def test_gate_costs_nothing_on_the_recorded_documents_and_the_summary_says_what_it_caught(self):
        g = json.loads((RES / "phase10_gate.json").read_text(encoding="utf-8"))
        assert g["thresholds"] == {"ocr_conf_min": 0.3, "garble_ratio_max": 0.2}
        assert g["synthetic"]["gate_would_refuse_correct"] == 0 and g["train_positives"]["gate_would_refuse"] == 0
        assert g["correct_answers_lost_to_gate"] == [] and len(g["caught_by_gate"]) == 2
        text = (RES / "SUMMARY.md").read_text(encoding="utf-8")
        assert "## Phase 10: confident wrong answers" in text and f"it catches {len(g['caught_by_gate'])} of the {g['phase8b_bad_answers_in_base']}" in text

    def test_summary_reports_the_dataset_composition(self):
        comp = json.loads((RES / "phase9_dataset.json").read_text(encoding="utf-8"))["composition"]
        text = (RES / "SUMMARY.md").read_text(encoding="utf-8")
        assert "## Phase 10 part B" in text and f"| {comp['train']['pairs']} |" in text
        assert comp["train"]["distinct_facts"] >= 60 and comp["train"]["near_threshold_share"] >= 0.15

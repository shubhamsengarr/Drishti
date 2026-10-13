"""Phase 2: cleaning, language ID, query normalization, entities.

The noisy strings below are REAL EasyOCR output from the Phase 1 synthetic sample
(backend/tests/fixtures/phase1_sample_regions.json), not invented examples.
"""
import json
from pathlib import Path

import pytest

from backend.app.nlp.clean import (clean_region, clean_text, to_devanagari_digits,
                                   to_latin_digits)
from backend.app.nlp.entities import extract_entities, find_amounts, find_dates
from backend.app.nlp.hinglish_lexicon import LEXICON
from backend.app.nlp.lang import detect_language, devanagari_ratio, split_by_language
from backend.app.nlp.normalize_query import normalize_query
from backend.app.nlp.process import enrich_payload

FIXTURE = Path(__file__).parent / "fixtures" / "phase1_sample_regions.json"


@pytest.fixture(scope="module")
def raw_payload():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def enriched(raw_payload):
    return enrich_payload(raw_payload)


def region(payload, rid):
    return next(r for r in payload["regions"] if r["id"] == rid)


# ---------------------------------------------------------------- clean: real OCR noise
class TestCleanRealNoise:
    def test_devanagari_digits_in_english_context(self):
        assert clean_text("१५ November २०२५") == "15 November 2025"
        assert clean_text("between १०:०० AM and ४:०० PM.") == "between 10:00 AM and 4:00 PM."

    @pytest.mark.parametrize("raw, expected", [
        ("र१२००", "₹1200"),          # glued, no space (p1_r004)
        ("रें ५००", "₹500"),         # रें + space (p1_r005)
        ("र३००", "₹300"),            # p1_r006
        ("रु. 500", "₹500"),
        ("Rs. 750", "₹750"),
        ("₹ 90", "₹90"),
    ])
    def test_currency_repair(self, raw, expected):
        assert clean_text(raw) == expected

    def test_currency_repair_does_not_touch_real_words(self):
        # र ending a word must not become ₹
        assert clean_text("घर १० दिन") == "घर 10 दिन"
        assert "₹" not in clean_text("शहर 5 किमी")

    def test_danda_pipe_and_abbreviation_sign(self):
        assert clean_text("जमा करना अनिवार्य है| विलंब से") == "जमा करना अनिवार्य है। विलंब से"
        assert clean_text("नहीं किए जाएँगे |") == "नहीं किए जाएँगे।"
        assert clean_text("संपर्क करें|") == "संपर्क करें।"
        assert clean_text("है॰ अगला") == "है। अगला"            # ॰ at a sentence end -> danda
        assert clean_text("बी॰एससी. तृतीय") == "बी.एससी. तृतीय"   # ॰ inside an abbreviation -> "."

    def test_pipe_after_english_is_left_alone(self):
        assert clean_text("Yes | No") == "Yes | No"

    def test_roman_numeral_fix_is_scoped(self):
        assert clean_text("B.Sc. Semester Ill are") == "B.Sc. Semester III are"
        assert clean_text("Sem Ill exam") == "Sem III exam"
        assert clean_text("Sem. IIl exam") == "Sem. III exam"
        # not a spellchecker: "Ill" elsewhere is a real word and stays
        assert clean_text("He was Ill today") == "He was Ill today"
        assert clean_text("Ill-advised plan") == "Ill-advised plan"

    def test_number_words_untouched_and_digits_reversible(self):
        s = "एक सौ बीस रुपये और पाँच हज़ार"
        assert to_latin_digits(s) == s
        assert clean_text("पाँच हज़ार") == "पाँच हज़ार"
        assert to_devanagari_digits(to_latin_digits("१२०० २०२५")) == "१२०० २०२५"

    def test_digits_keep_mode(self):
        assert clean_text("१५ November २०२५", digits="keep") == "१५ November २०२५"
        assert clean_text("र१२००", digits="keep") == "₹१२००"      # repair still works
        assert clean_text("15 Nov", digits="devanagari") == "१५ Nov"

    def test_dehyphenation_whitespace_nfc(self):
        assert clean_text("exami-\nnation  form") == "examination form"
        assert clean_text("exami- nation") == "examination"
        assert clean_text("10-15 November") == "10-15 November"     # ranges untouched
        assert clean_text("Hello  ,  world !") == "Hello, world!"
        assert clean_text("क​ा") == "का"                         # zero-width debris dropped
        assert clean_text("क़") == "क़"           # NFC-stable


# ---------------------------------------------------------------- clean_region on real data
class TestCleanRegionRealData:
    def test_merged_region_kept_and_split(self, enriched):
        r = region(enriched, "p1_r002")
        assert r["text_raw"].startswith("All students of B.Sc. Semester Ill")   # original kept
        assert "Semester III" in r["text"]
        assert r["text"].count("।") == 2 and "|" not in r["text"] and "॰" not in r["text"]
        langs = [s["lang"] for s in r["spans"]]
        assert langs == ["en", "hi"]
        assert r["spans"][0]["text"].startswith("All students")
        assert r["spans"][1]["text"].startswith("बी.एससी.")
        assert " ".join(s["text"] for s in r["spans"]) == r["text"]            # nothing lost

    @pytest.mark.parametrize("rid, expected", [
        ("p1_r004", "Exam Fee परीक्षा शुल्क | ₹1200 | 15 November 2025"),
        ("p1_r005", "Late Fee विलंब शुल्क | ₹500 | 25 November 2025"),
        ("p1_r006", "Marksheet Fee अंकपत्र शुल्क | ₹300 | 30 November 2025"),
    ])
    def test_fee_table_rows(self, enriched, rid, expected):
        r = region(enriched, rid)
        assert r["text"] == expected
        assert r["text_raw"] != expected
        assert len(r["spans"]) == 3                       # one span per cell

    def test_last_paragraph(self, enriched):
        r = region(enriched, "p1_r007")
        assert "10:00 AM" in r["text"] and "4:00 PM" in r["text"] and "सुबह 10 बजे" in r["text"]
        assert r["text"].endswith("करें।")
        assert [s["lang"] for s in r["spans"]] == ["en", "hi"]

    def test_bilingual_heading_and_label_are_split_sensibly(self, enriched):
        assert [s["lang"] for s in region(enriched, "p1_r000")["spans"]] == ["en", "hi"]
        assert len(region(enriched, "p1_r001")["spans"]) == 1     # "NOTICE सूचना" stays whole

    def test_geometry_untouched(self, raw_payload, enriched):
        for a, b in zip(raw_payload["regions"], enriched["regions"]):
            assert a["bbox"] == b["bbox"] and a["id"] == b["id"] and a["type"] == b["type"]


# ---------------------------------------------------------------- lang
class TestLang:
    def test_ratio_thresholds(self):
        assert devanagari_ratio("1200 ₹ 15") == 0.0
        assert detect_language("परीक्षा फॉर्म जमा करें")["lang"] == "hi"
        assert detect_language("the examination form must be submitted")["lang"] == "en"
        assert detect_language("Exam Fee परीक्षा शुल्क")["lang"] == "mixed"
        assert detect_language("1200 | 15 / 11")["lang"] == "und"

    def test_latin_hinglish_uses_lexicon(self):
        assert detect_language("last date kab hai")["lang"] == "hinglish"

    def test_langdetect_tiebreak_is_deterministic(self):
        t = "The examination section will publish the results after the winter session ends"
        assert {detect_language(t)["lang"] for _ in range(5)} == {"en"}

    def test_split_single_language_and_empty(self):
        assert split_by_language("") == []
        assert [s["lang"] for s in split_by_language("only english words here")] == ["en"]


# ---------------------------------------------------------------- entities (real sample)
class TestEntitiesRealData:
    def test_sample_facts(self, enriched):
        facts = enriched["entities"]
        summary = [(f["region_id"], f["type"], f["value"]) for f in facts]
        assert summary == [
            ("p1_r004", "amount", 1200), ("p1_r004", "deadline", "2025-11-15"),
            ("p1_r005", "amount", 500), ("p1_r005", "deadline", "2025-11-25"),
            ("p1_r006", "amount", 300), ("p1_r006", "deadline", "2025-11-30"),
        ]
        d = facts[1]
        assert d["label"] == "Exam Fee परीक्षा शुल्क" and d["text"] == "15 November 2025"
        assert 0 < d["confidence"] <= 1 and facts[0]["currency"] == "INR"

    def test_deadline_comes_from_column_header_cue(self, raw_payload):
        rows = [r for r in raw_payload["regions"] if r["type"] == "table_row"]
        # without the header row there is no cue, so the same dates are plain dates
        no_header = extract_entities([clean_region(r) for r in rows[1:]])
        assert {f["type"] for f in no_header if f["value"] == "2025-11-15"} == {"date"}

    def test_confidence_scales_with_ocr_confidence(self, raw_payload):
        lo = dict(raw_payload["regions"][4], conf=0.1)
        hi = dict(raw_payload["regions"][4], conf=1.0)
        f_lo = extract_entities([clean_region(lo)])
        f_hi = extract_entities([clean_region(hi)])
        assert f_lo[0]["confidence"] < f_hi[0]["confidence"]


class TestEntityPatterns:
    @pytest.mark.parametrize("text, iso", [
        ("15 November 2025", "2025-11-15"),
        ("15th Nov, 2025", "2025-11-15"),
        ("November 15, 2025", "2025-11-15"),
        ("15/11/2025", "2025-11-15"),
        ("15-11-25", "2025-11-15"),
        ("2025-11-15", "2025-11-15"),
        ("15 नवंबर 2025", "2025-11-15"),
        ("१५ नवम्बर २०२५", "2025-11-15"),            # Devanagari digits (converted first)
        ("3 फ़रवरी 2026", "2026-02-03"),             # nukta form
        ("3 फरवरी 2026", "2026-02-03"),
        ("12 अक्तूबर 2024", "2024-10-12"),
        ("15 November", "--11-15"),                  # no year
    ])
    def test_dates(self, text, iso):
        from backend.app.nlp.entities import _fold
        folded, _ = _fold(to_latin_digits(text))
        assert [d["value"] for d in find_dates(folded)] == [iso]

    def test_invalid_dates_rejected(self):
        assert find_dates("31/02/2025") == [] and find_dates("45 November 2025") == []

    @pytest.mark.parametrize("text, value, currency", [
        ("₹1200", 1200, "INR"), ("₹ 1,200", 1200, "INR"), ("Rs. 500", 500, "INR"),
        ("₹2.5 lakh", 250000, "INR"), ("₹5 हजार", 5000, "INR"), ("5 हज़ार रुपये", 5000, None),
        ("1500 rupees", 1500, "INR"), ("2 लाख रुपए", 200000, "INR"), ("₹1,00,000", 100000, "INR"),
    ])
    def test_amounts(self, text, value, currency):
        from backend.app.nlp.entities import _fold
        got = find_amounts(_fold(text)[0])[0]["value"]
        assert got[0] == value
        if currency:
            assert got[1] == currency

    def test_deadline_cues(self):
        def kinds(t):
            region = {"id": "r", "page": 1, "type": "paragraph", "text": t, "conf": 1.0}
            return [f["type"] for f in extract_entities([region]) if f["value"].startswith("2025")]
        assert kinds("Last date: 15 November 2025") == ["deadline"]
        assert kinds("अंतिम तिथि 15 नवंबर 2025 है") == ["deadline"]
        assert kinds("Fees are due by 15/11/2025") == ["deadline"]
        assert kinds("15 November 2025 is the last date") == ["deadline"]
        assert kinds("The result was declared on 15 November 2025") == ["date"]


# ---------------------------------------------------------------- normalize_query
QUERIES = [
    # (query, expected language, substring expected in normalized output or None)
    # English
    ("What is the last date to submit the exam form?", "en", None),
    ("How much is the late fee?", "en", None),
    ("When is the examination form due?", "en", None),
    ("Who should I contact for queries?", "en", None),
    ("Is late submission accepted?", "en", None),
    ("Ask me about the marksheet fee", "en", None),            # "me" must not trigger Hinglish
    # Hindi (Devanagari)
    ("परीक्षा शुल्क कितना है?", "hi", None),
    ("अंतिम तिथि क्या है?", "hi", None),
    ("फॉर्म कब तक जमा करना है", "hi", None),
    ("विलंब शुल्क कितना लगेगा?", "hi", None),
    ("अंकपत्र शुल्क की अंतिम तारीख कब है", "hi", None),
    ("परीक्षा फॉर्म कैसे भरना है?", "hi", None),
    ("१५ नवंबर तक फीस कितनी है", "hi", "15 नवंबर"),             # Devanagari digits normalized
    # Hinglish (Roman script)
    ("exam fee kitni hai", "hinglish", "कितनी है"),
    ("last date kab hai", "hinglish", "कब है"),
    ("form kaise bharna hai", "hinglish", "कैसे भरना है"),
    ("late fee kitna lagega", "hinglish", "कितना लगेगा"),
    ("antim tithi kya hai", "hinglish", "अंतिम तिथि क्या है"),
    ("marksheet fee kitni hai?", "hinglish", "कितनी है?"),
    ("kab tak jama karna hai", "hinglish", "कब तक जमा करना है"),
    ("pariksha shulk kitna hai", "hinglish", "परीक्षा शुल्क कितना है"),
    ("kya late form accept hoga", "hinglish", "क्या late form accept होगा"),
    ("mujhe form kaise bharna chahiye", "hinglish", "मुझे form कैसे भरना चाहिए"),
    ("Exam Fee KITNA hai", "hinglish", "कितना"),                # case-insensitive
    ("contact kaun karein", "hinglish", "कौन करें"),
    ("1200 rupaye", "hinglish", "रुपये"),
    # code-mixed script
    ("last date क्या है", "hinglish", "last date क्या है"),
    ("exam fee कितनी है", "hinglish", None),
    ("Is there a late fee? yes ya no", "en", None),             # one weak hit (<34%) stays English
    ("late fee की last date kab hai", "hinglish", "की last date कब है"),
]


def test_lexicon_size_is_small_and_documented():
    assert 40 <= len(LEXICON) <= 60


@pytest.mark.parametrize("query, lang, fragment", QUERIES)
def test_normalize_query(query, lang, fragment):
    out = normalize_query(query)
    assert out["original"] == query                      # never altered
    assert out["query_language"] == lang
    if fragment:
        assert fragment in out["normalized"]
    if lang == "en":
        assert out["normalized"] == query.strip()
    if lang == "hinglish" and query.isascii():
        # English loanwords are intentionally left in Latin script
        assert any(c.isascii() and c.isalpha() for c in out["normalized"]) or "form" not in query


def test_query_edge_cases():
    assert normalize_query("")["query_language"] == "en"
    assert normalize_query("   ")["normalized"] == ""
    assert normalize_query("?")["query_language"] == "en"
    assert len(QUERIES) >= 30


# ---------------------------------------------------------------- pipeline integration
def test_enrich_payload_keeps_everything(raw_payload, enriched):
    assert len(enriched["regions"]) == len(raw_payload["regions"])
    assert all("text_raw" in r and "spans" in r and "lang" in r for r in enriched["regions"])
    assert "nlp" in enriched["timings_s"] and enriched["entities"]
    # idempotent: enriching an already-enriched payload keeps text_raw as the original OCR text
    again = enrich_payload(enriched)
    assert [r["text_raw"] for r in again["regions"]] == [r["text"] for r in raw_payload["regions"]]
    assert [r["text"] for r in again["regions"]] == [r["text"] for r in enriched["regions"]]

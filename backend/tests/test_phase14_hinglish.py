"""Phase 14: romanized-Hindi detection/transliteration from published models (IndicLID-FTR, IndicXlit, wordfreq), and document-aware
reranking. The model files are downloaded once (python -m backend.app.nlp.romanized_hindi); tests that need them skip otherwise."""
from pathlib import Path

import pytest

from backend.app.config import get_settings

MODELS = Path(get_settings().models_dir)
needs_models = pytest.mark.skipif(
    not (MODELS / "indiclid" / "indiclid-ftr" / "model_baseline_roman.bin").exists()
    or not (MODELS / "indicxlit" / "indicxlit_ct2_fp32" / "model.bin").exists(),
    reason="romanized-Hindi models not downloaded (python -m backend.app.nlp.romanized_hindi)")


@needs_models
class TestLibraryDetection:
    @pytest.mark.parametrize("q", ["mujhe kbse jana h", "paise kitne milenge", "pehle din kitne baje pahuchna h", "mera mentor kon h",
                                   "candidate kisko report karega?", "hostel mein wapas aane ka time kya hai?"])
    def test_colloquial_hinglish_is_detected(self, q):
        """All of these were classified as English by the 55-word list (Phase 13)."""
        from backend.app.nlp.romanized_hindi import classify
        assert classify(q)["is_romanized_hindi"]

    @pytest.mark.parametrize("q", ["What is the late fee?", "When does the internship start?", "Who is the advocate?",
                                   "What is the registration number of the gaushala?", "Is a joining bonus offered?", "What is the CTC?",
                                   "Ask me about the marksheet fee", "hostel curfew timing"])   # IndicLID alone calls the last two Indic
    def test_english_stays_english(self, q):
        from backend.app.nlp.romanized_hindi import classify
        assert not classify(q)["is_romanized_hindi"]

    @pytest.mark.parametrize("word,expected", [("kitne", "कितने"), ("wapas", "वापस"), ("chhutti", "छुट्टी"), ("milenge", "मिलेंगे"),
                                               ("kaun", "कौन"), ("antim", "अंतिम")])
    def test_transliteration_is_rescored_by_hindi_frequency(self, word, expected):
        from backend.app.nlp.romanized_hindi import word_to_devanagari
        assert word_to_devanagari(word) == expected

    @pytest.mark.parametrize("word", ["fee", "date", "exam", "hostel", "internship", "UG", "CTC", "kbse"])
    def test_english_words_acronyms_and_unresolvable_contractions_stay_latin(self, word):
        from backend.app.nlp.romanized_hindi import word_to_devanagari
        assert word_to_devanagari(word) == word

    def test_library_mode_normalises_the_query(self, monkeypatch):
        from backend.app.nlp.normalize_query import normalize_query
        monkeypatch.setattr(get_settings(), "query_lid", "library")
        r = normalize_query("Diwali ki chhutti kab hai?")
        assert r["query_language"] == "hinglish" and r["normalized"] == "दिवाली की छुट्टी कब है?"
        assert normalize_query("What is the late fee?")["query_language"] == "en"


def test_document_context_is_prepended_only_when_enabled(monkeypatch):
    from backend.app.rag import index as I
    from backend.app.rag.rerank import passage_text

    monkeypatch.setitem(I._CONTEXT, "docX", "SUMMER INTERNSHIP PROGRAMME 2026")
    chunk = {"doc_id": "docX", "text": "internship will be from 1st july to 21st august"}
    monkeypatch.setattr(get_settings(), "rerank_doc_context", False)
    assert passage_text(chunk) == chunk["text"]
    monkeypatch.setattr(get_settings(), "rerank_doc_context", True)
    assert passage_text(chunk) == "SUMMER INTERNSHIP PROGRAMME 2026\n" + chunk["text"]

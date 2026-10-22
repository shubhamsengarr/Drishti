"""Phase 18: script-agnostic answer scoring (eval/scripts_match.py, used by eval.metrics.answer_has_keys for BOTH gates)."""
import pytest

from eval import metrics as M

pytestmark = pytest.mark.skipif(not __import__("backend.app.nlp.romanized_hindi", fromlist=["x"]).available(), reason="IndicXlit models not installed")


@pytest.mark.parametrize("answer,keys", [
    ("Nahi, mobile phone exam hall mein allowed nahi hai.", ["not|नहीं|मना"]),               # q018: Roman answer, Devanagari key
    ("Ek student do guests la sakta hai.", ["2|two|दो"]),                                     # q054: "do" is also an English word
    ("Classes resume karne ke baad paanch din mein medical certificate dena hai.", ["5|five|पाँच|पांच"]),   # q111
    ("छात्रावास में रात 10 बजे तक वापस आना है", ["hostel|छात्रावास"]),                         # Devanagari answer, either key script
    ("हॉस्टल में वापस आने का समय 10 PM है", ["hostel"]),                                       # Devanagari answer, Latin key
])
def test_a_correct_answer_matches_whichever_script_the_key_uses(answer, keys):
    assert M.answer_has_keys(answer, keys)


@pytest.mark.parametrize("answer,keys", [
    ("No guests are allowed.", ["2|two|दो"]),
    ("Students may bring three guests.", ["2|two|दो"]),
    ("Ek student teen guests la sakta hai.", ["2|two|दो"]),
    ("Haan, mobile phone allowed hai.", ["not|नहीं|मना"]),
    ("Fee kuch nahi hai", ["500"]),                                                           # digits are never matched by transliteration
])
def test_a_wrong_answer_is_not_rescued_by_transliteration(answer, keys):
    assert not M.answer_has_keys(answer, keys)


def test_what_matched_before_still_matches():
    assert M.answer_has_keys("The exam fee is ₹1,200 [1]", ["1200"])
    assert M.answer_has_keys("Last date is 15 November 2025", ["15", "nov|november"])
    assert not M.answer_has_keys("Last date is 1500", ["15"])         # numeric alternatives stay whole-token

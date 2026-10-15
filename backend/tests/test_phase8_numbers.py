"""Phase 8: number misreads. Every string below is real EasyOCR output on the evaluation documents (primary = the
hi+en recognizer, secondary = the English-only recognizer reading the same line); the diagnosis is in SUMMARY.md.

Root cause: the hi+en recognizer has no rupee sign in its output set and substitutes र / २ / ३ / "="; it also reads Latin
digits as Devanagari digits and loses or replaces lakh commas ("8,40,000" -> "8 ४०;०००")."""
import pytest

from backend.app.cv.numeric import digits_of, reconcile
from backend.app.nlp.clean import clean_text


def fixed(primary, secondary):
    return reconcile(primary, secondary)[0]


class TestReconcile:
    def test_rupee_read_as_a_digit_is_recovered(self):
        """"₹150" came back as the number 2150 (the rupee sign read as the digit २)."""
        assert fixed("वाहन का पंजीकरण सुरक्षा कार्यालय में कराना अनिवार्य है और पंजीकरण के लिए २१५०", "41 toflarU THI 414fay 4 #RTAT 3fdr4 8 3ir <150") \
            .endswith("के लिए ₹150")
        assert fixed("नया स्टिकर २५० के शुल्क पर प्राप्त", "Rror &G1 4 741 Reor <50 & %ad Q HG") == "नया स्टिकर ₹50 के शुल्क पर प्राप्त"

    def test_rupee_read_as_digit_with_a_letter_o_for_zero(self):
        assert fixed("A condonation fee of 35O0 per course", "A condonation fee of <500 per course") == "A condonation fee of ₹500 per course"

    def test_lakh_commas_are_restored(self):
        assert fixed("Your annual cost to company (CTC) will be र8 ४०;०००. This comprises", "Your annual cost to company (CTC) will be <8,40,000. This comprises") \
            == "Your annual cost to company (CTC) will be ₹8,40,000. This comprises"
        assert fixed("allowance of र२ ४०,००० and the Companys", "allowance of ₹2,40,000 and the Companys") == "allowance of ₹2,40,000 and the Companys"

    def test_devanagari_digits_inside_latin_text_become_latin(self):
        assert fixed("Your date of joining will be ३० June २०२६. You are", "Your date of joining will be 30 June 2026. You are") \
            == "Your date of joining will be 30 June 2026. You are"

    def test_clock_time_keeps_its_colon(self):
        """The English model renders a time's colon as a full stop; the primary reading's colon is kept."""
        assert fixed("Library hours 9:०० AM to ७:०० PM", "Library hours 9.00 AM to 7.00 PM") == "Library hours 9:00 AM to 7:00 PM"

    def test_garbage_words_in_the_secondary_reading_do_not_matter(self):
        assert fixed("अधिकतम गति सीमा १५ किलोमीटर प्रति घंटा है", "3fead4 Tfa rAT 15 faldizr %fal Hzr 81") == "अधिकतम गति सीमा 15 किलोमीटर प्रति घंटा है"

    @pytest.mark.parametrize("primary,secondary", [
        ("पहली बार २२०० का", "A +1 3rit- 444 Yaa &R 8200 &1"),                    # both readers disagree on the first digit: left alone
        ("fee of 2500 per course", "fee of 1500 per course"),                       # a real digit disagreement is never "fixed"
    ])
    def test_unexplained_disagreements_leave_the_primary_reading(self, primary, secondary):
        assert fixed(primary, secondary) == primary

    def test_a_time_whose_colon_one_reader_lost_and_the_other_read_as_a_digit_is_not_guessed(self):
        """The known remaining miss: "7:30" -> ७३० (primary) / 7330 (secondary). Not explained by a known confusion, so the
        number is left as read (730); the other, agreeing time on the line is still normalised."""
        assert fixed("प्रातः ७३० बजे से सायं ६:३० बजे", "THY Ml: 7330 qu d d1 6.30 &u}") == "प्रातः ७३० बजे से सायं 6:30 बजे"

    def test_a_genuine_leading_digit_is_kept_when_the_second_reading_agrees(self):
        assert fixed("fee of 2150 per course", "fee of 2150 per course") == "fee of 2150 per course"

    def test_no_second_reading_means_no_change(self):
        assert reconcile("fee of र५००", "") == ("fee of र५००", 0)

    def test_a_word_ending_in_ra_is_not_eaten(self):
        assert fixed("घर 10 बजे", "9T 10 &i") == "घर 10 बजे"

    def test_digits_of(self):
        assert digits_of("२,४०,०००") == "240000" and digits_of("35O0") == "3500"


class TestCleanup:
    def test_second_reading_rupee_after_a_stray_glyph(self):
        """"रै₹100": the primary glyph survived next to the corrected rupee sign."""
        assert clean_text("with a processing charge of रै₹100. पुस्तक") == "with a processing charge of ₹100. पुस्तक"

    def test_ra_glued_to_digits_is_still_a_rupee_sign(self):
        assert clean_text("fee of र५०० per course") == "fee of ₹500 per course"
        assert clean_text("charge of रै१००.") == "charge of ₹100."


# ------------------------------------------------------------------ the recorded measurements stay tied to the summary
import json
from pathlib import Path

from backend.app.config import get_settings

RES = Path(__file__).resolve().parents[2] / "eval" / "results"


class TestRecordedResults:
    def test_number_reading_is_on_by_default(self):
        assert get_settings().ocr_number_pass is True

    def test_ocr_number_accuracy_improved_and_nothing_regressed(self):
        d = json.loads((RES / "ocr_numbers.json").read_text(encoding="utf-8"))
        s = d["summary"]
        assert s["+ number reading"]["money"]["accuracy_mean"] > s["primary only"]["money"]["accuracy_mean"]
        assert s["+ number reading"]["notice"]["accuracy_mean"] >= s["primary only"]["notice"]["accuracy_mean"]
        for fact in {r["fact"] for r in d["runs"]["primary only"][0]}:
            before = [r["ok"] for rep in d["runs"]["primary only"] for r in rep if r["fact"] == fact]
            after = [r["ok"] for rep in d["runs"]["+ number reading"] for r in rep if r["fact"] == fact]
            assert not (all(before) and not all(after)), f"{fact}: the number reading broke a number that was read correctly"

    def test_summary_quotes_the_recorded_numbers(self):
        d = json.loads((RES / "ocr_numbers.json").read_text(encoding="utf-8"))
        text = (RES / "SUMMARY.md").read_text(encoding="utf-8")
        m = d["summary"]["+ number reading"]["money"]["accuracy_mean"]
        assert f"{m * 100:.1f}%" in text and "## Phase 8: number misreads" in text

    def test_real_documents_were_run_through_the_server_and_the_summary_reports_every_question(self):
        real = json.loads((RES / "real_photos.json").read_text(encoding="utf-8"))
        qs = [q for d in real["documents"].values() for q in d["questions"]]
        assert len(qs) == 27 and real["health"]["refusal_threshold"] == -3.5     # the threshold was NOT retuned for them
        text = (RES / "SUMMARY.md").read_text(encoding="utf-8")
        ok = sum(q["verdict"] == "correct" for q in qs if q["answerable"])
        assert f"{ok}/{sum(q['answerable'] for q in qs)} answerable questions correct" in text
        assert "None of the three is a true phone-camera photo" in text


def test_phone_photo_results_are_summarised_and_contain_no_personal_data():
    raw = (RES / "real_photos_phone.json").read_text(encoding="utf-8")
    d = json.loads(raw)
    qs = [q for doc in d["documents"].values() for q in doc["questions"]]
    assert len(qs) == 25 and d["health"]["refusal_threshold"] == -3.5
    assert "@" not in raw and "92121" not in raw and "23csu" not in raw.lower()
    text = (RES / "SUMMARY.md").read_text(encoding="utf-8")
    ok = sum(q["verdict"] == "correct" for q in qs if q["answerable"])
    assert f"Overall: {ok}/{sum(q['answerable'] for q in qs)} answerable correct" in text and "### Phase 8b" in text

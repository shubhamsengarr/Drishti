"""Phase 17: the deterministic verification of the LLM's structured answer, tested as an adversary would test it.

The guarantee: an answer is accepted only if its evidence quote is really in a CITED passage and every number in the answer is in the
evidence. Each test below is an attempt to slip something past that, or a legitimate answer that must not be rejected."""
import pytest

from backend.app.llm.verify import normalize, numbers, parse_answer_json, passage_index, quote_in, verify

P1 = "Your date of joining will be 30 June 2026. You are requested to report to the Human Resources department at 10:00 AM."
P2 = "Your annual cost to company (CTC) will be ₹8,40,000. This comprises a basic salary of ₹3,36,000."
P3 = "Meal भोजन: Dinner रात का खाना; Time समय: 8:00 PM 9:30 PM"
PASSAGES = [P1, P2, P3]


def ans(answer, quote, cited=("P1",), answerable=True):
    return {"answerable": answerable, "answer": answer, "cited_passage_ids": list(cited), "evidence_quote": quote}


def check(parsed, passages=PASSAGES):
    return verify(parsed, passages, min_ratio=0.90, min_chars=8)


class TestAcceptsLegitimateAnswers:
    def test_exact_quote_and_grounded_date(self):
        v = check(ans("The joining date is 30 June 2026.", "Your date of joining will be 30 June 2026."))
        assert v.ok and v.quote_passage == 1 and v.quote_ratio == 1.0

    def test_quote_differing_only_in_case_spacing_and_odd_spaces(self):
        v = check(ans("Dinner is 8:00 PM to 9:30 PM", "dinner   रात का खाना; time समय: 8:00 PM 9:30 PM", cited=("P3",)))
        assert v.ok

    def test_devanagari_digits_in_the_answer_match_latin_digits_in_the_passage(self):
        assert check(ans("जॉइनिंग ३० जून २०२६ को है", "date of joining will be 30 June 2026")).ok

    def test_indian_digit_grouping_is_the_same_number(self):
        assert check(ans("CTC is ₹840000", "cost to company (CTC) will be ₹8,40,000", cited=("P2",))).ok
        assert check(ans("CTC is ₹8,40,000", "cost to company (CTC) will be ₹8,40,000", cited=("P2",))).ok

    def test_ocr_noise_in_words_is_tolerated_but_the_digits_must_match_exactly(self):
        noisy = ["internship wll be from Ist july to 2lst august. Interns must report at the Pune office."]
        # a quote with a typo in a WORD matches the passage fuzzily
        v = verify(ans("From Ist july", "internship will be from Ist july to 2lst august", cited=("P1",)), noisy, min_ratio=0.90, min_chars=8)
        assert v.ok and 0.9 <= v.quote_ratio < 1.0
        # a quote that "corrects" the OCR's digits (1st for Ist, 21st for 2lst) is NOT this passage's text
        v = verify(ans("1 July to 21 August", "internship will be from 1st july to 21st august", cited=("P1",)), noisy, min_ratio=0.90, min_chars=8)
        assert not v.ok and v.reason == "quote_not_in_passage"
        # and an answer's number must be the passage's own spelling even when the quote is right
        v = verify(ans("21 August", "to 2lst august. Interns must report", cited=("P1",)), noisy, min_ratio=0.90, min_chars=8)
        assert not v.ok and v.reason == "numbers_not_grounded"

    def test_similar_text_with_a_different_number_is_refused(self):
        """Found by the adversarial tests: a plain fuzzy match accepted '₹5,000' against '₹3,000'."""
        passages = ["Caution deposit (refundable) जमानत राशि | ₹3,000 payable at admission"]
        v = verify(ans("The deposit is ₹5,000", "Caution deposit (refundable) जमानत राशि | ₹5,000 payable at admission", cited=("P1",)),
                   passages, min_ratio=0.90, min_chars=8)
        assert not v.ok and v.reason == "quote_not_in_passage"

    def test_an_answer_without_numbers_needs_only_the_quote(self):
        assert check(ans("Report to the Human Resources department.", "report to the Human Resources department")).ok

    def test_two_cited_passages_quote_from_either(self):
        v = check(ans("Joins 30 June 2026; CTC ₹8,40,000", "CTC) will be ₹8,40,000", cited=("P1", "P2")))
        assert v.ok and v.quote_passage == 2


class TestRefusesAttempts:
    def test_llm_says_not_answerable(self):
        v = check(ans("", "", cited=(), answerable=False))
        assert not v.ok and v.reason == "not_found"

    def test_fabricated_quote_that_looks_plausible(self):
        v = check(ans("The joining date is 1 July 2026.", "Your date of joining will be 1 July 2026."))
        assert not v.ok and v.reason in ("quote_not_in_passage", "numbers_not_grounded")

    def test_quote_is_a_paraphrase_or_translation_not_verbatim(self):
        v = check(ans("Dinner at 8 PM", "Dinner is served in the evening from eight o'clock", cited=("P3",)))
        assert not v.ok and v.reason == "quote_not_in_passage"
        v = check(ans("जॉइनिंग 30 जून 2026", "ज्वाइनिंग की तारीख 30 जून 2026 है"))
        assert not v.ok and v.reason == "quote_not_in_passage"

    def test_real_quote_but_from_a_passage_that_was_not_cited(self):
        v = check(ans("CTC is ₹8,40,000", "cost to company (CTC) will be ₹8,40,000", cited=("P1",)))     # the quote lives in P2
        assert not v.ok and v.reason == "quote_not_in_passage"

    def test_real_quote_but_a_different_number_in_the_answer(self):
        v = check(ans("The CTC is ₹9,40,000.", "cost to company (CTC) will be ₹8,40,000", cited=("P2",)))
        assert not v.ok and v.reason == "numbers_not_grounded" and "940000" in v.missing_numbers

    def test_number_present_only_in_a_passage_that_was_not_cited(self):
        v = check(ans("Joining 30 June 2026 and CTC 336000", "date of joining will be 30 June 2026", cited=("P1",)))
        assert not v.ok and v.reason == "numbers_not_grounded"        # 336000 is in P2, which was not cited

    def test_quote_too_short_to_prove_anything(self):
        for q in ("", "4", "30", "June 2"):
            v = check(ans("30 June 2026", q))
            assert not v.ok and v.reason == "quote_not_in_passage", q

    def test_unrelated_quote(self):
        v = check(ans("The fee is high", "completely unrelated sentence about parking fines"))
        assert not v.ok and v.reason == "quote_not_in_passage"

    @pytest.mark.parametrize("cited", [(), ("P9",), ("P0",), ("x",), ("P-1",)])
    def test_citation_must_name_a_passage_that_exists(self, cited):
        v = check(ans("30 June 2026", "date of joining will be 30 June 2026", cited=cited))
        assert not v.ok and v.reason == "no_citation"

    def test_empty_answer_even_with_a_valid_quote(self):
        v = check(ans("", "date of joining will be 30 June 2026"))
        assert not v.ok and v.reason == "no_citation"

    def test_invalid_json_is_a_refusal(self):
        v = check(None)
        assert not v.ok and v.reason == "invalid_json"

    def test_a_real_quote_with_an_answer_that_ignores_it_is_the_known_limit(self):
        """DOCUMENTED LIMIT: a true quote from a passage that does not answer the question, plus an answer that only reuses its numbers,
        passes (the 'how many cows' case). The verifier proves 'this text exists' and 'these numbers exist', not 'this answers that'."""
        v = check(ans("The office is at 10:00 AM", "report to the Human Resources department at 10:00 AM"))
        assert v.ok


class TestNormalisationAndNumbers:
    def test_normalize(self):
        assert normalize("  8:00 PM  to ९:३०  ") == "8:00 pm to 9:30"
        assert normalize("नाम़") == normalize("नाम")

    def test_numbers_ignore_citation_marks_and_thousand_separators(self):
        assert numbers("₹1,15,000 [1] and 8:00 [P2]") == ["115000", "8", "00"]

    def test_passage_index(self):
        assert [passage_index(x) for x in ("P2", "p3", "[P4]", 5, "none")] == [2, 3, 4, 5, None]

    def test_quote_in_scores(self):
        assert quote_in("date of joining", P1, 0.9) == 1.0
        assert quote_in("date of joinig will be 30 June 2026", P1, 0.9) >= 0.9
        assert quote_in("parking fine is two hundred rupees", P1, 0.9) < 0.9


class TestParsing:
    GOOD = '{"answerable": true, "answer": "x", "cited_passage_ids": ["P1"], "evidence_quote": "q"}'

    def test_plain_fenced_and_surrounded_json(self):
        for raw in (self.GOOD, f"```json\n{self.GOOD}\n```", f"Here you go: {self.GOOD} Hope that helps."):
            assert parse_answer_json(raw)["answerable"] is True

    @pytest.mark.parametrize("raw", ["", "not json", "{", '{"answer": "x"}', '{"answerable": "true"}', '{"answerable": 1}', "[1, 2]",
                                     '{"answerable": true, "cited_passage_ids": {"a": 1}}'])
    def test_malformed_is_rejected(self, raw):
        assert parse_answer_json(raw) is None

    def test_missing_optional_fields_default_to_empty(self):
        p = parse_answer_json('{"answerable": false}')
        assert p == {"answerable": False, "answer": "", "cited_passage_ids": [], "evidence_quote": ""}

    def test_a_single_cited_id_not_in_a_list_is_accepted(self):
        assert parse_answer_json('{"answerable": true, "answer": "a", "cited_passage_ids": "P2", "evidence_quote": "q"}')["cited_passage_ids"] == ["P2"]

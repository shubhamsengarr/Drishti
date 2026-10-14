# Drishti — evaluation summary

_Rendered by `python -m eval.summarize` from `eval/results/results.json`; do not edit by hand._

## Setup

- **Documents:** 8 synthetic scanned notices (fee notice, exam timetable, a Hindi-only scholarship circular, hostel rules, library rules, convocation notice, bus service, academic calendar). Rendered with PyMuPDF, degraded to look scanned, and processed by the **real pipeline** (EasyOCR on GPU → NLP cleanup → layout-aware chunking → multilingual-e5 + BM25). Chunks per document: 10–17.
- **Questions:** 96 = 72 answerable + 24 unanswerable (25%: 15 near-miss, 9 off-topic). 32 English / 32 Hindi / 32 Hinglish. Each of the 24 facts is asked in all three languages.
- **Gold:** the rectangle(s) where the fact is rendered on the page (known from the generator, independent of OCR). A retrieved chunk hits when it is on the page, overlaps horizontally, and covers at least 50% of the shorter box's height. Bilingual notices state a fact twice, so a hit on either region counts.
- **Models:** embeddings `intfloat/multilingual-e5-small`, reranker `BAAI/bge-reranker-v2-m3`, generator `openai/gpt-oss-120b` (Groq, temperature 0), RRF alpha 0.5, k = 5, rerank candidates 10.

## Retrieval (answerable questions, k = 5)

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---:|---:|---:|---:|
| BM25 only | 66.7% | 84.7% | 84.7% | 0.750 |
| Dense only (e5) | 77.8% | 90.3% | 94.4% | 0.842 |
| Hybrid (RRF) | 79.2% | 87.5% | 93.1% | 0.841 |
| Hybrid + rerank | 87.5% | 98.6% | 98.6% | 0.924 |

Recall@5 by question language:

| Mode | English | Hindi | Hinglish |
|---|---:|---:|---:|
| BM25 only | 83.3% | 95.8% | 75.0% |
| Dense only (e5) | 95.8% | 95.8% | 91.7% |
| Hybrid (RRF) | 95.8% | 95.8% | 87.5% |
| Hybrid + rerank | 95.8% | 100.0% | 100.0% |

## Refusal (each mode refuses when its top score is below a threshold calibrated for that mode)

| Mode | Threshold | Precision | Recall | F1 | Accuracy | F1 (leave-one-doc-out) | Acc. (leave-one-doc-out) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 1.913 | 0.58 | 0.62 | 0.600 | 0.792 | 0.500 | 0.688 |
| Dense only (e5) | 0.8192 | 0.66 | 0.79 | 0.717 | 0.844 | 0.654 | 0.812 |
| Hybrid (RRF) | 0.0162 | 0.57 | 0.54 | 0.553 | 0.781 | 0.471 | 0.719 |
| Hybrid + rerank | -4.26 | 0.75 | 1.00 | 0.857 | 0.917 | 0.769 | 0.875 |

_Positive class = should refuse (unanswerable). Precision = of the refusals, how many were right; recall = of the unanswerable questions, how many were refused._

**Calibrated threshold for the shipped pipeline (hybrid + rerank): -4.26** (placeholder in force when this ran: -3.0).

| Threshold | Refused correctly | Answerable questions refused | Unanswerable answered | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| -3.00 (placeholder) | 24 | 16 | 0 | 0.60 | 1.00 | 0.750 | 0.833 |
| -4.26 (calibrated) | 24 | 8 | 0 | 0.75 | 1.00 | 0.857 | 0.917 |

Leave-one-document-out thresholds for the reranker range from -5.89 to -4.26.


## End to end (real Groq answers)

| Mode | Answered | Answer accuracy | Faithfulness | Hallucination (out-of-sample) | Hallucination (in-sample) | Answerable refused (in-sample) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 only | 49/96 | 66.7% | 1.000 | 23.3% | 0.0% | 31.9% |
| Dense only (e5) | 56/96 | 76.4% | 1.000 | 20.6% | 1.8% | 22.2% |
| Hybrid (RRF) | 55/96 | 75.0% | 1.000 | 24.6% | 3.6% | 23.6% |
| Hybrid + rerank | 62/96 | 84.7% | 0.982 | 10.3% | 1.6% | 13.9% |

- **Answer accuracy:** answerable questions whose answer contains the gold key facts (all answerable questions in the denominator, so a refusal counts against it).
- **Faithfulness:** numeric grounding, the fraction of numbers in the generated answer that also appear in the passages the LLM was given (mean over answers containing numbers). Deterministic and language-independent; it cannot catch a wrong claim that contains no number.
- **Hallucination:** an answer produced without a valid supporting passage (unanswerable question answered, or the gold region not among the passages given to the LLM), as a share of answers produced. *Out-of-sample* uses thresholds calibrated on the other documents and ignores the LLM declining to answer (an upper bound); *in-sample* uses the thresholds above, fit on these same questions, and includes the LLM declining.

## Hybrid fusion weight (retrieval only)

| Dense weight alpha | Recall@1 | Recall@5 | MRR |
|---|---:|---:|---:|
| 0.0 | 69.4% | 93.1% | 0.790 |
| 0.25 | 76.4% | 93.1% | 0.830 |
| 0.5 | 79.2% | 93.1% | 0.841 |
| 0.75 | 77.8% | 93.1% | 0.834 |
| 1.0 | 77.8% | 94.4% | 0.842 |

_alpha = 0 weights only BM25 ranks, but dense-only candidates still fill the list, so it is not pure BM25; alpha = 1 reproduces the dense order._

## What the numbers say

1. **Hybrid + rerank has the best retrieval:** recall@5 98.6% versus 84.7% for BM25 (+13.9 points), 94.4% dense-only (+4.2) and 93.1% hybrid (+5.6); the right passage is ranked first 87.5% of the time (dense 77.8%, hybrid 79.2%, BM25 66.7%).
2. **Unexpected: hybrid fusion did not beat dense-only.** Recall@5 93.1% vs 94.4%, MRR 0.841 vs 0.842; it only ranks the right chunk first more often (79.2% vs 77.8%). Adding BM25 to a multilingual embedding model bought nothing measurable on this set; see the alpha sweep.
3. **BM25 is weak exactly where the query script differs from the document:** Hinglish recall@5 75.0% vs Hindi 95.8%. The Roman-script words in a Hinglish question rarely match Devanagari text, so the Devanagari-normalized query only helps for the words in the Hinglish lexicon.
4. **Only the reranker's score is a usable refusal signal.** For Dense only (e5) and Hybrid (RRF), the median top score of answerable questions (0.854, 0.016) is not above the highest top score of an unanswerable one (0.856, 0.016): cosine similarity and RRF scores cannot tell "relevant" from "on topic but not answered". The reranker's logits separate them (answerable median 0.72 vs unanswerable max -4.30); BM25 finds no match at all for 11 of 24 unanswerable questions but its near-miss scores overlap the answerable range.
5. **Threshold:** the calibrated reranker threshold -4.26 raises refusal F1 from 0.750 to 0.857 and accuracy from 0.833 to 0.917 (it answers 8 more answerable questions, with no unanswerable question answered at either value). It sits on a knife edge: the highest-scoring unanswerable question is only 0.04 below it, and cross-validated by document the reranker refuses 83.3% of unanswerable questions (F1 0.769), not 100.0%.
6. **Faithfulness is high everywhere (0.98–1.00) so it does not separate the modes:** given a passage, the generator copies its numbers. The errors are upstream, in what was retrieved and in OCR.
7. **Where the shipped pipeline still fails:** 10 answerable questions refused (by document: library 4, hostel_rules 3, scholarship 1, convocation 1, academic_calendar 1; by language: hinglish 7, hi 2, en 1), 1 answered with a missing or wrong key fact, 2 answers containing a number that is not in the retrieved text, and 1 flagged as answered without a supporting passage. The refusals are mostly Hinglish phrasing and table rows whose column headers were lost in layout (low reranker scores); the ungrounded numbers come from an OCR misread ("₹2.5 lakh" read as "22 5") that the generator then "repaired" wrongly.

## Caveats (read before quoting any number)

- **Synthetic documents.** Clean, deterministic renders with mild scan degradation, not real photographs; 10–17 chunks per page. Real scans will be harder, and with so few chunks per document recall@5 is easier than on a large corpus.
- **96 questions are not 96 independent samples:** 24 facts and 8 unanswerable asks, each repeated in three languages. Differences of a few points are within noise; the ordering of the reranker over the rest is not.
- **The calibration is in-sample.** Thresholds are fit on the same questions they are scored on (the out-of-sample columns correct for this); a new document set should be re-calibrated.
- **The labels were corrected after a first look at the results.** The first run used one gold region per fact and answer keys that were too strict; inspecting failures showed correct answers scored wrong (a bilingual notice states each fact twice; two questions asked "when" but required the time too). Both were label bugs, fixed for every mode alike, and they changed the numbers noticeably (reranker recall@5 was 0.931 before the correction and 0.986 after). It is still a form of tuning on the test set, so treat the absolute numbers as optimistic.
- **A pipeline bug found by this evaluation was fixed before the final run:** the first row of a table was always treated as a header, so when the real header was swallowed by the paragraph above, the first data row lost its chunk. Header rows are now required to contain no digits.
- **Faithfulness is numeric only.** An LLM judge was not used: it would be the same model family as the generator, cost several hundred more rate-limited calls, and drift between runs.
- **Hallucination ignores partial credit:** an answer is "supported" if any passage given to the LLM overlaps a gold region, even if the model then misreads it.

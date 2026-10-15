# Drishti — evaluation summary

_Rendered by `python -m eval.summarize` from `eval/results/results.json`; do not edit by hand._

## Setup

- **Documents:** 11 synthetic scanned documents in two families, rendered with PyMuPDF, degraded to look scanned, and processed by the **real pipeline** (EasyOCR on GPU → NLP cleanup → layout-aware chunking → multilingual-e5 + BM25). **8 notices** (fee notice, exam timetable, a Hindi-only scholarship circular, hostel rules, library rules, convocation notice, bus service, academic calendar): short structured blocks and tables. **3 dense-prose documents** (a 2-page offer letter with a letterhead, an attendance-and-leave circular, a Hindi-only office order): long full-sentence paragraphs, no tables. Chunks per document: 8–19.
- **Questions:** 171 = 129 answerable + 42 unanswerable (25%: 27 near-miss, 15 off-topic). 57 English / 57 Hindi / 57 Hinglish. Each of the 43 facts and 14 unanswerable asks is written in all three languages (96 notice questions, 75 prose questions).
- **Gold:** the rectangle(s) where the fact is rendered on the page (known from the generator, independent of OCR). A retrieved chunk hits when it is on the page, overlaps horizontally, and covers at least 50% of the shorter box's height. Bilingual notices state a fact twice, so a hit on either region counts.
- **Models:** embeddings `intfloat/multilingual-e5-small`, reranker `BAAI/bge-reranker-v2-m3`, generator `openai/gpt-oss-120b` (Groq, temperature 0), RRF alpha 0.5, k = 5, rerank candidates 10.

## Retrieval (answerable questions, k = 5)

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---:|---:|---:|---:|
| BM25 only | 58.1% | 70.5% | 72.1% | 0.643 |
| Dense only (e5) | 81.4% | 94.6% | 96.9% | 0.880 |
| Hybrid (RRF) | 81.4% | 93.8% | 96.1% | 0.878 |
| Hybrid + rerank | 89.9% | 97.7% | 98.4% | 0.934 |

Recall@5 by question language:

| Mode | English | Hindi | Hinglish |
|---|---:|---:|---:|
| BM25 only | 76.7% | 67.4% | 72.1% |
| Dense only (e5) | 95.3% | 100.0% | 95.3% |
| Hybrid (RRF) | 95.3% | 100.0% | 93.0% |
| Hybrid + rerank | 97.7% | 100.0% | 97.7% |

## By document family (each mode at its own calibrated refusal threshold)

| Family | Mode | Recall@1 | Recall@5 | MRR | Answer accuracy | Answerable refused | Unanswerable answered | Hallucination (in-sample) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| notice | BM25 only | 68.1% | 86.1% | 0.764 | 68.1% | 13/72 | 7/24 | 0.0% |
| notice | Dense only (e5) | 80.6% | 97.2% | 0.874 | 81.9% | 7/72 | 5/24 | 3.4% |
| notice | Hybrid (RRF) | 83.3% | 95.8% | 0.880 | 75.0% | 12/72 | 10/24 | 0.0% |
| notice | Hybrid + rerank | 88.9% | 98.6% | 0.931 | 84.7% | 9/72 | 0/24 | 1.6% |
| prose | BM25 only | 45.6% | 54.4% | 0.489 | 45.6% | 29/57 | 0/18 | 0.0% |
| prose | Dense only (e5) | 82.5% | 96.5% | 0.887 | 68.4% | 16/57 | 5/18 | 0.0% |
| prose | Hybrid (RRF) | 78.9% | 96.5% | 0.874 | 47.4% | 29/57 | 8/18 | 0.0% |
| prose | Hybrid + rerank | 91.2% | 98.2% | 0.939 | 89.5% | 5/57 | 0/18 | 0.0% |

_Recall here is box-based. For the prose family it is a much stricter test than it used to be: see "Phase 7" below._


## Refusal (each mode refuses when its top score is below a threshold calibrated for that mode)

| Mode | Threshold | Precision | Recall | F1 | Accuracy | F1 (leave-one-doc-out) | Acc. (leave-one-doc-out) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 1.93 | 0.45 | 0.83 | 0.588 | 0.713 | 0.569 | 0.708 |
| Dense only (e5) | 0.8193 | 0.58 | 0.76 | 0.660 | 0.807 | 0.632 | 0.795 |
| Hybrid (RRF) | 0.0162 | 0.37 | 0.57 | 0.449 | 0.655 | 0.396 | 0.626 |
| Hybrid + rerank | -4.26 | 0.75 | 1.00 | 0.857 | 0.918 | 0.809 | 0.895 |

_Positive class = should refuse (unanswerable). Precision = of the refusals, how many were right; recall = of the unanswerable questions, how many were refused._

**The calibrated optimum is -4.26, but -3.5 is what ships.** -4.26 maximizes refusal F1 on this set, and it was deliberately not deployed:

- **The margin is razor-thin.** The highest-scoring unanswerable question scores -4.30, only 0.04 below -4.26. At -3.5 the margin is 0.80. A new near-miss question scoring a little higher would be answered at -4.26 and refused at -3.5.
- **Out of sample the optimum is weaker than it looks.** Calibrating on the other documents and testing on the held-out one, the reranker refuses 90.5% of unanswerable questions (accuracy 0.895, F1 0.809) against 100.0% in-sample; the leave-one-document-out thresholds range from -5.03 to -4.26.
- **The price is coverage, not safety.** -3.5 still refuses 42 of 42 unanswerable questions, but refuses 8 more answerable ones than -4.26 does (22 vs 14 of 129); refusal F1 is 0.792 vs 0.857.
- **No figure here is cross-validated at the deployed value.** -3.5 is a fixed operating point chosen for a safety margin, not a fitted one; its protection is the margin above, not a cross-validation score.

| Reranker threshold | Unanswerable refused (of 42) | Answerable refused (of 129) | Unanswerable answered | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| -3.00 (old placeholder) | 42 | 25 | 0 | 0.63 | 1.00 | 0.771 | 0.854 |
| -3.5 (deployed) | 42 | 22 | 0 | 0.66 | 1.00 | 0.792 | 0.871 |
| -4.26 (measured optimum, not deployed) | 42 | 14 | 0 | 0.75 | 1.00 | 0.857 | 0.918 |

_The end-to-end and landing-page figures below use each mode's own calibrated threshold (hallucination: cross-validated by document), not the deployed one; the deployed threshold was not re-run through the LLM._

Leave-one-document-out thresholds for the reranker range from -5.03 to -4.26.


## End to end (real Groq answers)

| Mode | Answered | Answer accuracy | Faithfulness | Hallucination (out-of-sample) | Hallucination (in-sample) | Answerable refused (in-sample) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 only | 76/171 | 58.1% | 0.984 | 19.6% | 0.0% | 41.1% |
| Dense only (e5) | 100/171 | 76.0% | 0.973 | 16.9% | 2.0% | 22.5% |
| Hybrid (RRF) | 82/171 | 62.8% | 0.985 | 23.4% | 0.0% | 36.4% |
| Hybrid + rerank | 113/171 | 86.8% | 0.982 | 5.9% | 0.9% | 12.4% |

- **Answer accuracy:** answerable questions whose answer contains the gold key facts (all answerable questions in the denominator, so a refusal counts against it).
- **Faithfulness:** numeric grounding, the fraction of numbers in the generated answer that also appear in the passages the LLM was given (mean over answers containing numbers). Deterministic and language-independent; it cannot catch a wrong claim that contains no number.
- **Hallucination:** an answer produced without a valid supporting passage (unanswerable question answered, or the gold region not among the passages given to the LLM), as a share of answers produced. *Out-of-sample* uses thresholds calibrated on the other documents and ignores the LLM declining to answer (an upper bound); *in-sample* uses the thresholds above, fit on these same questions, and includes the LLM declining.

## Hybrid fusion weight (retrieval only)

| Dense weight alpha | Recall@1 | Recall@5 | MRR |
|---|---:|---:|---:|
| 0.0 | 76.7% | 96.1% | 0.848 |
| 0.25 | 80.6% | 96.1% | 0.871 |
| 0.5 | 81.4% | 96.1% | 0.878 |
| 0.75 | 81.4% | 96.1% | 0.878 |
| 1.0 | 81.4% | 96.9% | 0.880 |

_alpha = 0 weights only BM25 ranks, but dense-only candidates still fill the list, so it is not pure BM25; alpha = 1 reproduces the dense order._

## Phase 7: dense-paragraph documents, before and after

**The failure.** On a real multi-page offer letter, "joining date kab hai?" and "company name?" were refused even though the answer was retrieved. **Root cause (measured, not guessed):** the layout step fused whole pages of prose into one region. Inside a paragraph, OCR line boxes are about 0 px apart (-12 to +4); between paragraphs the gap is about 25 px. The old paragraph-break limit was 1.0 x the median line-box height (about 42 px at 200 dpi), so no paragraph break was ever detected. The chunker then cut each fused region by length: the offer letter's two pages became 6 regions (one of 1,580 characters), a fact like the candidate's name or the joining date sat in a 530-680 character chunk among unrelated sentences, and every chunk carried the box of half the page (a coarse citation). The letterhead itself *was* classified as a heading; that suspicion was wrong.

**The fix** (layout only): a paragraph break is now a gap clearly above the page's own within-paragraph line gap (never more lenient than before; falls back to the old limit on pages with too few lines), so a letter's paragraphs become separate regions. The reranker threshold and standards were not touched.

What layout and chunking produced (before → after):

| Document | Regions | Chunks | Median chunk chars | Longest chunk chars |
|---|---:|---:|---:|---:|
| attendance_circular | 4 → 13 | 5 → 12 | 227 → 78 | 694 → 374 |
| offer_letter | 6 → 21 | 8 → 19 | 511 → 102 | 680 → 426 |
| parking_order | 4 → 9 | 4 → 8 | 446 → 183 | 468 → 257 |


Same 171 questions, same gold labels, same protocol, run on the old behaviour and the new (each at its own calibrated thresholds). Hybrid + rerank:

| Family | Metric | Before | After |
|---|---:|---:|---:|
| notice | Answer accuracy | 84.7% | 84.7% |
| notice | Answerable questions refused | 7 | 9 |
| notice | Unanswerable answered | 1 | 0 |
| notice | Hallucination (in-sample) | 1.6% | 1.6% |
| notice | Refusal F1 | 0.852 | 0.842 |
| notice | Recall@1 (box) | 87.5% | 88.9% |
| notice | MRR (box) | 0.924 | 0.931 |
| prose | Answer accuracy | 63.2% | 89.5% |
| prose | Answerable questions refused | 5 | 5 |
| prose | Unanswerable answered | 3 | 0 |
| prose | Hallucination (in-sample) | 0.0% | 0.0% |
| prose | Refusal F1 | 0.789 | 0.878 |
| prose | Recall@1 (box) | 100.0% | 91.2% |
| prose | MRR (box) | 1.000 | 0.939 |

**The original notice family held steady:** hybrid + rerank answer accuracy 84.7% → 84.7%, recall@5 98.6% → 98.6%, MRR 0.924 → 0.931.

_Box-based recall is NOT comparable before and after for the prose family. Before, the page body was one giant box that overlapped every gold paragraph, so recall was trivially 100% (and with 4-8 chunks per document, top-5 covered nearly everything). Tight boxes make the same metric honest and much stricter. Answer accuracy, refusals and hallucination are the like-for-like comparison._


Retrieval-only ablation on the real pipeline (identical labels; hybrid + rerank; refusal figures at the deployed threshold -3.5). "Text recall" asks whether the retrieved chunk's text contains the answer's key facts, independent of box size; it is also lowered by OCR errors in the numbers themselves, so it is an upper-bound-ish check on retrieval, not a clean score.

| Variant | Family | Box recall@1 | Text recall@1 | Text recall@5 | Answerable refused @-3.5 | Unanswerable answered @-3.5 |
|---|---:|---:|---:|---:|---:|---:|
| old layout | notice | 87.5% | 86.1% | 95.8% | 13/72 | 0/24 |
| old layout | prose | 98.2% | 64.9% | 68.4% | 10/57 | 2/18 |
| adaptive paragraph breaks | notice | 88.9% | 87.5% | 95.8% | 14/72 | 0/24 |
| adaptive paragraph breaks | prose | 91.2% | 59.6% | 66.7% | 8/57 | 0/18 |
| + short-line blocks merged | notice | 88.9% | 87.5% | 95.8% | 13/72 | 0/24 |
| + short-line blocks merged | prose | 91.2% | 59.6% | 68.4% | 8/57 | 0/18 |

**Ideas that were built, measured and removed.** (1) Overlapping 2- and 3-sentence windows with line-accurate boxes: chunk counts were identical to the layout-only variant (attendance_circular 12, offer_letter 19, parking_order 8 chunks) because after the layout fix paragraphs are 230-430 characters with 2-3 sentences and EasyOCR often drops sentence punctuation, so there was nothing to window. (2) Merging a letter's short header lines (Date / Ref / To / Subject / Dear) into one chunk: it did not change the target question's score ("candidate name?" stays near -7), so it was not kept.

## Phase 8: number misreads

**The failure.** Answers quoted wrong numbers ("₹150" as 2150, "₹500" as ₹3500, "₹8,40,000" as "8 40;000"). The numeric-grounding metric cannot catch it, because the wrong number really is in the retrieved text.

**Root cause (read off the raw EasyOCR output, character by character).** The hi+en recognizer's output alphabet has 187 characters and the rupee sign is not one of them, so it substitutes the nearest glyph: the Devanagari letter र (usually, which the cleaner already repaired), or the digits २ / ३, or "=" (which it did not and read as part of the number). Three further confusions turned up in the same lines: Latin digits inside Devanagari context come back as Devanagari digits (harmless once normalised); lakh and thousands commas come back as a space, a semicolon or nothing ("8,40,000" -> "8 ४०;०००"); and a capital O stands in for zero ("35O0"). Confidence does not flag it: the wrong lines scored 0.31-0.71 and so did the right ones. Re-reading a 2x or 3x zoomed crop with the same model does not help ("=150", "=1.50"): the glyph is not in the model, so that option was tried and dropped. The English-only recognizer reads the same line with Latin digits and commas and usually renders the rupee sign as "<" (sometimes as 7 or 8), but its words are garbage on Devanagari text.

**The fix (CV/OCR layer only).** Digit-bearing lines are re-read once by the English-only recognizer, and its numbers (never its words) replace the primary reading's numbers only where the two readings differ by one of the known confusions above (backend/app/cv/numeric.py). Anything else is left exactly as read. Retrieval, reranking and the refusal threshold are unchanged.

OCR-level numeric accuracy (the exact number is present in the chunk(s) on the answer's gold box; real pipeline, 3 repeats per variant, no LLM involved):

| Numbers | Facts | Primary reading only | + number reading |
|---|---:|---:|---:|
| All numeric facts | 34 | 79.4% | 94.1% |
| Money amounts | 13 | 61.5% | 100.0% |
| Other numbers (dates, counts, times) | 21 | 90.5% | 90.5% |
| Notice family | 22 | 95.5% | 95.5% |
| Prose family | 12 | 50.0% | 91.7% |

End to end (hybrid + rerank, real Groq answers, same 171 questions; questions whose answer is a number):

| Questions | n | Correct before | Wrong number quoted before | Correct after | Wrong number quoted after |
|---|---:|---:|---:|---:|---:|
| All numeric answers | 102 | 73.5% | 17 | 87.3% | 1 |
| Money amounts | 39 | 53.8% | 16 | 92.3% | 0 |
| Notice family | 66 | 84.8% | 1 | 83.3% | 0 |
| Prose family | 36 | 52.8% | 16 | 94.4% | 1 |

_"Wrong number quoted" = answered, but the numeric key is absent from the answer._

Not fixed, and why: a time whose colon one reader lost and the other read as a digit ("7:30" -> 730 / 7330) is not explained by any known confusion, so it is left as read; a lone-digit table cell the detector never boxes stays missing (the library fact "4 books"); and when both readers turn the rupee sign into a digit the pair cannot be told from a real number. The fixes were derived from these synthetic documents, so the accuracy above is optimistic for other fonts and scans.

Side effect to be aware of: the F1-optimal threshold moved from -4.61 to -4.26 (the worst unanswerable score is still -4.30) because the prose answerables now score differently; the notice questions q024, q027 and q035 changed outcome only because the optimum moved (their scores are identical). The deployed -3.5 was not touched.

### Held-out real documents, through the running server

Three real images provided after the synthetic work was finished. Nothing (threshold, chunking, retrieval) was tuned on them. **None of the three is a true phone-camera photo with skew, shadow or glare:** one is an AI-generated infographic, one a clean scan of a printed Hindi letter, one a screenshot of a rendered English document sent over WhatsApp. They are real and unseen, but they do not answer the camera-photo question.

| Doc | What it is | OCR vs hand transcript | Regions | Answerable | Unanswerable |
|---|---:|---:|---:|---:|---:|
| photo_a | AI-generated English infographic (dense diagram, icons, small text) | word recall 92.2% | 36 (3 heading, 3 paragraph, 30 table_row) | 5/6 correct, 0 refused, 1 wrong | 3/3 refused |
| photo_b | Hindi certificate letter on printed letterhead (logo, stamp, handwritten signature) | word recall 100.0%, char accuracy 79.8% | 12 (8 heading, 4 paragraph) | 3/6 correct, 2 refused, 1 wrong | 2/3 refused |
| photo_c | English assessment brief, dense justified prose, WhatsApp-compressed screenshot with a grey status bar | word recall 95.9%, char accuracy 92.0% | 8 (1 heading, 7 paragraph) | 6/6 correct, 0 refused, 0 wrong | 3/3 refused |

Overall: 14/18 answerable questions correct (77.8%); 8/9 unanswerable refused. Synthetic hybrid + rerank for comparison: answer accuracy 86.8%, in-sample hallucination 0.9%. With 27 questions, one document of each kind and the threshold sitting inside the noise, the gap is a limitation to document, not a number to tune to.

What went wrong, from the stored OCR text and the answers:

- **A stylised letterhead and a curved rubber stamp are not read.** The big decorated gaushala name came out as "बाबा कना@्या गौशाल्या" and the circular stamp as "Reg8xo"; "What is the registration number?" retrieved the stamp and the model quoted the garbage ("Reg8xo") although "Reg. No 7589" was read correctly elsewhere on the page. "gaushala ka naam kya hai?" scored -3.86, just under the -3.5 threshold, and was refused although the name is read correctly in the body text.
- **One unanswerable question was answered.** "गौशाला में कुल कितनी गायें हैं?" (how many cows in total) scored 0.51 against the paragraph about 60 cows with reflective strips and the model answered "60 गायें हैं". That is a plausible near-miss; a threshold cannot catch it (the passage is on topic), only a check that the answer matches the question's meaning could. The date question ("दिनांक ......" is blank) was refused correctly, but with a score of -3.44, 0.06 from the threshold.
- **The diagram is read as 30 wide table rows**, so the answer boxes are full-width bands (coarse citations), and one filename ("healing_history.json") loses its underscore and dot in OCR, so the model answered "a JSON file". Its char-accuracy figure is not reported: the reading order interleaves columns, which makes a character comparison meaningless (word recall is).
- **Dense English prose held up** (6/6 and 3/3 refusals), which is the document type Phase 7 fixed.

### Phase 8b: real phone-camera photos

Three genuine phone photos (3000-4000 px, perspective skew, shadows, other objects in frame), run through the live server with nothing tuned. Personal details (e-mail, phone, roll number) are masked in the stored results and the OCR text is not kept.

| Doc | What it is | OCR vs hand transcript | Regions | Answerable | Unanswerable |
|---|---:|---:|---:|---:|---:|
| phone_lab | Phone photo (3024x4032, skewed, on a wooden desk) | word recall 96.5%, char accuracy 66.3% | 26 (19 paragraph, 3 heading, 4 table_row) | 0/6 correct, 3 refused, 3 wrong | 3/3 refused |
| phone_vakalatnama | Phone photo (3120x4160, perspective skew, other papers in frame) | word recall 92.8%, char accuracy 33.5% | 16 (6 heading, 10 paragraph) | 4/6 correct, 1 refused, 1 wrong | 3/3 refused |
| phone_whiteboard | Phone photo (3024x4032) of a whiteboard | word recall 33.3%, char accuracy 33.1% | 2 (2 paragraph) | 0/4 correct, 4 refused, 0 wrong | 3/3 refused |

Overall: 4/16 answerable correct (25.0%), 4 answered with garbled text, 8 refused; 9/9 unanswerable refused. Character accuracy is a best-window comparison and is depressed by scrambled reading order; word recall is the fairer figure.

What happened, from the stored regions and answers (diagnosis only; nothing was fixed or retuned):

- **Printed text survives a phone photo; its reading order does not.** Word recall is 96.5% (lab sheet) and 92.8% (Vakalatnama), but where lines are tightly spaced and sloped the words interleave: the lab sheet's first experiment came out as "To measure the water level in Differential Transformer a tank using a Linear Variable", and the Vakalatnama's body text is a jumble of fragments from adjacent lines. The pipeline has no deskew or baseline-slope handling, and handwritten boxes taller than the printed ones (54-60 px against 26-39 px) straddle table rows. Text from neighbouring sheets at the photo's edge also became regions.
- **Handwriting is not read, and garbled OCR is sometimes quoted as an answer.** The lab sheet's name, roll number, group and dates came out as junk; the three questions on them were *answered* with that junk (scores -1.51, -1.29, -0.60, all above the -3.5 threshold) and cited the right region, so they are wrong answers with correct citations. Dated questions ("experiment on 23/1/26", "LVDT date") were refused.
- **Printed fields on the Vakalatnama mostly work:** enrolment number, chamber number, phone and court were answered correctly. The e-mail address was misread (a 2 read as z, 00 as oo, the dot as a space), and "Who is the advocate?" was refused (-5.66) because the name sits in one fused region with the address.
- **The whiteboard (pure cursive handwriting, a person in frame) fails gracefully.** OCR produced two regions of garbage (word recall 33%); all four answerable and all three unanswerable questions were refused, none answered from it. Handwriting is outside what this system does.
- **Refusal held, narrowly in one case:** 9/9 unanswerable questions were refused, but "What fee has been agreed with the lawyer?" scored -3.15, above the threshold, and was refused only by the LLM itself.
- **Gap against the synthetic numbers:** 25% answerable accuracy here against 86.8% on the synthetic set and 77.8% on the earlier clean real documents. Three documents is far too few to tune on; the reading-order and handwriting findings are the actionable part, and they are limitations of this version.


## Phase 10: confident wrong answers on skewed or garbled OCR

**The failure (Phase 8b).** On skewed phone photos the OCR text was reordered or garbled, and because the reranker scores topical relevance, not legibility, the junk still scored above the refusal threshold and was quoted with a correct citation. Two independent defences were added; neither touches retrieval, the reranker or the -3.5 threshold.

### 1. In-plane deskew (backend/app/cv/deskew.py)

Rotation only: the page is binarised with a local threshold and rotated through a grid of angles, and the angle at which the row sums are sharpest is the text-line angle. It is applied only when the tilt is at least 0.75 degrees and the rotated page is clearly sharper, so flat scans are never touched. Perspective (keystone) is not corrected.

Pages whose only defect is a known tilt (the ten single-page evaluation documents, rotated; reading order against the text the generator drew):

| Tilt | Adjacent-pair recall (off -> on) | Word-order LCS (off -> on) | Word recall (off -> on) | Mean correction applied |
|---|---:|---:|---:|---:|
| 0 (control) | 0.963 -> 0.963 | 0.980 -> 0.980 | 0.989 -> 0.989 | +0.00 |
| -6 degrees | 0.697 -> 0.959 | 0.550 -> 0.977 | 0.986 -> 0.987 | +6.04 |
| -3 degrees | 0.879 -> 0.962 | 0.776 -> 0.977 | 0.986 -> 0.988 | +3.03 |
| +3 degrees | 0.899 -> 0.960 | 0.810 -> 0.977 | 0.988 -> 0.987 | -2.97 |
| +6 degrees | 0.745 -> 0.959 | 0.567 -> 0.976 | 0.988 -> 0.988 | -5.97 |

On pure in-plane tilt it restores reading order completely (LCS 0.55 -> 0.98 at 6 degrees) and leaves an untilted page byte-for-byte alone. On the real photographs, where tilt is mixed with perspective and handwriting, the result is mixed:

| Photo | Angle found | Pair recall | LCS | Word recall | Regions |
|---|---:|---:|---:|---:|---:|
| phone_lab | +0.00 | 0.841 -> 0.841 | 0.827 -> 0.827 | 0.990 -> 0.990 | 26 -> 26 |
| phone_vakalatnama | -4.70 | 0.598 -> 0.634 | 0.602 -> 0.735 | 0.928 -> 0.867 | 16 -> 20 |
| phone_whiteboard | +0.00 | 0.000 -> 0.000 | 0.037 -> 0.037 | 0.333 -> 0.333 | 2 -> 2 |

The three clean real documents (letter scan, screenshot, infographic) had no measurable tilt and were not touched.

### 2. OCR-quality gate on the top passage (backend/app/rag/quality.py)

A question is refused, with no LLM call, when the top retrieved passage has an OCR confidence below 0.30 or a garble ratio of at least 0.20 (share of tokens that mix Devanagari with Latin letters, Latin letters with Devanagari digits, bury a single digit in a word, or contain stray symbols; a lone logo-mark glyph such as "$" and e-mail addresses are exempt). Route: refused_low_ocr_quality.

**What the evidence says about the signals (this is why the confidence limit is so low):**

- EasyOCR confidence is a weak legibility signal. Over answered questions its AUC for separating correct from wrong is only 0.60 pooled (0.90 on the single synthetic wrong answer), because the OCR is as confident about junk as about text: the garbled lab-sheet roll number and group chunk has a confidence of 0.65 and a garble ratio of 0.09, while the legible passages' median is 0.60.
- A first limit of 0.40, fitted to the original 112 correct answers (lowest 0.41), would have refused 6 of 96 legible training positives ("In case of fire use the exit near Room 204...", rerank score +4.96): lines with digits and the rupee sign read at 0.32-0.36. Over all 261 answer-bearing passages in the training, validation and evaluation documents the lowest legible confidence is 0.32, so the limit was set at 0.30.
- Cost of the gate as shipped: 0 of 112 correctly answered synthetic questions, 0 of 96 training positives and 0 correct real-document answers would be refused.
- Benefit: it catches 2 of the 6 wrong or hallucinated answers the Phase 8b configuration produced (phone_lab: What is the name of the student?; photo_b: What is the registration number of the gaushala?: the circular stamp read as "Reg8xo" (confidence 0.22, garble ratio 0.25) and the handwritten name read as "Snb2nimm S6^/" (garble ratio 0.33)). It cannot catch the others: the roll number and group (junk that is 1 token in 11 of a longer chunk) and a misread e-mail look like normal text to both measures.

### 3. The Phase 8b real-document evaluation, re-run (same photos, same questions, live server)

| Document | Phase 8b behaviour | + deskew | + deskew + quality gate |
|---|---:|---:|---:|
| photo_a | 5/6 correct, 1 bad, 3/3 refused | 5/6 correct, 1 bad, 3/3 refused | 5/6 correct, 1 bad, 3/3 refused |
| photo_b | 3/6 correct, 1 bad, 3/3 refused | 3/6 correct, 2 bad, 2/3 refused | 3/6 correct, 1 bad, 2/3 refused |
| photo_c | 6/6 correct, 0 bad, 3/3 refused | 6/6 correct, 0 bad, 3/3 refused | 6/6 correct, 0 bad, 3/3 refused |
| phone_lab | 0/6 correct, 3 bad, 3/3 refused | 0/6 correct, 3 bad, 3/3 refused | 0/6 correct, 2 bad, 3/3 refused |
| phone_vakalatnama | 4/6 correct, 1 bad, 3/3 refused | 1/6 correct, 0 bad, 3/3 refused | 1/6 correct, 0 bad, 3/3 refused |
| phone_whiteboard | 0/4 correct, 0 bad, 3/3 refused | 0/4 correct, 0 bad, 3/3 refused | 0/4 correct, 0 bad, 3/3 refused |

Totals over the six real documents: correct 18/34 -> 15/34; wrong or hallucinated answers 6 -> 4; unanswerable refused 18/18 -> 17/18. ("Bad" counts answers that are wrong plus unanswerable questions that were answered.)

**Honest reading.**

- **The lab sheet's garbled answers are only partly gone.** Its tilt is 0.6 degrees, below the 0.75 degree floor, so deskew leaves it alone: its wrong answers come from handwritten fields, not rotation. The quality gate now refuses the name question cleanly (it was answered with "Snb2nimm S6^/ 702"), but the roll number and the group are still answered with junk ("2 3c9750?", "classAtG mm..."), because the junk sits in a longer chunk and the OCR is as confident about it (0.65) as about real text. It is a handwriting limit, not a rotation one.
- **Deskew helped the Vakalatnama's body text but cost its header answers.** The boilerplate paragraphs become readable and the order-sensitive LCS rises from 0.60 to 0.74, but the re-OCR of the rotated page dropped the "Enrol No." line and merged the contact lines differently, and 3 of the 4 previously correct answers became refusals (4/6 -> 1/6). On a single photo with perspective this is a net loss; deskew is on by default because it is a clear win for in-plane tilt (scanner and flat PDF scans) and a no-op on flat pages, and it can be turned off with DESKEW_ENABLED=false. More tilted real photographs are needed before trusting it on camera shots.
- **One unanswerable question flips between runs for a reason unrelated to this phase.** "How many cows in total?" (photo_b) is refused in the baseline run and answered in the other two, although that page is untouched by deskew (no tilt found, identical regions): its passage scores 0.51, above the threshold, so the outcome rests on the LLM's own judgement, which is not deterministic. It was also answered in the original Phase 8b run. Treat the 18/18 -> 17/18 above as that noise, not as an effect of the changes.\n- **The gate is a narrow safety net, not a fix.** It stops two of the six bad answers and costs nothing measurable; it does not make the system safe on handwriting.
- **Tested and not adopted: telling the LLM to refuse noisy text.** Adding a rule to the prompt ("if the text that would answer the question is OCR noise, reply not found") turned one hallucinated answer and one wrong lab answer into refusals and broke none of the 14 correct real-document answers, but it also turned one refusal into a wrong answer (net 6 bad outcomes -> 5) on 52 questions. It changes the prompt for every document, so adopting it means re-running the whole evaluation; it is left as a candidate.

## Phase 10 part B: the reranker fine-tuning dataset (assembled, not trained on)

Twenty-one new synthetic documents (16 train, 5 validation; split by document, so no document, fact or exact question crosses a split) plus two held-out test sets: the original eleven evaluation documents (with a terse form of each fact added) and the six real documents (kept local: they contain personal data). Pairs are made with the real pipeline; a positive is a chunk on the answer's box that contains the answer, a negative is a wrong chunk the current reranker ranks highest, or the top chunks for a question the document does not answer. In train and validation, shortened keyword-style variants of every question were generated and kept only if the current reranker scores them near the refusal threshold (-5 to -2), and negatives it already scores below -9 were pruned.

| Split | Docs | Distinct facts | Queries | Pairs | Positive / negative | Near threshold (-5..-2) | Letterhead/stamp-noise chunks | Current reranker AUC | Positives below -3.5 / negatives above |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 16 | 73 | 530 | 1195 | 341 / 854 | 210 (17.6%) | 89 | 0.825 | 109 / 85 |
| Validation | 5 | 23 | 160 | 356 | 104 / 252 | 55 (15.4%) | 27 | 0.837 | 33 / 12 |
| Held-out test (original 11 docs) | 11 | 41 | 182 | 710 | 164 / 546 | 115 (16.2%) | 4 | 0.935 | 31 / 53 |
| Real test (6 real docs) | 6 | 23 | 41 | 151 | 31 / 120 | 20 (13.2%) | 8 | 0.782 | 14 / 8 |

Train pairs by kind: {'positive': 341, 'hard_negative': 532, 'unanswerable_neg': 321, 'near_threshold_neg': 1}; by query form: {'en': 263, 'hi': 235, 'hinglish': 216, 'terse': 263, 'kw_en': 127, 'short_hinglish': 47, 'short_hi': 44}. Near-threshold share before this phase: about 5% of train. The current reranker already fails the new documents more than the old ones (AUC 0.825 on train against 0.935 on the original eleven), so there is headroom.

Caveats: all training documents are synthetic and render with the same fonts and scan degradation as the test documents, so a gain on the held-out test is not evidence of a gain on photographs (the real test set exists for that); a few facts are skipped because the OCR lost their answer text; and the mined shortened queries were selected by the model being trained, so they over-represent its weak spots by design.


## What the numbers say

1. **Hybrid + rerank has the best retrieval:** recall@5 98.4% versus 72.1% for BM25 (+26.4 points), 96.9% dense-only (+1.6) and 96.1% hybrid (+2.3); the right passage is ranked first 89.9% of the time (dense 81.4%, hybrid 81.4%, BM25 58.1%).
2. **Unexpected: hybrid fusion did not beat dense-only.** Recall@5 96.1% vs 96.9%, MRR 0.878 vs 0.880. Adding BM25 to a multilingual embedding model bought nothing measurable on this set; see the alpha sweep.
3. **BM25 is weak exactly where the query script differs from the document:** Hinglish recall@5 72.1% vs Hindi 67.4%. The Roman-script words in a Hinglish question rarely match Devanagari text, so the Devanagari-normalized query only helps for the words in the Hinglish lexicon.
4. **Only the reranker's score is a usable refusal signal.** For Dense only (e5) and Hybrid (RRF), the median top score of answerable questions (0.848, 0.016) is not above the highest top score of an unanswerable one (0.856, 0.016): cosine similarity and RRF scores cannot tell "relevant" from "on topic but not answered". The reranker's logits separate them (answerable median 1.34 vs unanswerable max -4.30); BM25 finds no match at all for 20 of 42 unanswerable questions but its near-miss scores overlap the answerable range.
5. **Threshold:** the measured optimum -4.26 raises refusal F1 from 0.771 (old placeholder -3.0) to 0.857, but it is on a knife edge (only 0.04 above the worst unanswerable question; cross-validated by document the reranker refuses 90.5% of unanswerable questions, not 100.0%). The deployed -3.5 gives F1 0.792 / accuracy 0.871 with 0.80 of margin, at the cost of 8 more falsely refused answerable questions.
6. **Faithfulness is high everywhere (0.97–0.99) so it does not separate the modes:** given a passage, the generator copies its numbers. The errors are upstream, in what was retrieved and in OCR.
7. **Where the shipped pipeline still fails:** 16 answerable questions refused (by document: offer_letter 5, library 4, hostel_rules 3, scholarship 2, convocation 1, academic_calendar 1; by language: hinglish 11, hi 3, en 2), 1 answered with a missing or wrong key fact, 3 answers containing a number that is not in the retrieved text, and 1 flagged as answered without a supporting passage. 11 of the 16 refusals are Hinglish questions, and the refused answerable questions score low with the reranker (terse or abstract questions such as "candidate name?" against an address line). Numbers misread by OCR (the rupee sign read as a digit, "₹2.5 lakh" as "22 5", "₹200" as "2200") reach the answers: the generator quotes what the OCR gave it.

## Caveats (read before quoting any number)

- **Synthetic documents.** Clean, deterministic renders with mild scan degradation, not real photographs; 8-19 chunks per document. Real scans will be harder, and with so few chunks per document recall@5 is easier than on a large corpus.
- **171 questions are not 171 independent samples:** 43 facts and 14 unanswerable asks, each repeated in three languages. Differences of a few points are within noise; large gaps are not.
- **The prose family was built to reproduce a failure that had already been seen, and the layout margin (0.35) was chosen with those documents in front of me.** That is fitting to the test set: the prose numbers are optimistic until the layout rule is checked on documents it has never seen.
- **The calibration is in-sample.** Thresholds are fit on the same questions they are scored on (the out-of-sample columns correct for this); a new document set should be re-calibrated.
- **The labels were corrected after a first look at the results.** The first run used one gold region per fact and answer keys that were too strict; inspecting failures showed correct answers scored wrong (a bilingual notice states each fact twice; two questions asked "when" but required the time too). Both were label bugs, fixed for every mode alike, and they changed the numbers noticeably (reranker recall@5 was 0.931 before the correction and 0.986 after). It is still a form of tuning on the test set, so treat the absolute numbers as optimistic.
- **A pipeline bug found by this evaluation was fixed before the final run:** the first row of a table was always treated as a header, so when the real header was swallowed by the paragraph above, the first data row lost its chunk. Header rows are now required to contain no digits.
- **Number misreads were fixed in Phase 8 for the rupee sign, lakh commas and O-for-zero (see that section), not in general.** Clock times whose colon is lost and a few other cases remain, and the numeric-grounding metric still cannot see a wrong number that is in the retrieved text.
- **Very terse, abstract questions about header fields remain a weakness** ("candidate name?" against a bare addressee line scores low with the reranker and is refused). It is a boundary of the reranker, not of the chunking; lowering the threshold to catch it would reopen the hallucination risk.
- **Faithfulness is numeric only.** An LLM judge was not used: it would be the same model family as the generator, cost several hundred more rate-limited calls, and drift between runs.
- **Hallucination ignores partial credit:** an answer is "supported" if any passage given to the LLM overlaps a gold region, even if the model then misreads it.

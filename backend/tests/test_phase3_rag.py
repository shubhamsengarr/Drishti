"""Phase 3: chunking, tokenizer, embeddings, FAISS+BM25 index, hybrid retrieval, reranking.

Everything is built from the REAL Phase 1 sample (OCR fixture) after the real Phase 2 cleanup,
and queried with the real Phase 2 query examples.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from backend.app.config import get_settings
from backend.app.nlp.process import enrich_payload
from backend.app.rag import index as index_mod
from backend.app.rag.chunking import _sentences, _split_long, build_chunks
from backend.app.rag.embed import (PASSAGE_PREFIX, QUERY_PREFIX, embed_passages, embed_queries,
                                   get_embedder)
from backend.app.rag.index import build_index, index_dir, load_index
from backend.app.rag.retrieve import (bm25_search, dense_search, hybrid_search, prepare_query,
                                      retrieve)
from backend.app.rag.tokenize import tokenize

FIXTURE = Path(__file__).parent / "fixtures" / "phase1_sample_regions.json"
DOC_ID = "test_rag_sample"
ROWS = {"p1_r004", "p1_r005", "p1_r006"}  # the fee-table rows


def primary_region(hit) -> str:
    """Last source region of a chunk = the region it was cut from (table rows list their header first)."""
    return hit["chunk"]["source_region_ids"][-1]


@pytest.fixture(scope="module")
def payload():
    return enrich_payload(json.loads(FIXTURE.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def idx(payload):
    return build_index(DOC_ID, payload)


# ------------------------------------------------------------------ chunking
class TestChunking:
    @pytest.fixture(scope="class")
    def chunks(self, payload):
        return build_chunks({**payload, "doc_id": "d"})

    def test_chunk_schema(self, chunks):
        for c in chunks:
            assert {"id", "doc_id", "page", "bbox", "text", "lang", "source_region_ids"} <= set(c)
            assert c["doc_id"] == "d" and c["text"].strip()
            assert len(c["bbox"]) == 4 and 0 <= c["bbox"][0] < c["bbox"][2] <= 1
        assert len({c["id"] for c in chunks}) == len(chunks)

    def test_language_spans_become_separate_chunks(self, chunks):
        para = [c for c in chunks if "p1_r002" in c["source_region_ids"]]
        assert sorted(c["lang"] for c in para) == ["en", "hi"]          # per-span lang, not region lang
        en = next(c for c in para if c["lang"] == "en")
        hi = next(c for c in para if c["lang"] == "hi")
        assert "All students" in en.get("text") and "बी.एससी." not in en["text"]
        assert "तृतीय" in hi["text"] and "All students" not in hi["text"]
        assert en["bbox"] == hi["bbox"]                                   # known limitation: shared box

    def test_heading_merged_with_following_paragraph(self, chunks):
        merged = [c for c in chunks if c["source_region_ids"] == ["p1_r001", "p1_r002"]]
        assert len(merged) == 2 and all(c["text"].startswith("NOTICE सूचना\n") for c in merged)
        # bbox is the union of heading + paragraph
        assert merged[0]["bbox"][1] == pytest.approx(0.18) and merged[0]["bbox"][3] == pytest.approx(0.3723)

    def test_title_heading_stays_alone_per_language(self, chunks):
        title = [c for c in chunks if c["source_region_ids"] == ["p1_r000"]]
        assert sorted(c["lang"] for c in title) == ["en", "hi"]

    def test_table_rows_grouped_with_header(self, chunks):
        rows = [c for c in chunks if c["type"] == "table_row"]
        assert [c["source_region_ids"] for c in rows] == [
            ["p1_r003", "p1_r004"], ["p1_r003", "p1_r005"], ["p1_r003", "p1_r006"]]
        assert rows[0]["text"] == ("Fee Type शुल्क: Exam Fee परीक्षा शुल्क; Amount राशि: ₹1200; "
                                   "Last Date अंतिम तिथि: 15 November 2025")
        assert rows[0]["lang"] == "mixed"
        assert rows[0]["bbox"][1] == pytest.approx(0.4682)                # the row's box, not the header's

    def test_no_text_lost_from_paragraphs(self, payload, chunks):
        original = " ".join(r["text"] for r in payload["regions"] if r["type"] == "paragraph")
        joined = " ".join(c["text"] for c in chunks if c["type"] == "paragraph")
        for word in ("Semester", "III", "अनिवार्य", "10:00", "4:00", "संपर्क"):
            assert word in original and word in joined

    def test_long_paragraph_split_on_sentences_without_cutting_abbreviations(self):
        sent = "The B.Sc. students must submit Form No. 5 before the due date."
        text = " ".join([sent] * 8)
        pieces = _split_long(text, 150)
        assert len(pieces) > 1 and all(len(p) <= 150 for p in pieces)
        assert all(p.endswith("date.") for p in pieces)                    # never ends on "B.Sc." / "No."
        assert " ".join(pieces) == text
        assert _sentences("यह पहला है। यह दूसरा है।") == ["यह पहला है।", "यह दूसरा है।"]

    def test_long_region_gets_multiple_chunks_with_heading_prefix(self):
        long_body = " ".join(f"Sentence number {i} is here." for i in range(60))
        payload = {"doc_id": "d", "regions": [
            {"id": "r0", "page": 1, "type": "heading", "text": "Rules", "bbox": [0, 0, 1, .1],
             "spans": [{"text": "Rules", "lang": "en"}], "lang": "en"},
            {"id": "r1", "page": 1, "type": "paragraph", "text": long_body, "bbox": [0, .1, 1, .9],
             "spans": [{"text": long_body, "lang": "en"}], "lang": "en"}]}
        chunks = build_chunks(payload, max_chars=300)
        assert len(chunks) > 3
        assert all(c["text"].startswith("Rules\n") and len(c["text"]) <= 300 for c in chunks)
        assert all(c["bbox"] == chunks[0]["bbox"] for c in chunks)


# ------------------------------------------------------------------ tokenizer (BM25 only)
class TestTokenizer:
    def test_spelling_variants_fold_together(self):
        assert tokenize("अंतिम") == tokenize("अन्तिम")                 # nasal conjunct vs anusvara
        assert tokenize("फॉर्म") == tokenize("फार्म")
        assert tokenize("फ़ीस") == tokenize("फीस")                      # nukta
        assert tokenize("हज़ार") == tokenize("हजार")
        assert tokenize("जाएँगे") == tokenize("जाएंगे")                 # chandrabindu
        assert tokenize("विलम्ब") == tokenize("विलंब")
        assert tokenize("रुपए") == tokenize("रुपये") == tokenize("रूपये")
        assert tokenize("परिक्षा") == tokenize("परीक्षा")                # alias table

    def test_devanagari_words_stay_whole(self):
        assert tokenize("अंतिम तिथि") == ["अंतिम", "तिथि"]
        assert tokenize("शुल्क: Exam Fee") == ["शुल्क", "exam", "fee"]

    def test_digits_stopwords_plurals(self):
        assert tokenize("₹१२०० 15 November 2025") == ["1200", "15", "november", "2025"]
        assert tokenize("क्या है the fees") == ["fee"]
        assert tokenize("fees") == tokenize("fee")

    def test_tokenization_does_not_change_stored_text(self, idx):
        assert any("अंतिम तिथि" in c["text"] for c in idx.chunks)       # original spelling intact
        assert not any("अन्तिम" in c["text"] for c in idx.chunks)


# ------------------------------------------------------------------ embeddings
class TestEmbeddings:
    def test_shape_norm_dtype(self):
        v = embed_passages(["परीक्षा शुल्क", "exam fee"])
        assert v.shape == (2, 384) and v.dtype == np.float32
        assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-3)

    def test_fp16_on_gpu(self):
        import torch
        m = get_embedder()
        assert next(m.parameters()).dtype == torch.float16
        assert next(m.parameters()).device.type == "cuda"

    def test_e5_prefixes_applied(self, monkeypatch):
        seen = []
        m = get_embedder()
        real = m.encode
        monkeypatch.setattr(m, "encode", lambda texts, **kw: (seen.extend(texts), real(texts, **kw))[1])
        embed_passages(["abc"])
        embed_queries(["xyz"])
        assert seen == [PASSAGE_PREFIX + "abc", QUERY_PREFIX + "xyz"]

    def test_query_closer_to_its_passage_than_unrelated(self):
        q = embed_queries(["What is the exam fee?"])
        p = embed_passages(["Exam Fee: ₹1200", "The cafeteria opens at 8 AM"])
        sims = (q @ p.T)[0]
        assert sims[0] > sims[1]


# ------------------------------------------------------------------ index persistence
class TestIndex:
    def test_index_files_persisted(self, idx):
        d = index_dir(DOC_ID)
        for name in ("chunks.json", "dense.faiss", "bm25.pkl", "meta.json"):
            assert (d / name).exists(), name
        assert idx.faiss_index.ntotal == len(idx.chunks) == len(idx.corpus_tokens)
        assert json.loads((d / "meta.json").read_text())["embed_model"] == get_settings().embed_model

    def test_reload_gives_identical_results(self, idx):
        q = prepare_query("antim tithi kya hai")
        before = [(h["chunk"]["id"], round(h["score"], 5)) for h in hybrid_search(idx, q, 9)]
        index_mod._CACHE.clear()
        reloaded = load_index(DOC_ID)
        after = [(h["chunk"]["id"], round(h["score"], 5)) for h in hybrid_search(reloaded, q, 9)]
        assert before == after


# ------------------------------------------------------------------ retrieval modes
class TestRetrieval:
    def test_prepare_query_variants(self, monkeypatch):
        q = prepare_query("pariksha shulk kitna hai")
        assert q["normalized"] == "परीक्षा शुल्क कितना है" and q["variants"] == [q["normalized"]]
        monkeypatch.setattr(get_settings(), "query_variants", "both")
        assert prepare_query("pariksha shulk kitna hai")["variants"] == [
            "परीक्षा शुल्क कितना है", "pariksha shulk kitna hai"]

    def test_all_modes_find_exam_fee_row_first(self, idx):
        q = prepare_query("pariksha shulk kitna hai")
        for search in (bm25_search, dense_search, hybrid_search):
            assert primary_region(search(idx, q, 3)[0]) == "p1_r004", search.__name__

    def test_spelling_variant_query_still_hits_deadline_rows_in_bm25(self, idx):
        hits = bm25_search(idx, prepare_query("अन्तिम तिथि"), 5)           # variant spelling
        # "अन्तिम" folds to the stored "अंतिम": all three rows match and outrank the paragraph that
        # only shares the word "तिथि"
        assert {primary_region(h) for h in hits[:3]} == ROWS

    def test_rrf_alpha_extremes_reproduce_single_retrievers(self, idx):
        q = prepare_query("What is the late fee?")
        dense_order = [h["chunk"]["id"] for h in dense_search(idx, q, 9)]
        bm25_order = [h["chunk"]["id"] for h in bm25_search(idx, q, 9)]
        assert [h["chunk"]["id"] for h in hybrid_search(idx, q, 9, alpha=1.0)][:len(dense_order)] == dense_order
        assert [h["chunk"]["id"] for h in hybrid_search(idx, q, 9, alpha=0.0)][:len(bm25_order)] == bm25_order

    def test_rrf_scores_follow_the_formula(self, idx):
        s = get_settings()
        q = prepare_query("What is the late fee?")
        top = hybrid_search(idx, q, 1)[0]
        expected = (s.fusion_alpha / (s.rrf_k + top["dense_rank"])
                    + (1 - s.fusion_alpha) / (s.rrf_k + top["bm25_rank"]))
        assert top["score"] == pytest.approx(expected)

    def test_modes_return_ranked_hits(self, idx):
        for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
            hits = retrieve(idx, "What is the exam fee?", mode, 3)
            assert [h["rank"] for h in hits] == list(range(1, len(hits) + 1))
            scores = [h["score"] for h in hits]
            assert scores == sorted(scores, reverse=True)
        with pytest.raises(ValueError):
            retrieve(idx, "x", "nope")


# ------------------------------------------------------------------ rerank (the real queries)
class TestRerank:
    def test_hinglish_exam_fee_query_ranks_exam_fee_row_first(self, idx):
        hits = retrieve(idx, "pariksha shulk kitna hai", "hybrid_rerank", 3)
        assert primary_region(hits[0]) == "p1_r004"

    def test_hinglish_deadline_query_ranks_a_deadline_row_first(self, idx):
        hits = retrieve(idx, "antim tithi kya hai", "hybrid_rerank", 3)
        assert primary_region(hits[0]) in ROWS

    def test_english_query_is_really_reranked_and_discriminates(self, idx):
        hits = retrieve(idx, "What is the late fee?", "hybrid_rerank", 3)
        assert all(h["reranked"] for h in hits)
        assert primary_region(hits[0]) == "p1_r005"
        assert hits[0]["rerank_score"] - hits[1]["rerank_score"] > 3       # clear margin (bge logits)
        assert hits[0]["fused_rank"] >= 1 and 0 < hits[0]["rerank_prob"] < 1

    def test_language_gate_can_restrict_reranking(self, idx, monkeypatch):
        """The gate still exists (off by default): restrict reranking to English queries."""
        assert all(h["reranked"] for h in retrieve(idx, "pariksha shulk kitna hai", "hybrid_rerank", 3))
        monkeypatch.setattr(get_settings(), "rerank_query_langs", "en")
        hits = retrieve(idx, "pariksha shulk kitna hai", "hybrid_rerank", 3)
        assert not any(h["reranked"] for h in hits)
        assert hits[0]["rerank_score"] is None and "hinglish" in hits[0]["rerank_skipped"]

    def test_irrelevant_query_scores_low_on_all_reranked_results(self, idx):
        irrelevant = retrieve(idx, "hostel curfew timing", "hybrid_rerank", 9)
        relevant = retrieve(idx, "What is the exam fee?", "hybrid_rerank", 9)
        assert all(h["reranked"] for h in irrelevant)
        thr = get_settings().refusal_threshold          # placeholder threshold, bge logit scale
        assert max(h["rerank_score"] for h in irrelevant) < thr < max(h["rerank_score"] for h in relevant)

    def test_irrelevant_query_has_no_bm25_matches(self, idx):
        assert bm25_search(idx, prepare_query("hostel curfew timing")) == []

    def test_hindi_queries_are_reranked_by_default_and_scored_above_irrelevant(self, idx):
        rel = retrieve(idx, "परीक्षा शुल्क कितना है", "hybrid_rerank", 9)
        irr = retrieve(idx, "छात्रावास का समय क्या है", "hybrid_rerank", 9)
        thr = get_settings().refusal_threshold
        assert all(h["reranked"] and h["rerank_model"] == "BAAI/bge-reranker-v2-m3" for h in rel + irr)
        assert max(h["rerank_score"] for h in irr) < thr < max(h["rerank_score"] for h in rel)

    def test_msmarco_can_still_be_selected_per_call_for_ablations(self, idx):
        ms = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        hits = retrieve(idx, "What is the late fee?", "hybrid_rerank", 3, rerank_model=ms)
        assert hits[0]["rerank_model"] == ms and primary_region(hits[0]) == "p1_r005"

    @pytest.mark.xfail(strict=False, reason=(
        "KNOWN LIMITATION of the ENGLISH-ONLY ms-marco model (no longer the default): forced onto a "
        "Hinglish query it scores every Devanagari chunk 5-10 regardless of relevance and puts the "
        "Hindi paragraph first. Fixed by the multilingual default (bge-reranker-v2-m3)."))
    def test_forced_english_reranker_on_hinglish_finds_exam_fee_row(self, idx):
        hits = retrieve(idx, "pariksha shulk kitna hai", "hybrid_rerank", 3, force_rerank=True,
                        rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2")
        assert primary_region(hits[0]) == "p1_r004"

    @pytest.mark.xfail(strict=False, reason=(
        "KNOWN LIMITATION: the same model cannot refuse Hindi queries - an irrelevant Hindi query "
        "still gets rerank scores near +10, so a score threshold cannot work for Hindi with it."))
    def test_forced_english_reranker_scores_irrelevant_hindi_query_low(self, idx):
        hits = retrieve(idx, "छात्रावास का समय क्या है", "hybrid_rerank", 9, force_rerank=True,
                        rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2")
        assert max(h["rerank_score"] for h in hits) < -5


# ------------------------------------------------------------------ header detection (found by the Phase 6 eval)
def _table_payload(first_row_text):
    def reg(i, text, y):
        cells = text.split(" | ")
        return {"id": f"r{i}", "page": 1, "type": "table_row", "text": text, "bbox": [.1, y, .9, y + .02],
                "spans": [{"text": c, "lang": "en"} for c in cells], "lang": "en"}
    return {"doc_id": "d", "regions": [reg(0, first_row_text, .10), reg(1, "Postgraduate | 6 | 21 days | ₹2", .13),
                                       reg(2, "Research scholar | 8 | 30 days | ₹2", .16)]}


def test_first_table_row_with_numbers_is_data_not_a_header():
    """If the real header was swallowed by the paragraph above, the first row is data and keeps its own chunk."""
    chunks = build_chunks(_table_payload("Undergraduate | 4 | 14 days | ₹2"))
    assert [c["source_region_ids"] for c in chunks] == [["r0"], ["r1"], ["r2"]]
    assert "Undergraduate" in chunks[0]["text"] and chunks[0]["bbox"][1] == pytest.approx(.10)


def test_label_only_first_row_is_still_the_header():
    chunks = build_chunks(_table_payload("Member | Books | Loan period | Fine"))
    assert [c["source_region_ids"] for c in chunks] == [["r0", "r1"], ["r0", "r2"]]
    assert chunks[0]["text"].startswith("Member: Postgraduate")

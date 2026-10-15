"""Phase 9: the reranker fine-tuning dataset (assembled, not yet trained on). Pins its composition and, above all,
that nothing a model could train on leaks into the held-out sets."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "eval"
SET = ROOT / "trainset"


def load(name):
    p = SET / f"{name}.jsonl"
    if not p.exists():
        pytest.skip(f"{name}.jsonl not present")
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


REPORT = json.loads((ROOT / "results" / "phase9_dataset.json").read_text(encoding="utf-8"))


def test_splits_are_disjoint_by_document():
    docs = {k: {p["doc"] for p in load(k)} for k in ("train", "val", "test")}
    assert not (docs["train"] & docs["val"]) and not (docs["train"] & docs["test"]) and not (docs["val"] & docs["test"])
    assert len(docs["train"]) == 16 and len(docs["val"]) == 5 and len(docs["test"]) == 11


def test_no_question_or_passage_is_shared_with_the_test_set():
    train = load("train") + load("val")
    test = load("test")
    assert not ({p["query"] for p in train} & {p["query"] for p in test})
    assert not ({p["passage"] for p in train} & {p["passage"] for p in test})


def test_train_set_has_the_required_coverage():
    train = load("train")
    n = len(train) + len(load("val"))
    assert n >= 500
    assert {"en", "hi", "hinglish", "terse"} <= {p["lang"] for p in train}
    assert {"kw_en", "short_hi", "short_hinglish"} <= {p["lang"] for p in train}      # mined shortened forms
    kinds = {p["kind"] for p in train}
    assert {"positive", "hard_negative", "unanswerable_neg", "near_threshold_neg"} == kinds
    assert sum(p["noise_chunk"] for p in train) >= 20          # letterhead / stamp junk is present
    assert sum(p["near_threshold"] for p in train) >= 20       # pairs near the refusal threshold under the current reranker
    assert 0.15 <= sum(p["label"] for p in train) / len(train) <= 0.35


def test_labels_are_consistent():
    for name in ("train", "val", "test"):
        rows = load(name)
        for p in rows:
            assert p["label"] == (1 if p["kind"] == "positive" else 0)
        # every answerable query has at least one positive; unanswerable ones have none
        by_q = {}
        for p in rows:
            by_q.setdefault(p["qid"], []).append(p)
        for qid, ps in by_q.items():
            positives = any(p["label"] for p in ps)
            unans = any(p["kind"] == "unanswerable_neg" for p in ps)
            assert unans != positives, qid
        assert len({(p["query"], p["passage"], p["doc"]) for p in rows}) == len(rows), f"{name}: duplicate pairs"


def test_report_matches_the_files():
    for name in ("train", "val", "test"):
        assert REPORT["composition"][name]["pairs"] == len(load(name))
    assert REPORT["composition"]["test"]["by_query_form"]["terse"] > 0     # the bare-fact weakness is measurable on held-out data


def test_fact_coverage_and_no_fact_crosses_a_split():
    train, val, test = load("train"), load("val"), load("test")
    f_train = {p["fact"] for p in train if p["label"]}
    f_val = {p["fact"] for p in val if p["label"]}
    f_test = {p["fact"] for p in test if p["label"]}
    assert len(f_train) >= 60, len(f_train)
    assert not (f_train & f_val) and not (f_train & f_test) and not (f_val & f_test)
    share = sum(p["near_threshold"] for p in train) / len(train)
    assert share >= 0.15, share        # was ~5% before the mining of Phase 10

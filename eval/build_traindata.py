"""Phase 9: assemble the reranker fine-tuning dataset (pairs of query + passage + label), BEFORE any training.

    python -m eval.build_traindata

Every pair is made with the real pipeline: documents are rendered like scans, run through EasyOCR -> layout -> cleaning
-> chunking -> hybrid retrieval, and the candidate passages are the chunks the reranker would actually be given.

  positive      a chunk on the answer's gold box that also contains the answer's key facts            label 1
  hard negative the highest-scoring chunks (by the CURRENT reranker) that neither hit the gold box nor
                contain the answer - i.e. topically relevant but wrong                                 label 0
  unanswerable  the top chunks for a question the document does not answer (near-miss or off-topic)    label 0

Splits are BY DOCUMENT; nothing the model could train on appears in the test sets:
  train / val   the ten new documents of eval/documents_train.py (7 train, 3 validation)
  test          the original eleven evaluation documents (171 questions + a terse form of every fact)
  real_test     the six real documents (three phone photos, three clean real documents); labelled from the answer text
                because they have no gold rectangles; used for testing only, never for training

Outputs (eval/trainset/): train.jsonl val.jsonl test.jsonl real_test.jsonl and eval/results/phase9_dataset.json.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from eval import documents as D
from eval import documents_train as T
from eval import documents_train2 as T2
from eval import metrics as M

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "trainset"
DOCS_DIR = OUT / "docs"
HARD_NEG = 3
EASY_CUTOFF = -9.0                           # negatives the current reranker already scores below this are trivially separable and are pruned (train/val)
MINED_NEG = 3                                # extra negatives taken from the near-threshold band (train/val only)
NEAR_LOW, NEAR_HIGH = -5.0, -2.0            # "near the refusal threshold" (-3.5 +/- 1.5), by the current reranker

ALL_DOCS = T.TRAIN_DOCS + T2.DOCS2
ALL_FACTS = T.TRAIN_FACTS + T2.FACTS2
ALL_UNANS = T.TRAIN_UNANSWERABLE + T2.UNANS2
VAL_DOCS = T.VAL_DOCS | T2.VAL2

# terse, bare-fact forms for the ORIGINAL evaluation facts (the held-out test has none of its own)
TEST_TERSE = {
    "fee_exam_amount": "exam fee?", "ol_joining": "joining date?", "ol_company": "company name?", "ol_candidate": "candidate name?",
    "ol_ctc": "CTC?", "ol_probation": "probation period?", "ol_notice": "notice period?", "ol_accept": "acceptance deadline?",
    "ol_manager": "reporting manager?", "ac_attend": "minimum attendance?", "ac_fee": "condonation fee?", "ac_below": "attendance cut-off?",
    "ac_advance": "leave notice period?", "ac_medical": "medical certificate deadline?", "ac_reexam": "re-exam fee?", "pk_reg": "registration fee?",
    "pk_sticker": "sticker fee?", "pk_time": "parking hours?", "pk_speed": "speed limit?", "pk_fine": "first fine?",
}


def doc_noise_rects(blocks: dict) -> list[dict]:
    """Normalised rectangles of the letterhead / stamp blocks (the OCR turns these into junk lines)."""
    return [{"page": b["page"], "bbox": b["bbox"]} for b in blocks.values() if b["kind"] in ("letterhead", "stamp")]


# ------------------------------------------------------------------ rendering + pipeline
def render_train_docs(force: bool = False) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for doc in ALL_DOCS:
        D.layout(doc)
        p = DOCS_DIR / f"{doc.id}.png"
        if p.exists() and not force:
            continue
        D.render_pages(doc)[0].save(p)
        print(f"  rendered {p.name}")


def train_gold(doc, block_ids):
    return [{"page": b.page, "bbox": D.norm_rect(b.rect), "block": b.id} for bid in block_ids for b in doc.blocks if b.id == bid]


_EN_STOP = {"what", "is", "the", "are", "who", "when", "which", "how", "much", "many", "does", "do", "did", "at", "by", "for", "of", "a", "an",
            "in", "on", "can", "i", "should", "be", "was", "were", "will", "to", "from", "there", "has", "have", "with"}
_HI_TAIL = re.compile(r"\s*(क्या है|कितना है|कितनी है|कितने हैं|कितनी हैं|कब है|कब होगा|कब लगेगा|कौन है|कौन हैं|क्या हैं|कितने हैं)\s*\?*$")
_HING_TAIL = {"hai", "hain", "kya", "kitna", "kitni", "kitne", "kab", "kaun", "ka", "ki", "ke", "hota", "hoga", "hogi", "hota"}


def shortened(question: str, lang: str) -> list[tuple[str, str]]:
    """Rule-based, shortened forms of an existing question (keyword-style English; trailing question words dropped in Hindi and
    Hinglish). They are the phrasings a reranker scores closest to the refusal threshold: the words that carry the meaning are
    there, the syntax that makes it a question is not."""
    out = []
    if lang == "en":
        toks = [t for t in re.findall(r"[\w'.-]+", question) if t.lower() not in _EN_STOP]
        if 2 <= len(toks) <= 6:
            out.append(("kw_en", " ".join(toks)))
    elif lang == "hi":
        short = _HI_TAIL.sub("", question).strip(" ?")
        if short and short != question.strip(" ?") and len(short.split()) >= 2:
            out.append(("short_hi", short))
    elif lang == "hinglish":
        toks = question.strip(" ?").split()
        while len(toks) > 2 and toks[-1].lower() in _HING_TAIL:
            toks.pop()
        short = " ".join(toks)
        if short != question.strip(" ?") and len(toks) >= 2:
            out.append(("short_hinglish", short))
    return out


def train_queries() -> list[dict]:
    qs, n = [], 0
    by_doc = {d.id: d for d in ALL_DOCS}
    for f in ALL_FACTS:
        doc = by_doc[f["doc"]]
        golds = train_gold(doc, f["blocks"])
        assert len(golds) == len(f["blocks"]), f
        for lang, q in f["q"].items():
            n += 1
            qs.append({"id": f"t{n:03d}", "doc": f["doc"], "pipe": f"train_{f['doc']}", "family": doc.family, "lang": lang, "question": q,
                       "answerable": True, "kind": "answerable", "fact": f["fact"], "keys": f["keys"], "gold": golds})
    for u in ALL_UNANS:
        doc = by_doc[u["doc"]]
        for lang, q in u["q"].items():
            n += 1
            qs.append({"id": f"t{n:03d}", "doc": u["doc"], "pipe": f"train_{u['doc']}", "family": doc.family, "lang": lang, "question": q,
                       "answerable": False, "kind": u["kind"], "fact": u["uid"], "keys": [], "gold": None})
    seen = {q["question"].strip().lower() for q in qs}
    for q in list(qs):
        for form, text in shortened(q["question"], q["lang"]):
            if text.strip().lower() in seen:
                continue
            seen.add(text.strip().lower())
            n += 1
            qs.append({**q, "id": f"t{n:03d}", "lang": form, "question": text, "variant_of": q["id"]})
    return qs


def test_queries() -> list[dict]:
    from eval.build_testset import load_questions

    out = []
    for q in load_questions():
        out.append({"id": q["id"], "doc": q["doc"], "pipe": f"eval_{q['doc']}", "family": q["family"], "lang": q["lang"], "question": q["question"],
                    "answerable": q["answerable"], "kind": q["kind"], "fact": q["fact"], "keys": q["answer_keys"], "gold": q["gold"]})
    seen = {}
    for q in out:
        if q["answerable"] and q["fact"] not in seen:
            seen[q["fact"]] = q
    for fact, term in TEST_TERSE.items():
        base = seen[fact]
        out.append({**base, "id": base["id"] + "t", "lang": "terse", "question": term})
    return out


def real_queries() -> list[dict]:
    out = []
    for results_file, spec_file in (("real_photos.json", "questions.json"), ("real_photos_phone.json", "questions_phone.json")):
        results = json.loads((ROOT / "results" / results_file).read_text(encoding="utf-8"))["documents"]
        specs = json.loads((ROOT / "real" / spec_file).read_text(encoding="utf-8"))
        for name, spec in specs.items():
            for i, q in enumerate(spec["questions"]):
                out.append({"id": f"{name}_{i}", "doc": name, "pipe": results[name]["doc_id"], "family": "real", "lang": "terse" if len(q["q"].split()) <= 3 else "natural",
                            "question": q["q"], "answerable": q["answerable"], "kind": "answerable" if q["answerable"] else "unanswerable",
                            "fact": f"{name}_{i}", "keys": q.get("keys", []), "any": q.get("any", False), "gold": None})
    return out


# ------------------------------------------------------------------ pair construction
def build_pairs(queries: list[dict], split: str, noise_rects: dict, label_by_text: bool = False, mine: bool = False) -> tuple[list[dict], list[dict]]:
    from backend.app.config import get_settings
    from backend.app.rag.index import get_index
    from backend.app.rag.rerank import rerank
    from backend.app.rag.retrieve import hybrid_search, prepare_query

    s = get_settings()
    pairs, skipped = [], []
    for q in queries:
        idx = get_index(q["pipe"])
        pq = prepare_query(q["question"])
        cands = hybrid_search(idx, pq, s.rerank_top_n)
        scored = rerank(pq["normalized"], cands, top_k=len(cands))           # every candidate with the CURRENT reranker's score
        rects = noise_rects.get(q["doc"], [])

        def make(h, label, kind):
            c = h["chunk"]
            return {"qid": q["id"], "split": split, "doc": q["doc"], "family": q["family"], "lang": q["lang"], "fact": q["fact"],
                    "query": q["question"], "query_norm": pq["normalized"], "query_language": pq["query_language"], "passage": c["text"],
                    "label": label, "kind": kind, "base_score": round(h["rerank_score"], 4),
                    "near_threshold": NEAR_LOW <= h["rerank_score"] <= NEAR_HIGH,
                    "noise_doc": bool(rects), "noise_chunk": any(M.chunk_hits_gold(c, r) for r in rects), "chunk_id": c.get("id")}

        if q.get("variant_of") and not any(NEAR_LOW <= h["rerank_score"] <= NEAR_HIGH for h in scored[:HARD_NEG + 1]):
            continue                         # a variant is kept only if it lands near the refusal threshold (mining)
        if not q["answerable"]:
            first = scored[:HARD_NEG]
            for h in first:
                pairs.append(make(h, 0, "unanswerable_neg"))
            if mine:
                for h in [h for h in scored[HARD_NEG:] if NEAR_LOW <= h["rerank_score"] <= NEAR_HIGH][:MINED_NEG]:
                    pairs.append(make(h, 0, "near_threshold_neg"))
            continue

        def is_pos(c):
            has_keys = M.answer_has_keys(c["text"], q["keys"]) if not q.get("any") else any(M.answer_has_keys(c["text"], [k]) for k in q["keys"])
            on_gold = True if label_by_text else M.chunk_hits_any(c, q["gold"])
            return on_gold and has_keys

        def ambiguous(c):    # on the gold box but missing the key, or holds the key elsewhere: neither a clean positive nor a clean negative
            has_keys = M.answer_has_keys(c["text"], q["keys"]) if not q.get("any") else any(M.answer_has_keys(c["text"], [k]) for k in q["keys"])
            on_gold = False if label_by_text else M.chunk_hits_any(c, q["gold"])
            return on_gold or has_keys

        pos = [h for h in scored if is_pos(h["chunk"])]
        if not pos:
            skipped.append({"qid": q["id"], "doc": q["doc"], "question": q["question"], "why": "no chunk on the gold box contains the answer (OCR)"})
            continue
        for h in pos[:2]:
            pairs.append(make(h, 1, "positive"))
        negs = [h for h in scored if not is_pos(h["chunk"]) and not ambiguous(h["chunk"])]
        for h in negs[:HARD_NEG]:
            pairs.append(make(h, 0, "hard_negative"))
        if mine:   # hard-example mining: further wrong passages the current reranker scores near the refusal threshold
            for h in [h for h in negs[HARD_NEG:] if NEAR_LOW <= h["rerank_score"] <= NEAR_HIGH][:MINED_NEG]:
                pairs.append(make(h, 0, "near_threshold_neg"))
    if mine:
        # prune trivially easy negatives (they dominate small documents and teach nothing about the decision boundary), but never
        # leave a query without a negative: its highest-scoring one is kept
        kept, by_q = [], defaultdict(list)
        for pr in pairs:
            by_q[pr["qid"]].append(pr)
        for qid, ps in by_q.items():
            negs = [x for x in ps if x["label"] == 0]
            hard = [x for x in negs if x["base_score"] >= EASY_CUTOFF]
            if negs and not hard:
                hard = [max(negs, key=lambda x: x["base_score"])]
            kept.extend([x for x in ps if x["label"] == 1] + hard)
        pairs = kept
    return pairs, skipped


# ------------------------------------------------------------------ baseline + composition
def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def describe(pairs: list[dict]) -> dict:
    pos = [p for p in pairs if p["label"] == 1]
    neg = [p for p in pairs if p["label"] == 0]
    thr = -3.5
    return {
        "pairs": len(pairs), "positives": len(pos), "negatives": len(neg),
        "queries": len({p["qid"] for p in pairs}), "documents": len({p["doc"] for p in pairs}),
        "by_kind": dict(Counter(p["kind"] for p in pairs)),
        "by_query_form": dict(Counter(p["lang"] for p in pairs)),
        "terse_pairs": sum(p["lang"] == "terse" for p in pairs),
        "hinglish_pairs": sum(p["lang"] == "hinglish" for p in pairs),
        "near_threshold_pairs": sum(p["near_threshold"] for p in pairs),
        "near_threshold_share": round(sum(p["near_threshold"] for p in pairs) / max(1, len(pairs)), 3),
        "near_threshold_positives": sum(p["near_threshold"] and p["label"] == 1 for p in pos),
        "distinct_facts": len({p["fact"] for p in pos}),
        "noise_doc_pairs": sum(p["noise_doc"] for p in pairs),
        "noise_chunk_pairs": sum(p["noise_chunk"] for p in pairs),
        "by_family": dict(Counter(p["family"] for p in pairs)),
        "baseline_current_reranker": {
            "auc_pos_vs_neg": auc([p["base_score"] for p in pos], [p["base_score"] for p in neg]),
            "positives_below_-3.5": sum(p["base_score"] < thr for p in pos), "negatives_above_-3.5": sum(p["base_score"] >= thr for p in neg),
        },
    }


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from backend.app.pipeline import process_document
    from backend.app.rag.index import get_index, index_dir

    OUT.mkdir(parents=True, exist_ok=True)
    print("rendering the training documents ...")
    render_train_docs()
    for doc in ALL_DOCS:
        pid = f"train_{doc.id}"
        payload = process_document(DOCS_DIR / f"{doc.id}.png", doc_id=pid)
        idx = get_index(pid)
        print(f"  {doc.id:18} regions={len(payload['regions']):3d} chunks={len(idx.chunks):3d}")

    tq = train_queries()
    docs_blocks = {d.id: {b.id: {"kind": b.kind, "page": b.page, "bbox": D.norm_rect(b.rect)} for b in d.blocks if b.kind != "pagebreak"} for d in ALL_DOCS}
    train_noise = {k: doc_noise_rects(v) for k, v in docs_blocks.items()}
    test_docs_json = json.loads((ROOT / "testset" / "docs.json").read_text(encoding="utf-8"))
    test_noise = {k: doc_noise_rects(v["blocks"]) for k, v in test_docs_json.items()}

    train_q = [q for q in tq if q["doc"] not in VAL_DOCS]
    val_q = [q for q in tq if q["doc"] in VAL_DOCS]
    sets = {"train": (train_q, train_noise, False, True), "val": (val_q, train_noise, False, True),
            "test": (test_queries(), test_noise, False, False), "real_test": (real_queries(), {"photo_b": [{"page": 1, "bbox": [0, 0.04, 1, 0.14]}]}, True, False)}
    report, skipped_all = {}, {}
    for name, (qs, noise, by_text, mine) in sets.items():
        pairs, skipped = build_pairs(qs, name, noise, label_by_text=by_text, mine=mine)
        (OUT / f"{name}.jsonl").write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + "\n", encoding="utf-8")
        report[name] = describe(pairs)
        report[name]["queries_asked"] = len(qs)
        report[name]["queries_skipped"] = len(skipped)
        skipped_all[name] = skipped
        print(f"{name:10} {report[name]['pairs']:4d} pairs ({report[name]['positives']} pos / {report[name]['negatives']} neg), {len(skipped)} queries skipped")
    # leakage check: no document and no (query, passage) pair is shared between train/val and test
    docs_by_split = {k: {json.loads(l)["doc"] for l in (OUT / f"{k}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()} for k in sets}
    for a in docs_by_split:
        for b in docs_by_split:
            assert a == b or not (docs_by_split[a] & docs_by_split[b]), (a, b, docs_by_split[a] & docs_by_split[b])
    (ROOT / "results" / "phase9_dataset.json").write_text(json.dumps({"composition": report, "skipped_queries": skipped_all,
                                                                          "documents": {k: sorted(v) for k, v in docs_by_split.items()}}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Pure evaluation metrics (no models, no I/O) so they are unit-testable.

Gold labels are rectangles (normalized 0-1) on a page. A retrieved chunk "hits" the gold region when it
is on the same page, the boxes overlap horizontally, and their vertical extents overlap by at least
OVERLAP_MIN of the SHORTER box's height:
  - a chunk lying inside the gold block (a table row, one paragraph) counts,
  - a larger chunk that contains the gold block (heading+paragraph merge) counts,
  - a neighbouring table row (disjoint y-interval) does not.
"""
from __future__ import annotations

import re
import unicodedata

OVERLAP_MIN = 0.5


# ------------------------------------------------------------------ geometry / retrieval
def vertical_overlap_ratio(a: list[float], b: list[float]) -> float:
    """Vertical intersection / the shorter box's height, 0 unless the boxes also overlap horizontally.

    Used for gold matching: every document page here is single-column with full-width blocks stacked
    top to bottom, so "same block" is decided by the y-interval. (The layout step may merge several
    short paragraphs into one wide region whose box covers only part of a block's width.)"""
    if min(a[2], b[2]) - max(a[0], b[0]) <= 0:
        return 0.0
    ih = min(a[3], b[3]) - max(a[1], b[1])
    shorter = min(a[3] - a[1], b[3] - b[1])
    return max(0.0, ih) / shorter if shorter > 0 else 0.0


def overlap_ratio(a: list[float], b: list[float]) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return (iw * ih) / smaller if smaller > 0 else 0.0


def chunk_hits_gold(chunk: dict, gold: dict) -> bool:
    return chunk["page"] == gold["page"] and vertical_overlap_ratio(chunk["bbox"], gold["bbox"]) >= OVERLAP_MIN


def chunk_hits_any(chunk: dict, golds: list[dict]) -> bool:
    return any(chunk_hits_gold(chunk, g) for g in golds)


def first_hit_rank(hits: list[dict], golds: list[dict]) -> int | None:
    """1-based rank of the first retrieved chunk that hits ANY gold region, else None."""
    for i, h in enumerate(hits, start=1):
        if chunk_hits_any(h["chunk"], golds):
            return i
    return None


def first_text_rank(hits: list[dict], keys: list[str]) -> int | None:
    """1-based rank of the first retrieved chunk whose TEXT contains the answer's key facts (see answer_has_keys),
    regardless of its box. A granularity-independent companion to the box-based rank: when a layout change makes boxes
    tighter (or chunks smaller), the box rank gets stricter for a reason that has nothing to do with retrieval quality,
    while "is the evidence in the retrieved text" does not change. Lenient where a key number also occurs elsewhere."""
    for i, h in enumerate(hits, start=1):
        if answer_has_keys(h["chunk"]["text"], keys):
            return i
    return None


def recall_at(ranks: list[int | None], k: int) -> float:
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else 0.0


def mrr(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r) / len(ranks) if ranks else 0.0


# ------------------------------------------------------------------ refusal thresholds
NEG_INF = float("-inf")


def refusal_counts(scores: list[float], unanswerable: list[bool], thr: float) -> dict:
    """Refuse iff score < thr. Positive class = 'should refuse' (unanswerable)."""
    tp = sum(1 for s, u in zip(scores, unanswerable) if u and s < thr)        # refused, correctly
    fp = sum(1 for s, u in zip(scores, unanswerable) if not u and s < thr)    # refused an answerable one
    fn = sum(1 for s, u in zip(scores, unanswerable) if u and s >= thr)       # answered an unanswerable one
    tn = sum(1 for s, u in zip(scores, unanswerable) if not u and s >= thr)
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    n = len(scores)
    return {"thr": thr, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec,
            "f1": f1, "accuracy": (tp + tn) / n if n else 0.0}


def candidate_thresholds(scores: list[float]) -> list[float]:
    finite = sorted({s for s in scores if s != NEG_INF})
    mids = [(a + b) / 2 for a, b in zip(finite, finite[1:])]
    return [finite[0] - 1.0] + mids + [finite[-1] + 1.0] if finite else [0.0]


def sweep(scores: list[float], unanswerable: list[bool]) -> list[dict]:
    return [refusal_counts(scores, unanswerable, t) for t in candidate_thresholds(scores)]


def best_threshold(scores: list[float], unanswerable: list[bool]) -> dict:
    """Threshold maximizing refusal F1 (ties: accuracy). Among equal optima take the middle of the
    optimal interval, which is the most robust choice (furthest from both neighbouring scores)."""
    rows = sweep(scores, unanswerable)
    key = lambda r: (round(r["f1"], 9), round(r["accuracy"], 9))
    best = max(key(r) for r in rows)
    opt = [r for r in rows if key(r) == best]
    return opt[len(opt) // 2]


# ------------------------------------------------------------------ answer checks
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_NUKTA = "़"


def fold(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_DEVA_DIGITS).lower()
    return text.replace(_NUKTA, "")


def numbers(text: str) -> list[str]:
    """Numeric tokens, thousands separators removed ('14,000' -> '14000'); '10:00' -> '10', '00'."""
    return [t.replace(",", "") for t in _NUM.findall(fold(text))]


def answer_has_keys(answer: str, keys: list[str]) -> bool:
    """Every key group must appear. A group 'a|b' means any alternative; purely numeric alternatives
    are matched as whole numeric tokens ('5' must not match '2025')."""
    nums = set(numbers(answer))
    f = fold(answer)
    for group in keys:
        ok = False
        for alt in group.split("|"):
            alt = fold(alt)
            if alt.isdigit():
                ok |= alt in nums
            else:
                ok |= alt in f
        if not ok:      # Phase 18: a Roman-Hinglish answer matches a Devanagari key and vice versa (both sides compared in Devanagari space)
            from eval.scripts_match import group_matches
            ok = group_matches(answer, group)
        if not ok:
            return False
    return True


def numeric_grounding(answer: str, context: str) -> float | None:
    """Fraction of the answer's numbers that also occur in the context. None if the answer has no numbers
    (nothing checkable). Language-independent by design: Hindi/Hinglish answers about an English
    document share no words with it, but the numbers they quote must still come from it."""
    ans = set(numbers(answer))
    # the context may be cited-bracket numbers like [1]; drop those from the answer side
    ans -= set(re.findall(r"(?<=\[)\d+(?=\])", answer))
    if not ans:
        return None
    ctx = set(numbers(context))
    return sum(1 for n in ans if n in ctx) / len(ans)

"""Layout-aware chunking of an enriched (Phase 2) regions payload.

Rules
  * one chunk per region by default
  * a heading is merged with the paragraph that directly follows it (same page); the heading text
    is kept as a context prefix of every chunk made from that paragraph
  * table rows are grouped with their header row: the first row of a run of table rows is the
    header, and each following row becomes one chunk whose text pairs headers with cells
    ("Last Date अंतिम तिथि: 15 November 2025"), so a row is retrievable by column meaning
  * a region with several language spans (Phase 2 split_by_language) yields one chunk PER
    LANGUAGE; chunk `lang` comes from the spans, never from the region-level `lang`
    (which is "mixed" for most regions)
  * paragraphs longer than MAX_CHUNK_CHARS are split on sentence boundaries (। ? ! .)

KNOWN LIMITATIONS
  * Only region-level bounding boxes exist (no per-span / per-sentence boxes), so every chunk
    cut from a region - language spans and sentence pieces alike - carries the whole region's
    bbox. Two chunks of one region therefore share the same highlight. Merged heading+paragraph
    chunks use the union of both boxes; table-row chunks use the row's box only (the header row
    is listed in source_region_ids but not highlighted).
"""
from __future__ import annotations

import re

from ..config import get_settings
from .quality import chunk_ocr_conf
from ..nlp.clean import CELL_SEP

# split after . ? ! । when whitespace follows; abbreviations are re-glued in _sentences()
_SENT_SPLIT = re.compile(r"(?<=[.?!।])\s+")
_SPAN_JOIN = " "


def build_chunks(payload: dict, max_chars: int | None = None) -> list[dict]:
    max_chars = max_chars or get_settings().max_chunk_chars
    doc_id = payload["doc_id"]
    drafts: list[dict] = []
    for unit in _units(payload["regions"]):
        drafts.extend(_unit_chunks(unit, max_chars))
    by_id = {r["id"]: r for r in payload["regions"]}
    return [{"id": f"{doc_id}_c{i:03d}", "doc_id": doc_id, **d, "ocr_conf": chunk_ocr_conf(d, by_id)} for i, d in enumerate(drafts)]


# ------------------------------------------------------------------ grouping regions -> units
def _units(regions: list[dict]) -> list[dict]:
    units, i = [], 0
    while i < len(regions):
        r = regions[i]
        if r["type"] == "table_row":
            j = i
            while j < len(regions) and regions[j]["type"] == "table_row" and regions[j]["page"] == r["page"]:
                j += 1
            run = regions[i:j]
            # The first row of a run is its header ONLY if it looks like one. A header carries labels,
            # never numbers; if the real header was swallowed by the paragraph above (close spacing),
            # the first row is data and must keep its own chunk. (Found by the Phase 6 eval: the
            # Undergraduate row of a library table lost its chunk and its box.)
            has_header = len(run) >= 2 and not _has_digit(run[0]["text"])
            header, rows = (run[0], run[1:]) if has_header else (None, run)
            # The heading printed directly above the table names what it is a table OF ("Mess Timings"). Without it a row such as
            # "Meal: Dinner; Time: 8:00 PM 9:30 PM" never says "mess" (Phase 15: scored -4.2 / -5.7 for questions about the mess).
            caption = regions[i - 1] if (get_settings().chunk_table_caption and i > 0 and regions[i - 1]["type"] == "heading"
                                         and regions[i - 1]["page"] == r["page"]) else None
            units += [{"kind": "table", "header": header, "row": row, "caption": caption} for row in rows]
            i = j
        elif (r["type"] == "heading" and i + 1 < len(regions)
              and regions[i + 1]["type"] == "paragraph" and regions[i + 1]["page"] == r["page"]):
            units.append({"kind": "heading_para", "head": r, "body": regions[i + 1]})
            i += 2
        else:
            units.append({"kind": "single", "body": r})
            i += 1
    return units


# ------------------------------------------------------------------ unit -> chunk drafts
def _unit_chunks(unit: dict, max_chars: int) -> list[dict]:
    if unit["kind"] == "table":
        return [_table_chunk(unit["header"], unit["row"], unit.get("caption"))]

    body = unit["body"]
    head = unit.get("head")
    prefix = head["text"] if head else ""
    regions = [head, body] if head else [body]
    ids = [r["id"] for r in regions]
    bbox = _union([r["bbox"] for r in regions])

    chunks = []
    for lang, text in _language_groups(body):
        for piece in _split_long(text, max_chars - len(prefix)):
            full = f"{prefix}\n{piece}" if prefix else piece
            chunks.append({"page": body["page"], "bbox": bbox, "text": full, "lang": lang,
                           "type": body["type"], "source_region_ids": ids})
    return chunks


def _language_groups(region: dict) -> list[tuple[str, str]]:
    """[(lang, text)] in order of first appearance; spans of one language are joined."""
    spans = region.get("spans") or [{"text": region["text"], "lang": region.get("lang", "und")}]
    groups: dict[str, list[str]] = {}
    for s in spans:
        groups.setdefault(s["lang"], []).append(s["text"])
    return [(lang, _SPAN_JOIN.join(parts)) for lang, parts in groups.items()]


def _lang_from_spans(spans: list[dict]) -> str:
    """Dominant span language by characters; "mixed" when none reaches 85%."""
    total = sum(len(s["text"]) for s in spans) or 1
    by_lang: dict[str, int] = {}
    for s in spans:
        by_lang[s["lang"]] = by_lang.get(s["lang"], 0) + len(s["text"])
    lang, n = max(by_lang.items(), key=lambda kv: kv[1])
    return lang if n / total >= 0.85 else "mixed"


def _table_chunk(header: dict | None, row: dict, caption: dict | None = None) -> dict:
    cells = row["text"].split(CELL_SEP)
    if header is not None:
        heads = header["text"].split(CELL_SEP)
        text = ("; ".join(f"{h}: {c}" for h, c in zip(heads, cells))
                if len(heads) == len(cells) else f"{header['text']} | {row['text']}")
    else:
        text = row["text"]
    spans = row.get("spans") or [{"text": row["text"], "lang": "und"}]
    ids = [header["id"], row["id"]] if header is not None else [row["id"]]
    if caption is not None:
        text = caption["text"] + chr(10) + text
        ids = [caption["id"]] + ids
    return {"page": row["page"], "bbox": list(row["bbox"]), "text": text,
            "lang": _lang_from_spans(spans), "type": "table_row", "source_region_ids": ids}


# ------------------------------------------------------------------ helpers
_DIGIT = re.compile(r"[0-9०-९]")


def _has_digit(text: str) -> bool:
    return bool(_DIGIT.search(text))


def _union(boxes: list[list[float]]) -> list[float]:
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _sentences(text: str) -> list[str]:
    """Split on sentence ends, re-gluing pieces that only ended on an abbreviation dot
    ("B.Sc." / "No." / "Dr.") so we don't cut inside them."""
    pieces = [p for p in _SENT_SPLIT.split(text) if p]
    out: list[str] = []
    for p in pieces:
        if out and _ends_with_abbreviation(out[-1], p):
            out[-1] += " " + p
        else:
            out.append(p)
    return out


_ABBREVIATIONS = {"dr", "mr", "mrs", "ms", "prof", "no", "st", "vs", "etc", "sr", "jr", "dept", "fig", "approx", "ref"}


def _ends_with_abbreviation(s: str, following: str = "") -> bool:
    """True when the final dot belongs to an abbreviation, not a sentence end: an inner dot ("B.Sc"), a short list
    number ("5."), a known title/abbreviation, or a single-letter initial that is followed by another initial
    ("S. K. Deshpande") or preceded by a title ("Dr. S."). Two-letter words like "AM"/"PM", long numbers
    ("2026.") and a lone capital letter closing a sentence ("see Annexure A.") DO end sentences."""
    if not s.endswith("."):
        return False
    toks = s.split()
    last = toks[-1].rstrip(".")
    if "." in last or (last.isdigit() and len(last) <= 2) or last.lower() in _ABBREVIATIONS:
        return True
    if len(last) == 1 and last.isalpha():
        prev = toks[-2].rstrip(".").lower() if len(toks) > 1 else ""
        return prev in _ABBREVIATIONS or len(prev) == 1 or bool(re.match(r"[A-Z]\.", following))
    return False


def _split_long(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    out, cur = [], ""
    for sent in _sentences(text):
        if cur and len(cur) + 1 + len(sent) > max_chars:
            out.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        out.append(cur)
    return out

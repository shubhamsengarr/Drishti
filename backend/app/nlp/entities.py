"""Regex entity extraction: dates, amounts, deadlines. Runs on CLEANED text (Latin digits,
repaired ₹), but also tolerates Devanagari digits and Rs./INR as a safety net.

Fact = {type: date|deadline|amount, value, region_id, page, confidence, text, [label], [currency]}
  date/deadline value : ISO "YYYY-MM-DD", or "--MM-DD" when the year is missing
  amount value        : number (int when whole); currency "INR" when a rupee marker was present
  deadline            : a date that sits next to a deadline cue ("last date", "अंतिम तिथि",
                        "due"...), or sits in a table column whose header carries such a cue
  label               : first cell of a table row (e.g. "Exam Fee परीक्षा शुल्क")
confidence = pattern confidence x (0.5 + 0.5 x region OCR confidence), so shakier OCR lowers it.
"""
from __future__ import annotations

import re
from datetime import date

from .clean import CELL_SEP, to_latin_digits

NUKTA = "़"
_NOT_WORD = r"(?![\wऀ-ॿ])"
_NOT_WORD_BEFORE = r"(?<![\wऀ-ॿ])"

MONTHS: dict[str, int] = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
    "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8,
    "september": 9, "sept": 9, "sep": 9, "october": 10, "oct": 10, "november": 11, "nov": 11,
    "december": 12, "dec": 12,
    # Hindi (matched nukta-folded: फ़रवरी == फरवरी)
    "जनवरी": 1, "फरवरी": 2, "मार्च": 3, "अप्रैल": 4, "मई": 5, "जून": 6, "जुलाई": 7, "अगस्त": 8,
    "सितंबर": 9, "सितम्बर": 9, "अक्टूबर": 10, "अक्तूबर": 10, "नवंबर": 11, "नवम्बर": 11,
    "दिसंबर": 12, "दिसम्बर": 12,
}
_MONTH_RE = "|".join(sorted(map(re.escape, MONTHS), key=len, reverse=True))
_DAY = r"(?P<d>0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?"
_YEAR = r"(?P<y>(?:19|20)\d{2})"

_DATE_DMY_TEXT = re.compile(
    rf"{_NOT_WORD_BEFORE}{_DAY}\s*(?:of\s+)?[,.\-]?\s*(?P<m>{_MONTH_RE})\.?(?:[\s,.\-]*{_YEAR})?{_NOT_WORD}", re.I)
_DATE_MDY_TEXT = re.compile(
    rf"{_NOT_WORD_BEFORE}(?P<m>{_MONTH_RE})\.?\s*{_DAY}(?:\s*,?\s*{_YEAR})?{_NOT_WORD}", re.I)
_DATE_NUMERIC = re.compile(
    r"(?<![\d/.\-])(?P<d>\d{1,2})[/.\-](?P<m>\d{1,2})[/.\-](?P<y>\d{4}|\d{2})(?![\d/.\-]?\d)")
_DATE_ISO = re.compile(r"(?<![\d/.\-])(?P<y>(?:19|20)\d{2})-(?P<m>\d{1,2})-(?P<d>\d{1,2})(?!\d)")

_NUM = r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_MULT = {"lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "लाख": 1e5,
         "thousand": 1e3, "हजार": 1e3, "crore": 1e7, "crores": 1e7, "करोड": 1e7}
_MULT_RE = "|".join(sorted(map(re.escape, _MULT), key=len, reverse=True))
_RUPEE_WORD = r"(?:rupees?|rs\.?|inr|रुपये|रुपए|रुपया|रूपये|रूपए|/-)"
_AMOUNT_PREFIX = re.compile(
    rf"(?:₹|\brs\.?|\binr)\s*(?P<n>{_NUM})(?:\s*(?P<m>{_MULT_RE}){_NOT_WORD})?", re.I)
_AMOUNT_SUFFIX = re.compile(
    rf"{_NOT_WORD_BEFORE}(?P<n>{_NUM})\s*(?:(?P<m>{_MULT_RE})\s*)?(?P<c>{_RUPEE_WORD})", re.I)
_AMOUNT_MULT_ONLY = re.compile(  # "5 हजार" / "2 lakh": no currency marker -> low confidence
    rf"{_NOT_WORD_BEFORE}(?P<n>{_NUM})\s*(?P<m>{_MULT_RE}){_NOT_WORD}", re.I)

_DEADLINE_CUE = re.compile(
    r"last\s+(?:date|day)|due\s+date|\bdue\b|deadline|closing\s+date|on\s+or\s+before|"
    r"not\s+later\s+than|"
    r"(?:अंतिम|अन्तिम|आखिरी|आख़िरी)\s*(?:तिथि|दिनांक|तारीख)|समय\s*सीमा|"
    r"(?:अंतिम|अन्तिम)\s+दिन", re.I)
CUE_BEFORE_MAX = 40   # chars between a cue and the date that follows it
CUE_AFTER_MAX = 30    # chars between a date and a cue that follows it ("15 Nov is the last date")


def _fold(text: str) -> tuple[str, list[int]]:
    """Drop nukta (so फ़रवरी/फरवरी, हज़ार/हजार match) and return an index map back to `text`."""
    out, idx = [], []
    for i, ch in enumerate(text):
        if ch != NUKTA:
            out.append(ch)
            idx.append(i)
    return "".join(out), idx


def _make_date(d: int, m: int, y: int | None) -> str | None:
    try:
        date(y or 2000, m, d)  # validates day/month (2000 is a leap year, so Feb 29 stays valid)
    except ValueError:
        return None
    return f"{y:04d}-{m:02d}-{d:02d}" if y else f"--{m:02d}-{d:02d}"


def _year(s: str | None) -> int | None:
    if not s:
        return None
    y = int(s)
    return y if y > 99 else 2000 + y


def find_dates(text: str) -> list[dict]:
    """Return [{value, start, end, conf}] for every date in already-folded text."""
    found = []
    for rx, conf_year, conf_noyear in ((_DATE_DMY_TEXT, 0.95, 0.7), (_DATE_MDY_TEXT, 0.95, 0.7)):
        for m in rx.finditer(text):
            v = _make_date(int(m["d"]), MONTHS[m["m"].lower()], _year(m["y"]))
            if v:
                found.append((m.start(), m.end(), v, conf_year if m["y"] else conf_noyear))
    for m in _DATE_NUMERIC.finditer(text):
        v = _make_date(int(m["d"]), int(m["m"]), _year(m["y"]))  # Indian dd/mm/yyyy order
        if v:
            found.append((m.start(), m.end(), v, 0.85))
    for m in _DATE_ISO.finditer(text):
        v = _make_date(int(m["d"]), int(m["m"]), int(m["y"]))
        if v:
            found.append((m.start(), m.end(), v, 0.9))
    return _drop_overlaps(found)


def find_amounts(text: str) -> list[dict]:
    found = []
    for rx, conf, has_currency in ((_AMOUNT_PREFIX, 0.95, True), (_AMOUNT_SUFFIX, 0.9, True),
                                   (_AMOUNT_MULT_ONLY, 0.5, False)):
        for m in rx.finditer(text):
            value = float(m["n"].replace(",", ""))
            if m.groupdict().get("m"):
                value *= _MULT[m["m"].lower()]
            value = int(value) if value == int(value) else value
            found.append((m.start(), m.end(), (value, "INR" if has_currency else None), conf))
    return _drop_overlaps(found)


def _drop_overlaps(items: list[tuple]) -> list[dict]:
    """Keep the highest-confidence, then longest, of any overlapping matches."""
    keep: list[tuple] = []
    for it in sorted(items, key=lambda x: (-x[3], -(x[1] - x[0]), x[0])):
        if all(it[1] <= k[0] or it[0] >= k[1] for k in keep):
            keep.append(it)
    return [{"start": s, "end": e, "value": v, "conf": c} for s, e, v, c in sorted(keep)]


def _near_cue(text: str, start: int, end: int) -> bool:
    for c in _DEADLINE_CUE.finditer(text):
        if 0 <= start - c.end() <= CUE_BEFORE_MAX or 0 <= c.start() - end <= CUE_AFTER_MAX:
            return True
    return False


def _has_cue(text: str) -> bool:
    return bool(_DEADLINE_CUE.search(_fold(text)[0]))


def _facts_in(text: str, region: dict, header: list[str] | None = None, col: int | None = None,
              label: str | None = None) -> list[dict]:
    folded, idx = _fold(to_latin_digits(text))
    # to_latin_digits is length-preserving, so `idx` still indexes the original `text`
    region_conf = 0.5 + 0.5 * float(region.get("conf", 1.0))
    column_is_deadline = bool(header and col is not None and col < len(header) and _has_cue(header[col]))
    facts, positions = [], []

    def add(kind, value, s, e, conf, **extra):
        surface = text[idx[s]: idx[e - 1] + 1]
        f = {"type": kind, "value": value, "region_id": region["id"], "page": region["page"],
             "confidence": round(conf * region_conf, 3), "text": surface, **extra}
        positions.append(idx[s])
        if label:
            f["label"] = label
        facts.append(f)

    for d in find_dates(folded):
        is_deadline = column_is_deadline or _near_cue(folded, d["start"], d["end"])
        add("deadline" if is_deadline else "date", d["value"], d["start"], d["end"], d["conf"])
    for a in find_amounts(folded):
        value, currency = a["value"]
        extra = {"currency": currency} if currency else {}
        add("amount", value, a["start"], a["end"], a["conf"], **extra)
    return [f for _, f in sorted(zip(positions, facts), key=lambda pf: pf[0])]


def extract_entities(regions: list[dict]) -> list[dict]:
    """Facts for a whole document, in reading order. Expects cleaned regions (clean_region)."""
    facts: list[dict] = []
    header: list[str] | None = None  # first row of the current run of table rows
    prev_page = None
    for r in regions:
        if r["type"] != "table_row" or r["page"] != prev_page:
            header = None
        prev_page = r["page"]
        if r["type"] != "table_row":
            facts += _facts_in(r["text"], r)
            continue
        cells = r["text"].split(CELL_SEP)
        row_facts: list[dict] = []
        label = cells[0] if cells and not _facts_in(cells[0], r) else None
        for j, cell in enumerate(cells):
            row_facts += _facts_in(cell, r, header=header, col=j, label=label if j else None)
        if header is None and not row_facts:
            header = cells  # a row with no facts that opens a table = the header row
        facts += row_facts
    return facts

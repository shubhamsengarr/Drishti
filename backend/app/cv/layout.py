"""Group raw OCR boxes into layout regions (heading / paragraph / table_row).

Pure heuristics, no layout model:
  1. boxes -> lines, by vertical overlap
  2. lines -> cells, split at wide horizontal gaps (used to spot tables)
  3. lines -> regions, new region when the vertical gap exceeds
     LAYOUT_GAP_FACTOR * median line height, or the text size changes sharply
  4. classify each region
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from ..config import get_settings
from .ocr import OCRBox

# Layout constants (pixel-space ratios; heuristics, not deploy config)
LINE_OVERLAP_RATIO = 0.5     # min vertical overlap (vs shorter box) to share a line
CELL_GAP_FACTOR = 2.0        # horizontal gap > this * line height => separate cell
SIZE_JUMP_RATIO = 1.3        # line height ratio that forces a region split
HEADING_HEIGHT_RATIO = 1.2   # heading if its lines are this much taller than page median
HEADING_MAX_LINES = 2
HEADING_MAX_CHARS = 70
CENTER_TOLERANCE = 0.08      # |cx - 0.5| for "centered"
COLUMN_ALIGN_TOL = 0.03      # fraction of page width for matching column starts


@dataclass
class _Cell:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    conf: float


@dataclass
class _Line:
    cells: list[_Cell]
    x0: float = 0.0
    y0: float = 0.0
    x1: float = 0.0
    y1: float = 0.0
    height: float = 0.0
    table_like: bool = False
    text: str = field(default="", repr=False)

    def finalize(self) -> "_Line":
        self.cells.sort(key=lambda c: c.x0)
        self.x0 = min(c.x0 for c in self.cells)
        self.x1 = max(c.x1 for c in self.cells)
        self.y0 = min(c.y0 for c in self.cells)
        self.y1 = max(c.y1 for c in self.cells)
        self.height = statistics.median(c.y1 - c.y0 for c in self.cells)
        self.text = " ".join(c.text for c in self.cells)
        return self


def build_regions(boxes: list[OCRBox], page: int, page_size: tuple[int, int]) -> list[dict]:
    """Return regions [{id, page, type, text, bbox, conf}] for one page (bbox normalized 0-1)."""
    if not boxes:
        return []
    w, h = page_size
    cells = [_Cell(b.bbox[0] * w, b.bbox[1] * h, b.bbox[2] * w, b.bbox[3] * h, b.text, b.conf)
             for b in boxes]

    lines = _group_lines(cells)
    median_h = statistics.median(ln.height for ln in lines)
    _mark_table_lines(lines, w)
    groups = _cluster(lines, median_h)

    regions = []
    for idx, grp in enumerate(groups):
        rtype = _classify(grp, median_h, w)
        if rtype == "table_row":
            text = " | ".join(c.text for c in grp[0].cells)
        else:
            text = " ".join(ln.text for ln in grp)
        x0 = min(ln.x0 for ln in grp)
        x1 = max(ln.x1 for ln in grp)
        y0 = min(ln.y0 for ln in grp)
        y1 = max(ln.y1 for ln in grp)
        confs = [c.conf for ln in grp for c in ln.cells]
        region = {
            "id": f"p{page}_r{idx:03d}",
            "page": page,
            "type": rtype,
            "text": text,
            "bbox": [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)],
            "conf": round(sum(confs) / len(confs), 4),
            # Phase 18: each OCR box of the region with its own confidence, so a quote can be judged by the boxes it was read from
            "cells": [[c.text, round(c.conf, 3)] for ln in grp for c in ln.cells],
        }
        regions.append(region)
    return regions


def _group_lines(cells: list[_Cell]) -> list[_Line]:
    """Merge boxes into lines by vertical overlap, then split lines into cells by gap."""
    ordered = sorted(cells, key=lambda c: (c.y0 + c.y1) / 2)
    rows: list[list[_Cell]] = []
    for c in ordered:
        placed = False
        if rows:
            row = rows[-1]
            top = min(x.y0 for x in row)
            bot = max(x.y1 for x in row)
            overlap = min(bot, c.y1) - max(top, c.y0)
            if overlap > LINE_OVERLAP_RATIO * min(bot - top, c.y1 - c.y0):
                row.append(c)
                placed = True
        if not placed:
            rows.append([c])

    lines: list[_Line] = []
    for row in rows:
        row.sort(key=lambda c: c.x0)
        row_h = statistics.median(c.y1 - c.y0 for c in row)
        # Fuse neighbours closer than the cell gap into one cell (a normal text line);
        # keep wide gaps as separate cells (table columns).
        merged: list[_Cell] = [row[0]]
        for c in row[1:]:
            prev = merged[-1]
            if c.x0 - prev.x1 > CELL_GAP_FACTOR * row_h:
                merged.append(c)
            else:
                merged[-1] = _Cell(prev.x0, min(prev.y0, c.y0), max(prev.x1, c.x1),
                                   max(prev.y1, c.y1), f"{prev.text} {c.text}",
                                   (prev.conf + c.conf) / 2)
        lines.append(_Line(merged).finalize())
    lines.sort(key=lambda ln: ln.y0)
    return lines


def _mark_table_lines(lines: list[_Line], page_w: float) -> None:
    """A line is a table row if it has >=3 cells, or >=2 cells whose column starts
    line up with a neighbouring multi-cell line."""
    multi = [len(ln.cells) >= 2 for ln in lines]
    tol = COLUMN_ALIGN_TOL * page_w

    def aligned(a: _Line, b: _Line) -> bool:
        hits = sum(any(abs(ca.x0 - cb.x0) <= tol for cb in b.cells) for ca in a.cells)
        return hits >= 2

    for i, ln in enumerate(lines):
        if not multi[i]:
            continue
        if len(ln.cells) >= 3:
            ln.table_like = True
            continue
        for j in (i - 1, i + 1):
            if 0 <= j < len(lines) and multi[j] and aligned(ln, lines[j]):
                ln.table_like = True
                break


MIN_GAPS_FOR_ADAPTIVE = 8      # below this the page has too few line pairs to estimate its own spacing
WITHIN_PARAGRAPH_SHARE = 0.6   # the smallest 60% of gaps are taken as "lines inside a paragraph"


def paragraph_gap_limit(lines: list[_Line], median_h: float) -> float:
    """Gap (px) above which two consecutive lines belong to different regions.

    The old rule was a fixed fraction of the median line-box height. OCR boxes are taller than the glyphs, so for
    single-spaced prose that limit (42px on a 200dpi page) is larger than a normal paragraph gap (~25px) and whole
    pages fused into one region. Now the page's OWN within-paragraph gap is estimated (median of the smallest 60%
    of gaps between non-table lines) and a paragraph break is a gap clearly above it. Never more lenient than the
    fixed limit; falls back to it when there are too few lines to estimate."""
    s = get_settings()
    fixed = s.layout_gap_factor * median_h
    gaps = sorted(b.y0 - a.y1 for a, b in zip(lines, lines[1:]) if not a.table_like and not b.table_like)
    if len(gaps) < MIN_GAPS_FOR_ADAPTIVE:
        return fixed
    within = gaps[: max(3, int(len(gaps) * WITHIN_PARAGRAPH_SHARE))]
    return min(fixed, statistics.median(within) + s.layout_para_margin * median_h)


def _cluster(lines: list[_Line], median_h: float) -> list[list[_Line]]:
    gap_limit = paragraph_gap_limit(lines, median_h)
    groups: list[list[_Line]] = []
    for ln in lines:
        if groups:
            prev_grp = groups[-1]
            prev = prev_grp[-1]
            gap = ln.y0 - prev.y1
            size_jump = (max(ln.height, prev.height)
                         / max(min(ln.height, prev.height), 1e-6)) > SIZE_JUMP_RATIO
            same_kind = not ln.table_like and not prev.table_like
            if same_kind and gap <= gap_limit and not size_jump:
                prev_grp.append(ln)
                continue
        groups.append([ln])
    return groups


def _classify(grp: list[_Line], median_h: float, page_w: float) -> str:
    if len(grp) == 1 and grp[0].table_like:
        return "table_row"
    height = statistics.median(ln.height for ln in grp)
    text_len = sum(len(ln.text) for ln in grp)
    x0 = min(ln.x0 for ln in grp)
    x1 = max(ln.x1 for ln in grp)
    centered = abs((x0 + x1) / 2 / page_w - 0.5) <= CENTER_TOLERANCE
    if len(grp) <= HEADING_MAX_LINES and text_len <= HEADING_MAX_CHARS * len(grp):
        if height >= HEADING_HEIGHT_RATIO * median_h:
            return "heading"
        if len(grp) == 1 and centered and text_len <= HEADING_MAX_CHARS:
            return "heading"
    return "paragraph"

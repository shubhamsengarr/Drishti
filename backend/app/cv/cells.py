"""Recovering numeric table cells the default text detector does not see (Phase 16).

Measured cause of the "4 books" failure: the default EasyOCR detector (text_threshold 0.7, low_text 0.4) draws no box around a lone digit
in a table cell, or reads it at 0.16 confidence as the wrong digit ("6" -> "0"). With text_threshold 0.4, low_text 0.2, min_size 2 the same
detector finds both ("4" at 1.00, "6" at 0.78). The Phase 8 number pass cannot help: it only re-reads boxes that already exist.

The sensitive setting also invents junk on ordinary text ("=", "/", "-", "Ill"), so it is used narrowly: only on pages whose layout already
contains table rows, and only two kinds of result are accepted:
  * a NEW box (overlapping no existing box) whose text is a short number, at confidence >= 0.5, that sits BETWEEN two existing boxes of its
    row with clear space on both sides (see `is_interior_cell`): a table cell. Without this test the pass also adds the step-number badges
    and icon digits of an infographic ("5 EXECUTION AGENT"), which sit against their neighbours and distort the row grouping (measured on a
    real infographic: 3 correct answers lost); the row-number column at a table's left edge is not recovered either, by the same rule.
  * a better reading of an existing very-low-confidence short box (< 0.3, at most 3 characters) that is a short number, where the sensitive
    reading is at least 0.3 more confident
Over the ten single-page evaluation documents this adds exactly one box (the library "4") and nothing else.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
from PIL import Image

from .ocr import OCRBox, get_reader

logger = logging.getLogger(__name__)

_NUM = re.compile(r"^[0-9०-९]{1,4}(?:[.,:][0-9०-९]{1,3})?%?$")
SENSITIVE = dict(low_text=0.2, text_threshold=0.4, min_size=2)
MIN_NEW_CONF = 0.5
MIN_SIDE_GAP = 0.03        # clear space (fraction of the page width) required on BOTH sides of a recovered cell
ROW_OVERLAP = 0.5          # vertical overlap (fraction of the new box's height) for a box to count as being in the same row
LOW_CONF = 0.3
MIN_GAIN = 0.3
OVERLAP = 0.5


def _overlap(a: tuple, b: tuple) -> float:
    """Intersection area as a fraction of the SMALLER box."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: max(1e-9, (r[2] - r[0]) * (r[3] - r[1]))
    return ix * iy / min(area(a), area(b))


def is_interior_cell(rect: tuple, others: list[tuple]) -> bool:
    """True when the NEAREST existing box in `rect`'s row on its left AND the nearest on its right are each at least MIN_SIDE_GAP of the
    page width away (and both exist). A badge touching its text has a near neighbour; a table cell has space around it."""
    h = max(1e-9, rect[3] - rect[1])
    left_gap = right_gap = None
    for o in others:
        if min(rect[3], o[3]) - max(rect[1], o[1]) < ROW_OVERLAP * h:
            continue
        if o[2] <= rect[0]:
            g = rect[0] - o[2]
            left_gap = g if left_gap is None else min(left_gap, g)
        elif o[0] >= rect[2]:
            g = o[0] - rect[2]
            right_gap = g if right_gap is None else min(right_gap, g)
    return left_gap is not None and right_gap is not None and left_gap >= MIN_SIDE_GAP and right_gap >= MIN_SIDE_GAP


def recover_numeric_cells(image_path: Path, boxes: list[OCRBox], size: tuple[int, int]) -> int:
    """Edit `boxes` in place; returns the number of boxes added or corrected."""
    w, h = size
    with Image.open(image_path) as im:
        arr = np.array(im.convert("RGB"))
    existing = [(b, (b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3])) for b in boxes]
    changed = 0
    for poly, text, conf in get_reader().readtext(arr, paragraph=False, **SENSITIVE):
        text = text.strip()
        if not _NUM.match(text):
            continue
        xs, ys = [float(p[0]) for p in poly], [float(p[1]) for p in poly]
        rect = (max(0.0, min(xs) / w), max(0.0, min(ys) / h), min(1.0, max(xs) / w), min(1.0, max(ys) / h))
        hit = max(((o, _overlap(rect, r)) for o, r in existing), key=lambda t: t[1], default=(None, 0.0))
        if hit[1] < OVERLAP:
            if conf >= MIN_NEW_CONF and is_interior_cell(rect, [r for _, r in existing]):
                boxes.append(OCRBox(list(rect), text, float(conf)))
                existing.append((boxes[-1], rect))
                changed += 1
                logger.info("recovered numeric cell %r (conf %.2f)", text, conf)
        else:
            old = hit[0]
            if old.conf < LOW_CONF and len(old.text) <= 3 and conf >= old.conf + MIN_GAIN and text != old.text:
                logger.info("numeric cell %r (conf %.2f) -> %r (conf %.2f)", old.text, old.conf, text, conf)
                old.text, old.conf = text, float(conf)
                changed += 1
    return changed

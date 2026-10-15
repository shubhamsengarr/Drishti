"""EasyOCR wrapper: singleton reader (loaded once), bboxes normalized to 0-1."""
from __future__ import annotations

import logging
import re
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .. import registry
from .numeric import reconcile
from ..config import get_settings, resolve_device

logger = logging.getLogger(__name__)

_reader = None
_number_reader = None
_reader_device = "cpu"
_lock = threading.Lock()


@dataclass
class OCRBox:
    bbox: list[float]  # [x0, y0, x1, y1], normalized 0-1 (origin top-left)
    text: str
    conf: float

    def to_dict(self) -> dict:
        return asdict(self)


def get_reader():
    """Load the EasyOCR reader once (thread-safe) and return it."""
    global _reader, _reader_device
    if _reader is None:
        with _lock:
            if _reader is None:
                import easyocr

                s = get_settings()
                device = resolve_device()
                logger.info("Loading EasyOCR %s on %s ...", s.ocr_language_list, device)
                _reader = easyocr.Reader(s.ocr_language_list, gpu=(device == "cuda"),
                                       verbose=False)  # progress bar crashes on cp1252 consoles
                _reader_device = device
                registry.MODELS_LOADED["ocr"] = True
                logger.info("EasyOCR ready")
    return _reader


def get_number_reader():
    """English-only recognizer (no text detector: it only re-reads boxes the main reader already found)."""
    global _number_reader
    if _number_reader is None:
        with _lock:
            if _number_reader is None:
                import easyocr

                _number_reader = easyocr.Reader(["en"], gpu=(resolve_device() == "cuda"), verbose=False, detector=False)
    return _number_reader


def ocr_device() -> str:
    """Device the OCR reader actually runs on ("cuda"/"cpu"); loads it if needed."""
    get_reader()
    return _reader_device


def ocr_image(image_path: Path) -> tuple[list[OCRBox], tuple[int, int]]:
    """Run OCR on one page image. Returns (boxes, (width, height))."""
    reader = get_reader()
    with Image.open(image_path) as im:
        arr = np.array(im.convert("RGB"))
    h, w = arr.shape[:2]
    boxes: list[OCRBox] = []
    number_pass = get_settings().ocr_number_pass
    reconciled = 0
    for poly, text, conf in reader.readtext(arr, paragraph=False):
        text = text.strip()
        if not text:
            continue
        xs = [float(p[0]) for p in poly]
        ys = [float(p[1]) for p in poly]
        if number_pass and re.search(r"[0-9०-९]", text):
            box = [max(0, int(min(xs)) - 4), int(max(xs)) + 4, max(0, int(min(ys)) - 4), int(max(ys)) + 4]
            second = get_number_reader().recognize(arr, horizontal_list=[box], free_list=[])
            if second:
                text, n = reconcile(text, second[0][1])
                reconciled += n
        x0, x1 = max(0.0, min(xs) / w), min(1.0, max(xs) / w)
        y0, y1 = max(0.0, min(ys) / h), min(1.0, max(ys) / h)
        boxes.append(OCRBox([x0, y0, x1, y1], text, float(conf)))
    logger.info("OCR %s: %d box(es), %d number(s) corrected by the second reading", Path(image_path).name, len(boxes), reconciled)
    return boxes, (w, h)

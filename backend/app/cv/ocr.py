"""EasyOCR wrapper: singleton reader (loaded once), bboxes normalized to 0-1."""
from __future__ import annotations

import logging
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .. import registry
from ..config import get_settings, resolve_device

logger = logging.getLogger(__name__)

_reader = None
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
    for poly, text, conf in reader.readtext(arr, paragraph=False):
        text = text.strip()
        if not text:
            continue
        xs = [float(p[0]) for p in poly]
        ys = [float(p[1]) for p in poly]
        x0, x1 = max(0.0, min(xs) / w), min(1.0, max(xs) / w)
        y0, y1 = max(0.0, min(ys) / h), min(1.0, max(ys) / h)
        boxes.append(OCRBox([x0, y0, x1, y1], text, float(conf)))
    logger.info("OCR %s: %d box(es)", Path(image_path).name, len(boxes))
    return boxes, (w, h)

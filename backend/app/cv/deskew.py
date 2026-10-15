"""In-plane deskew (Phase 10).

Scope: ROTATION only. A phone photo of a page is usually also in perspective (keystone); that needs a page-corner
detector and a homography and is deliberately not attempted here. For the small-to-moderate tilt of a page photographed
roughly face-on, a single rotation is what moves the OCR's line boxes back onto a common baseline.

Method: projection-profile search on the text strokes. The page is reduced, binarised with a LOCAL threshold (so uneven
lighting and shadows do not matter), and rotated through a grid of candidate angles; the angle at which the row sums are
sharpest (text lines and table rules collapse onto few rows) is the text-line angle. A second, finer grid refines it.
The result is only applied when the sharpening over the unrotated page is clear, so a flat scan is never touched.
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..config import get_settings

logger = logging.getLogger(__name__)

WORK_SIDE = 1400


def _text_strokes(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    scale = WORK_SIDE / max(h, w)
    if scale < 1:
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 12)


def _sharpness(binary: np.ndarray, angle: float) -> float:
    h, w = binary.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rot = cv2.warpAffine(binary, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    rows = rot.sum(axis=1, dtype=np.float64)
    return float(np.sum(np.diff(rows) ** 2))


def estimate_skew(image: Image.Image, max_deg: float | None = None) -> tuple[float, float]:
    """-> (angle in degrees, sharpening). Rotate the image by +angle (counter-clockwise, as PIL does) to level its text.
    sharpening = score(best) / score(0): 1.0 means rotating does not help."""
    max_deg = max_deg or get_settings().deskew_max_deg
    binary = _text_strokes(np.array(image.convert("L")))
    coarse = np.arange(-max_deg, max_deg + 1e-9, 0.5)
    scores = [_sharpness(binary, a) for a in coarse]
    best = float(coarse[int(np.argmax(scores))])
    fine = np.arange(best - 0.5, best + 0.5 + 1e-9, 0.1)
    fscores = [_sharpness(binary, a) for a in fine]
    angle = float(fine[int(np.argmax(fscores))])
    base = _sharpness(binary, 0.0)
    return round(angle, 2), (max(fscores) / base if base > 0 else 1.0)


def deskew_image(image: Image.Image) -> tuple[Image.Image, float, float]:
    """-> (image, angle applied (0.0 if left alone), sharpening)."""
    s = get_settings()
    angle, gain = estimate_skew(image)
    if abs(angle) < s.deskew_min_deg or abs(angle) > s.deskew_max_deg or gain < s.deskew_min_gain:
        return image, 0.0, gain
    rgb = image.convert("RGB")
    border = np.concatenate([np.array(rgb)[0], np.array(rgb)[-1]]).reshape(-1, 3)
    fill = tuple(int(v) for v in np.median(border, axis=0))
    return rgb.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=fill), angle, gain


def deskew_file(path: Path) -> float:
    """Deskew a page image in place; returns the angle applied (0.0 when untouched or disabled)."""
    if not get_settings().deskew_enabled:
        return 0.0
    with Image.open(path) as im:
        im.load()
        out, angle, gain = deskew_image(im)
    if angle:
        out.save(path)
        logger.info("deskew %s: rotated %.2f deg (sharpening x%.2f)", Path(path).name, angle, gain)
    return angle

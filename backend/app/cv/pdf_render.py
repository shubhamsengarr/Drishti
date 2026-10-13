"""PDF / image -> page PNGs (PyMuPDF), capped in resolution for 4GB VRAM."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

from ..config import get_settings

logger = logging.getLogger(__name__)

PDF_SUFFIXES = {".pdf"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class PageImage:
    page: int  # 1-based
    path: Path
    width: int
    height: int


def render_document(src: Path, out_dir: Path, dpi: int | None = None,
                    max_side: int | None = None) -> list[PageImage]:
    """Render every page of `src` (PDF or image) to out_dir/page_NNN.png."""
    s = get_settings()
    dpi = dpi or s.pdf_dpi
    max_side = max_side or s.max_image_side
    src = Path(src)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = src.suffix.lower()
    if suffix in PDF_SUFFIXES:
        return _render_pdf(src, out_dir, dpi, max_side)
    if suffix in IMAGE_SUFFIXES:
        return [_render_image(src, out_dir, 1, max_side)]
    raise ValueError(f"Unsupported file type: {suffix}")


def _render_pdf(src: Path, out_dir: Path, dpi: int, max_side: int) -> list[PageImage]:
    pages: list[PageImage] = []
    with fitz.open(src) as doc:
        for i, page in enumerate(doc, start=1):
            zoom = dpi / 72.0
            longest = max(page.rect.width, page.rect.height) * zoom
            if longest > max_side:
                zoom *= max_side / longest
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            path = out_dir / f"page_{i:03d}.png"
            pix.save(path)
            pages.append(PageImage(i, path, pix.width, pix.height))
    logger.info("Rendered %d PDF page(s) from %s", len(pages), src.name)
    return pages


def _render_image(src: Path, out_dir: Path, page: int, max_side: int) -> PageImage:
    with Image.open(src) as im:
        im = im.convert("RGB")
        longest = max(im.size)
        if longest > max_side:
            scale = max_side / longest
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
        path = out_dir / f"page_{page:03d}.png"
        im.save(path)
        return PageImage(page, path, im.width, im.height)

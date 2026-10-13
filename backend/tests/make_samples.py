"""Generate synthetic 'Indian college notice' samples (Hindi + English, heading,
paragraphs, table) into backend/tests/samples/.

PIL here has no complex-text shaping (raqm), which breaks Devanagari conjuncts/matras,
so the page is laid out with PyMuPDF's HTML engine (HarfBuzz-shaped) and rasterized.

Run:  python backend/tests/make_samples.py
Produces:
  notice_en_hi.pdf  - rasterized-image-only PDF (no text layer, like a scanned PDF)
  notice_en_hi.png  - same page as a slightly degraded 'scan' image
"""
from __future__ import annotations

import io
import random
from pathlib import Path

import fitz
from PIL import Image, ImageFilter

SAMPLES = Path(__file__).parent / "samples"
FONT_DIR = Path("C:/Windows/Fonts")

CSS = """
body { font-family: nirmala; font-size: 12pt; color: #111; line-height: 1.5; }
h1 { font-size: 22pt; text-align: center; margin: 0; }
h2 { font-size: 17pt; text-align: center; margin: 0; }
p  { margin: 0; text-align: left; }
"""

TOP_HTML = """
<h1>GOVERNMENT COLLEGE OF SCIENCE, PUNE</h1>
<h1>राजकीय विज्ञान महाविद्यालय, पुणे</h1>
<h2 style="margin-top:22pt">NOTICE / सूचना</h2>
<p style="margin-top:18pt">All students of B.Sc. Semester III are hereby informed that the examination form for the
winter session must be submitted to the examination section before the due date. Late
submissions will not be accepted under any circumstances.</p>
<p style="margin-top:14pt">बी.एससी. तृतीय सेमेस्टर के सभी विद्यार्थियों को सूचित किया जाता है कि शीतकालीन सत्र का
परीक्षा फॉर्म निर्धारित तिथि से पहले परीक्षा विभाग में जमा करना अनिवार्य है। विलंब से
प्राप्त फॉर्म स्वीकार नहीं किए जाएँगे।</p>
"""

TABLE = [
    ("Fee Type / शुल्क", "Amount / राशि", "Last Date / अंतिम तिथि"),
    ("Exam Fee / परीक्षा शुल्क", "₹1200", "15 November 2025"),
    ("Late Fee / विलंब शुल्क", "₹500", "25 November 2025"),
    ("Marksheet Fee / अंकपत्र शुल्क", "₹300", "30 November 2025"),
]
COLS = [(50, 280), (300, 400), (420, 545)]  # x ranges in pt: wide gaps => table cells

BOTTOM_HTML = """
<p>For any queries, contact the Examination Section between 10:00 AM and 4:00 PM.
किसी भी प्रश्न के लिए परीक्षा विभाग से सुबह 10 बजे से शाम 4 बजे के बीच संपर्क करें।</p>
"""


def build_pdf_bytes() -> bytes:
    assert (FONT_DIR / "Nirmala.ttc").exists(), "Nirmala.ttc not found"
    arch = fitz.Archive(str(FONT_DIR))
    css = "@font-face { font-family: nirmala; src: url(Nirmala.ttc); }\n" + CSS
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    def box(rect, html):
        page.insert_htmlbox(fitz.Rect(*rect), html, css=css, archive=arch)

    box((50, 60, 545, 330), TOP_HTML)
    y = 360
    for r, row in enumerate(TABLE):
        for (x0, x1), cell in zip(COLS, row):
            cell = f"<b>{cell}</b>" if r == 0 else cell
            box((x0, y, x1, y + 26), f"<p>{cell}</p>")
        y += 34
    box((50, 520, 545, 580), BOTTOM_HTML)
    return doc.tobytes()


def degrade(img: Image.Image, seed: int = 7) -> Image.Image:
    """Make it look scanned: slight rotation, blur, off-white paper, mild noise."""
    rnd = random.Random(seed)
    img = img.convert("RGB").rotate(0.4, resample=Image.BICUBIC, expand=False, fillcolor=(244, 241, 234))
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    px = img.load()
    for _ in range(img.width * img.height // 400):
        x, y = rnd.randrange(img.width), rnd.randrange(img.height)
        v = rnd.randint(150, 230)
        px[x, y] = (v, v, v)
    return img


def main() -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    pdf_bytes = build_pdf_bytes()
    with fitz.open("pdf", pdf_bytes) as vector_pdf:
        page = vector_pdf[0]
        pix = page.get_pixmap(matrix=fitz.Matrix(200 / 72, 200 / 72), alpha=False)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
    scan = degrade(img)
    scan.save(SAMPLES / "notice_en_hi.png")

    # Image-only PDF (no text layer): embed the degraded scan as the page.
    out = fitz.open()
    page = out.new_page(width=595, height=842)
    buf = io.BytesIO()
    scan.save(buf, format="JPEG", quality=85)
    page.insert_image(page.rect, stream=buf.getvalue())
    out.save(SAMPLES / "notice_en_hi.pdf")
    print("wrote", SAMPLES / "notice_en_hi.png", "and", SAMPLES / "notice_en_hi.pdf")


if __name__ == "__main__":
    main()

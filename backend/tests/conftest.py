import os
import sys
from pathlib import Path

import pytest

# Make `backend` importable and keep consoles from choking on non-ASCII output.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTHONUTF8", "1")

SAMPLES = Path(__file__).parent / "samples"


@pytest.fixture(scope="session")
def sample_png() -> Path:
    p = SAMPLES / "notice_en_hi.png"
    if not p.exists():
        from backend.tests.make_samples import main
        main()
    return p


@pytest.fixture(scope="session")
def sample_pdf(sample_png) -> Path:
    return SAMPLES / "notice_en_hi.pdf"


@pytest.fixture(scope="session")
def ocr_reader():
    """Load the OCR singleton once for the whole test session."""
    from backend.app.cv.ocr import get_reader
    return get_reader()

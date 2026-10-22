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


@pytest.fixture(autouse=True)
def _threshold_gate_unless_the_test_is_about_phase_17(request, monkeypatch):
    """Tests written before Phase 17 exercise the reranker-threshold gate (ANSWER_GATE=threshold, the pre-Phase-17 behaviour that is kept
    behind the flag). The Phase 17 tests (test_phase17_*.py) run with the shipped default."""
    from backend.app.config import get_settings
    if "phase17" not in request.node.fspath.basename:
        monkeypatch.setattr(get_settings(), "answer_gate", "threshold")


@pytest.fixture(autouse=True)
def _isolated_groq_accounting(tmp_path, monkeypatch):
    """Token accounting and spent-quota memory must neither read nor write the developer's real usage file between tests."""
    from backend.app.llm import groq_client, usage
    monkeypatch.setattr(usage, "_file", lambda: tmp_path / "groq_usage.jsonl")
    usage.reset_for_tests()
    groq_client._exhausted.clear()
    yield
    groq_client._exhausted.clear()

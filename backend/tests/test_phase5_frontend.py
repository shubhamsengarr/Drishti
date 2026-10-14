"""Phase 5: the frontend is served from the same origin and its JS calls the real API shapes.

Browser-level behaviour (clicks, overlay pixels, zoom, mobile) is covered by
backend/tests/e2e_browser.py, which needs a running server and Edge/Chrome. These tests run
without a browser: static serving, asset references, module imports, design tokens, and a Python
replay of the requests the JS makes.
"""
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
TOKENS = {  # the design tokens the spec requires, exact values
    "--bg": "#000000", "--panel": "#0A0A0B", "--panel-2": "#0E0E10", "--paper": "#F4F1EA",
    "--paper-ink": "#1B1B1B", "--text": "#F5F5F7", "--text-2": "#A1A1A6", "--text-3": "#8E8E93",
    "--border": "#1F1F22", "--border-strong": "#2C2C2E", "--gold": "#F5A524", "--teal": "#5EEAD4",
    "--periwinkle": "#8FB0FF", "--red": "#FF6B6B", "--cite-bg": "#FFE066", "--cite-border": "#F5A524",
}


def read(*parts) -> str:
    return FRONTEND.joinpath(*parts).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def refs(html: str) -> list[str]:
    return re.findall(r'(?:href|src)="([^"#:]+?\.(?:css|js|png))"', html)


@pytest.mark.parametrize("path, marker", [("/", "Read it. Understand it."),
                                          ("/index.html", "Read it. Understand it."),
                                          ("/workspace.html", "Ask the document")])
def test_pages_are_served(client, path, marker):
    r = client.get(path)
    assert r.status_code == 200 and "text/html" in r.headers["content-type"] and marker in r.text


@pytest.mark.parametrize("page", ["index.html", "workspace.html"])
def test_every_referenced_asset_exists_and_is_served(client, page):
    found = refs(read(page))
    assert found, "page references no assets?"
    for ref in found:
        r = client.get("/" + ref)
        assert r.status_code == 200, ref
        if ref.endswith(".js"):
            assert "javascript" in r.headers["content-type"], "ES modules need a JS MIME type"


def test_es_module_imports_resolve(client):
    for js in (FRONTEND / "js").glob("*.js"):
        for target in re.findall(r"from\s+'(\./[^']+)'", js.read_text(encoding="utf-8")):
            assert (FRONTEND / "js" / target).exists(), f"{js.name} imports missing {target}"
            assert client.get("/js/" + target[2:]).status_code == 200


def test_design_tokens_exact_values():
    css = read("css", "tokens.css")
    for name, value in TOKENS.items():
        assert re.search(rf"{re.escape(name)}:\s*{value}\b", css, re.I), f"{name} should be {value}"
    for font in ("Geist", "Geist Mono", "Instrument Serif", "Noto Sans Devanagari"):
        assert font in css
    assert "999px" in css


def test_fonts_loaded_from_google_with_devanagari_on_both_pages():
    for page in ("index.html", "workspace.html"):
        html = read(page)
        assert "fonts.googleapis.com/css2" in html
        for fam in ("Geist:wght@400;500;600", "Geist+Mono", "Instrument+Serif:ital", "Noto+Sans+Devanagari"):
            assert fam in html, (page, fam)


def test_reduced_motion_and_frosted_header():
    base = read("css", "base.css")
    assert "prefers-reduced-motion: reduce" in base and "backdrop-filter: blur(16px)" in base
    assert "prefers-reduced-motion" in read("css", "landing.css")
    assert "prefers-reduced-motion" in read("js", "chat.js")


def test_scan_line_plays_once_and_reveal_uses_intersection_observer():
    css = read("css", "landing.css")
    scan_rule = re.search(r"\.scanline\s*\{[^}]*\}", css).group(0)
    assert re.search(r"animation:\s*scan\s+2s[^;]*\s1\s+forwards", scan_rule) and "infinite" not in scan_rule
    assert "IntersectionObserver" in read("js", "landing.js")


def test_landing_sections_and_no_invented_numbers():
    html = read("index.html")
    for needle in ('id="pipeline"', 'id="features"', 'id="evaluation"', 'href="workspace.html"'):
        assert needle in html
    assert html.count('<article class="step') == 6
    for tag in ("tag-cv", "tag-nlp", "tag-rag"):
        assert tag in html
    rows = re.findall(r"<tr><td>.*?</tr>", html)
    assert len(rows) == 4 and all(r.count('class="pending"') == 3 for r in rows)


def test_api_js_uses_the_real_endpoints():
    js = read("js", "api.js")
    for needle in ("'/health'", "'/upload'", "'/ask'", "/documents/${", "/pages/${"):
        assert needle in js, needle
    assert "append('file'" in js                                  # multipart field name
    routes = set(app.openapi()["paths"])
    assert {"/health", "/upload", "/ask", "/documents/{doc_id}", "/pages/{doc_id}/{page_number}.png"} <= routes


def test_api_routes_win_over_static_mount(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.post("/ask", json={"doc_id": "nope_doc", "question": "x"}).status_code == 404  # the API's 404
    pre = client.options("/ask", headers={"Origin": "http://x.test", "Access-Control-Request-Method": "POST"})
    assert pre.headers["access-control-allow-origin"] == "*"


def test_workspace_wiring_replay(client, sample_png, ocr_reader):
    """Replay what workspace.js does: upload -> checklist/facts/page -> reload -> ask (refused)."""
    with open(sample_png, "rb") as f:
        doc = client.post("/upload", files={"file": ("notice_en_hi.png", f, "image/png")}).json()
    assert doc["stages"] == {"ocr": "done", "nlp": "done", "indexed": "done"}       # drives the checklist
    assert doc["regions_count"] > 0 and all({"type", "value"} <= set(e) for e in doc["entities"])
    page = doc["pages"][0]
    img = client.get(f"/pages/{doc['doc_id']}/{page['page']}.png")                    # viewer.js pageUrl()
    assert img.status_code == 200 and img.headers["content-type"] == "image/png"
    assert client.get(f"/documents/{doc['doc_id']}").json()["doc_id"] == doc["doc_id"]  # reload path
    r = client.post("/ask", json={"doc_id": doc["doc_id"], "question": "hostel curfew timing"}).json()
    assert r["refused"] is True and r["source"] is None and r["retrieved_passages"]     # red state in chat.js
    assert all(isinstance(p["score"], (int, float)) and len(p["bbox"]) == 4 for p in r["retrieved_passages"])
    assert isinstance(client.get("/health").json()["refusal_threshold"], (int, float))  # tick on the bars

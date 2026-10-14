"""Phase 5 (reference-design port): the frontend is served from the same origin, the approved reference
CSS is ported verbatim, the landing page stays illustrative, and the workspace JS calls the real API.

Browser-level behaviour (clicks, overlay pixels, scroll-driven animation, zoom, mobile) is covered by
backend/tests/e2e_browser.py, which needs a running server and Edge/Chrome. These tests need no browser.
"""
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "frontend"
REFERENCE = ROOT / "design_reference"
TOKENS = {  # design tokens, exact values
    "--bg": "#000000", "--panel": "#0A0A0B", "--panel-2": "#0E0E10", "--paper": "#F4F1EA",
    "--paper-ink": "#1B1B1B", "--text": "#F5F5F7", "--text-2": "#A1A1A6", "--text-3": "#8E8E93",
    "--border": "#1F1F22", "--border-strong": "#2C2C2E", "--accent": "#F5A524", "--gold": "#F5A524",
    "--teal": "#5EEAD4", "--periwinkle": "#8FB0FF", "--red": "#FF6B6B", "--cite-bg": "#FFE066",
    "--cite-border": "#F5A524",
}


def read(*parts) -> str:
    return FRONTEND.joinpath(*parts).read_text(encoding="utf-8")


def reference_style(name: str) -> str:
    html = REFERENCE.joinpath(name).read_text(encoding="utf-8")
    return re.search(r"<style>\n(.*?)</style>", html, re.S).group(1)


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def refs(html: str) -> list[str]:
    return re.findall(r'(?:href|src)="([^"#:]+?\.(?:css|js|png))"', html)


@pytest.mark.parametrize("path, marker", [("/", "Read it."), ("/index.html", "Understand it."),
                                          ("/workspace.html", "Try a question")])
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


# ------------------------------------------------------------------ fidelity to the reference
def test_reference_css_ported_verbatim():
    assert read("css", "landing.css") == reference_style("Main.reference.html")
    ws = read("css", "workspace.css")
    assert ws.startswith(reference_style("App.reference.html")), "reference block must come first, unmodified"
    assert "INTEGRATION ADDITIONS" in ws[len(reference_style("App.reference.html")):]   # additions are separated and labelled


def test_no_canvas_runtime_syntax_left_in_the_pages():
    for page in ("index.html", "workspace.html"):
        html = read(page)
        for leftover in ("{{", "<sc-if", "<sc-for", "text/x-dc", "DCLogic", "renderVals", ".dc.html"):
            assert leftover not in html, f"{page} still contains {leftover!r}"


def test_internal_links_translated():
    idx, ws = read("index.html"), read("workspace.html")
    assert idx.count('href="workspace.html"') >= 3 and 'href="index.html"' in ws
    assert 'href="#story"' in idx and 'href="#evaluation"' in idx


def test_landing_keeps_every_designed_section_and_effect():
    html, css = read("index.html"), read("css", "landing.css")
    for sid in ("top", "story", "languages", "architecture", "retrieval", "features", "evaluation", "showcase"):
        assert f'id="{sid}"' in html, sid
    for cls in ("tilt", "marquee", "bigmarq", "orbit", "counter", "traveler", "scanonce", "topprog", "ctaring", "arch"):
        assert f'class="{cls}' in html or f" {cls}" in html or f'"{cls}"' in html, cls
    # scroll-driven animation is progressive enhancement, with the reference's fallbacks intact
    assert "@supports (animation-timeline: view())" in css
    assert "@media (prefers-reduced-motion: reduce)" in css and "@media (min-height:3001px)" in css
    once = re.search(r"\.scanonce\{[^}]*\}", css).group(0)
    assert "infinite" not in once                                  # plays once, not looping


def test_landing_is_illustrative_not_wired_to_the_api():
    assert "api.js" not in read("index.html") and "fetch(" not in read("js", "landing.js")
    assert "Pending: no figures are shown until the Phase 6 evaluation has produced them." in read("index.html")


def _evaluation_section() -> str:
    html = read("index.html")
    return html[html.index('<section id="evaluation"'):html.index("<!-- SHOWCASE -->")]


def test_evaluation_section_shows_no_fabricated_numbers():
    """Until Phase 6 has really measured something, the section must show 'pending', never figures."""
    ev = _evaluation_section()
    text = re.sub(r"<[^>]+>", " ", ev)
    for label in ("BM25", "E5", "@5", "Phase 6"):          # names/definitions, not results
        text = text.replace(label, " ")
    assert not re.search(r"\d", text), f"numbers in the evaluation section: {re.findall(r'.{0,15}\d.{0,15}', text)}"
    assert "%" not in text and "pts" not in text and "questions" not in text
    for invented in ("+29", "22", "0.91", "0.83", "87%", "58%", "BEST"):
        assert invented not in re.sub(r"<[^>]+>", " ", ev).replace("BEST MATCH", ""), invented
    # structure of the design is intact: 3 headline cards + 4 method cards x 3 metrics = 15 pending values
    assert ev.count("data-pending") == 15 and ev.count('class="ebar"') == 12
    assert all(w == "0" for w in re.findall(r'class="ebar" style="height:8px;border-radius:4px;width:(\d+)%', ev))
    for method in ("Keyword only", "Dense embeddings", "Hybrid", "Hybrid + reranker"):
        assert method in ev


def test_architecture_lists_the_tools_the_backend_really_runs():
    html = read("index.html")
    assert "EasyOCR · Hindi + English" in html
    assert "Heuristic layout clustering · vertical-gap grouping" in html
    assert "PaddleOCR" not in html and "LayoutParser" not in html and "PP-Structure" not in html


def test_footer_credits():
    footer = read("index.html").split("<footer")[1]
    assert "Shubham Sengar (23CSU408) · Avijal Lakhera (23CSU412) · Ritik Yadav (23CSU422)" in footer
    assert "The NorthCap University · 4th Year, Semester 7 · 2026" in footer
    assert "[Team names]" not in footer and "[College name]" not in footer


def test_design_tokens_exact_values():
    css = read("css", "tokens.css")
    for name, value in TOKENS.items():
        assert re.search(rf"{re.escape(name)}:\s*{value}\b", css, re.I), f"{name} should be {value}"


def test_fonts_loaded_from_google_with_devanagari_on_both_pages():
    for page in ("index.html", "workspace.html"):
        html = read(page)
        assert "fonts.googleapis.com/css2" in html
        for fam in ("Geist:wght@300;400;500;600;700", "Geist+Mono", "Instrument+Serif:ital",
                    "Tiro+Devanagari+Hindi", "Noto+Sans+Devanagari"):
            assert fam in html, (page, fam)


def test_frosted_header_and_reduced_motion():
    for page in ("index.html", "workspace.html"):
        assert "backdrop-filter:saturate(180%) blur(20px)" in read(page)
    assert "prefers-reduced-motion: reduce" in read("css", "workspace.css")
    assert "prefers-reduced-motion" in read("js", "viewer.js")


# ------------------------------------------------------------------ workspace stays real
def test_workspace_has_no_fabricated_data():
    """The reference's canned Q object / fee-notice.pdf / fake facts must not survive in the real page."""
    html, js = read("workspace.html"), "".join(p.read_text(encoding="utf-8") for p in (FRONTEND / "js").glob("*.js"))
    for fake in ("fee-notice.pdf", "15 Nov 2026", "Illustrative relevance scores", "dateBg", "citeDate"):
        assert fake not in html and fake not in js, fake
    for real in ("/ask", "/upload", "/documents/", "/pages/"):
        assert real in read("js", "api.js")


def test_api_js_uses_the_real_endpoints():
    js = read("js", "api.js")
    for needle in ("'/health'", "'/upload'", "'/ask'", "/documents/${", "/pages/${"):
        assert needle in js, needle
    assert "append('file'" in js
    routes = set(app.openapi()["paths"])
    assert {"/health", "/upload", "/ask", "/documents/{doc_id}", "/pages/{doc_id}/{page_number}.png"} <= routes
    assert "regions" in app.openapi()["components"]["schemas"]["DocumentSummary"]["properties"]


def test_api_routes_win_over_static_mount(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.post("/ask", json={"doc_id": "nope_doc", "question": "x"}).status_code == 404
    pre = client.options("/ask", headers={"Origin": "http://x.test", "Access-Control-Request-Method": "POST"})
    assert pre.headers["access-control-allow-origin"] == "*"


def test_workspace_wiring_replay(client, sample_png, ocr_reader):
    """Replay what workspace.js does: upload -> checklist/facts/regions/page -> reload -> ask (refused)."""
    with open(sample_png, "rb") as f:
        doc = client.post("/upload", files={"file": ("notice_en_hi.png", f, "image/png")}).json()
    assert doc["stages"] == {"ocr": "done", "nlp": "done", "indexed": "done"}
    assert doc["regions_count"] > 0 and len(doc["regions"]) == doc["regions_count"]
    assert all({"id", "page", "type", "bbox"} <= set(r) and len(r["bbox"]) == 4 for r in doc["regions"])
    assert {r["type"] for r in doc["regions"]} >= {"heading", "paragraph", "table_row"}   # what the viewer outlines
    assert all({"type", "value"} <= set(e) for e in doc["entities"])
    page = doc["pages"][0]
    img = client.get(f"/pages/{doc['doc_id']}/{page['page']}.png")
    assert img.status_code == 200 and img.headers["content-type"] == "image/png"
    again = client.get(f"/documents/{doc['doc_id']}").json()
    assert again["doc_id"] == doc["doc_id"] and again["regions"] == doc["regions"]          # reload path keeps regions
    r = client.post("/ask", json={"doc_id": doc["doc_id"], "question": "hostel curfew timing"}).json()
    assert r["refused"] is True and r["source"] is None and r["retrieved_passages"]
    assert all(isinstance(p["score"], (int, float)) and len(p["bbox"]) == 4 for p in r["retrieved_passages"])
    assert isinstance(client.get("/health").json()["refusal_threshold"], (int, float))

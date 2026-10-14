"""End-to-end check of the real frontend in a real browser (Edge/Chrome via Playwright).

NOT a pytest test (needs a running server + a browser). Run:
    uvicorn backend.app.main:app --port 8000          # in one terminal
    python backend/tests/e2e_browser.py [out_dir]       # in another

Drives the same clicks a person would: landing page -> workspace -> upload the sample -> ask three
questions -> zoom -> mobile layout. Fails loudly on console errors / failed requests and checks
that the highlight overlay sits on the right pixels. Screenshots go to out_dir.
"""
import json
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = "http://localhost:8000"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "e2e_shots")
OUT.mkdir(parents=True, exist_ok=True)
problems: list[str] = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        problems.append(msg)


def main():
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="msedge", headless=True)
        except Exception:
            browser = p.chromium.launch(channel="chrome", headless=True)
        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        page = ctx.new_page()
        console_errors, failed = [], []
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" and not simulating["on"] else None)
        page.on("pageerror", lambda e: console_errors.append(f"pageerror: {e}"))
        simulating = {"on": False}   # deliberate 502 / aborted requests below must not count as failures
        page.on("response", lambda r: failed.append(f"{r.status} {r.url}") if r.status >= 400 and not simulating["on"] else None)
        api_calls = []
        page.on("request", lambda r: api_calls.append(f"{r.method} {r.url.replace(BASE, '')}")
                if re.search(r"/(upload|ask|health|documents|pages)", r.url) else None)

        print("== landing")
        page.goto(BASE + "/")
        page.wait_for_timeout(3600)       # let the one-shot scan line + highlight play
        page.screenshot(path=OUT / "01_landing_top.png")
        check("Read it. Understand it." in page.inner_text("h1"), "hero headline rendered")
        fonts = page.evaluate("() => [...document.fonts].filter(f => f.status === 'loaded').map(f => f.family)")
        check(any("Noto Sans Devanagari" in f for f in fonts), f"Noto Sans Devanagari loaded ({sorted(set(fonts))})")
        for y in (900, 1800, 2700, 3600):
            page.evaluate(f"window.scrollTo(0, {y})")
            page.wait_for_timeout(900)
        page.evaluate("window.scrollTo(0, 0)")
        page.screenshot(path=OUT / "02_landing_full.png", full_page=True)
        check(page.locator(".reveal:not(.in)").count() == 0, "all scroll-reveal sections became visible")
        check(page.locator("a[href='workspace.html']").first.is_visible(), "'Try it live' links to workspace")

        print("== workspace: upload the sample")
        page.goto(BASE + "/workspace.html")
        page.wait_for_selector("#apiDot.ok", timeout=10000)
        check("GPU" in page.inner_text("#apiText"), f"status pill: {page.inner_text('#apiText')!r}")
        page.screenshot(path=OUT / "03_workspace_empty.png")
        with page.expect_response(lambda r: r.url.endswith("/upload"), timeout=120000) as up:
            page.click("#sampleBtn2")
        doc = up.value.json()
        page.wait_for_selector("#pageImg[src]")
        page.wait_for_function("document.querySelector('#pageImg').naturalWidth > 0")
        check(doc["stages"] == {"ocr": "done", "nlp": "done", "indexed": "done"}, f"/upload stages {doc['stages']}")
        check(page.locator(".check.done").count() == 6, "all 6 checklist items lit from the real response")
        check(page.locator("#viewerEmpty").is_hidden() and page.locator("#stage").is_visible(), "empty-state hidden once a page is loaded")
        rows = page.locator("#facts tbody tr")
        check(rows.count() == len(doc["entities"]) == 6, f"facts table has {rows.count()} rows from real entities")
        check("₹1,200" in page.inner_text("#facts"), "amount formatted from entity value 1200")
        check(page.locator("#docList .doc.active").count() == 1, "document appears in the list")
        page.screenshot(path=OUT / "04_workspace_uploaded.png")

        print("== workspace: ask the three real questions")

        def ask(q, shot):
            with page.expect_response(lambda r: r.url.endswith("/ask"), timeout=60000) as r:
                page.fill("#question", q)
                page.press("#question", "Enter")
            body = r.value.json()
            page.wait_for_function("!document.querySelector('.dots')", timeout=15000)
            page.wait_for_timeout(1800)   # typewriter + bar animation
            page.screenshot(path=OUT / shot)
            return body

        img_box = lambda: page.eval_on_selector("#pageImg", "e => ({w: e.clientWidth, h: e.clientHeight})")

        a1 = ask("pariksha shulk kitna hai", "05_ask_hinglish.png")
        print("   answer:", a1["answer"])
        check(a1["route"] == "hybrid+rerank->llm" and not a1["refused"], "hinglish: answered")
        check("1200" in a1["answer"], "hinglish answer mentions 1200")
        check(page.locator("#hl").is_visible(), "hinglish: cited highlight visible")
        hl = page.eval_on_selector("#hl", "e => ({l: e.offsetLeft, t: e.offsetTop, w: e.offsetWidth, h: e.offsetHeight})")
        d = img_box()
        x0, y0, x1, y1 = a1["source"]["bbox"]
        check(abs(hl["l"] - (x0 * d["w"] - 3)) < 2 and abs(hl["t"] - (y0 * d["h"] - 3)) < 2
              and abs(hl["w"] - ((x1 - x0) * d["w"] + 6)) < 2 and abs(hl["h"] - ((y1 - y0) * d["h"] + 6)) < 2,
              f"overlay pixels {hl} match normalized bbox x displayed size {d}")
        check(page.locator(".pass").count() == len(a1["retrieved_passages"]), "relevance bars: one per passage")
        widths = page.eval_on_selector_all(".bubble-a:last-of-type .bar > i, .msg:last-child .bar > i", "els => els.map(e => parseFloat(e.style.width))")
        check(widths and widths == sorted(widths, reverse=True), f"bar widths follow score order {widths}")
        bg = page.eval_on_selector("#hl", "e => getComputedStyle(e).borderTopColor")
        check(bg == "rgb(245, 165, 36)", f"highlight border is gold ({bg})")

        # zoom: overlay must follow the image
        page.click("#zoomIn")
        page.click("#zoomIn")
        page.wait_for_timeout(400)
        d2 = img_box()
        hl2 = page.eval_on_selector("#hl", "e => ({l: e.offsetLeft, w: e.offsetWidth})")
        check(d2["w"] > d["w"] and abs(hl2["l"] - (x0 * d2["w"] - 3)) < 2, f"zoom: image {d['w']}->{d2['w']}px, overlay re-placed")
        page.screenshot(path=OUT / "06_zoomed.png")
        page.click("#zoomFit")

        a2 = ask("What is the late fee?", "07_ask_english.png")
        print("   answer:", a2["answer"])
        check("500" in a2["answer"] and a2["query_language"] == "en", "english: answered with 500")
        hl3 = page.eval_on_selector("#hl", "e => e.offsetTop")
        check(abs(hl3 - (a2["source"]["bbox"][1] * img_box()["h"] - 3)) < 2, "english: highlight moved to the Late Fee row")

        a3 = ask("hostel curfew timing", "08_ask_refused.png")
        print("   answer:", a3["answer"])
        check(a3["refused"] and a3["route"] == "refused" and a3["source"] is None, "irrelevant: refused, source null")
        check(page.locator("#hl").is_hidden() and page.locator("#noMatch").is_visible(), "refused: no highlight, red 'no matching region' shown")
        check(page.locator(".bubble-a.refused").count() == 1, "refused bubble uses the red style")

        print("== error handling: server error shows a message, not a hang")
        simulating["on"] = True
        page.route("**/ask", lambda route: route.fulfill(status=502, content_type="application/json", body=json.dumps({
            "error": {"code": "timeout", "message": "Groq unavailable after 3 attempt(s): APITimeoutError"},
            "answer": "", "source": None, "rerank_score": 1.8, "refused": False, "query_language": "en",
            "route": "hybrid+rerank->llm_error", "retrieved_passages": a1["retrieved_passages"]})))
        page.fill("#question", "simulated failure")
        page.press("#question", "Enter")
        page.wait_for_selector(".bubble-a.error")
        check("Groq unavailable" in page.inner_text(".bubble-a.error") and not page.locator("#question").is_disabled(),
              "502 -> readable error bubble, input usable again")
        page.screenshot(path=OUT / "09_error_502.png")
        page.unroute("**/ask")
        page.route("**/ask", lambda route: route.abort())
        page.fill("#question", "offline")
        page.press("#question", "Enter")
        page.wait_for_function("document.querySelectorAll('.bubble-a.error').length === 2")
        check("Can't reach" in page.locator(".bubble-a.error").last.inner_text(), "network failure -> clear message")
        page.unroute("**/ask")
        simulating["on"] = False

        print("== reload keeps the document")
        page.reload()
        page.wait_for_function("document.querySelector('#pageImg').naturalWidth > 0", timeout=10000)
        check(page.locator("#docList .doc.active").count() == 1 and page.locator(".check.done").count() == 6,
              "after reload the active document + checklist are restored (localStorage + /documents)")

        print("== mobile layout")
        m = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2)
        mp = m.new_page()
        mp.goto(BASE + "/")
        mp.wait_for_timeout(2500)
        mp.screenshot(path=OUT / "10_mobile_landing.png")
        check(mp.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "landing: no horizontal scroll at 390px")
        mp.goto(BASE + "/workspace.html")
        mp.wait_for_timeout(1200)
        mp.screenshot(path=OUT / "11_mobile_workspace.png", full_page=True)
        cols = mp.eval_on_selector_all(".ws > .col", "els => els.map(e => e.getBoundingClientRect().top)")
        check(cols == sorted(cols) and len(set(cols)) == 3, "workspace stacks to one column at 390px")
        check(mp.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "workspace: no horizontal scroll at 390px")

        check(not failed, f"no failed HTTP requests {failed}")
        check(not console_errors, f"no console errors {console_errors}")
        print("API calls the page made:", sorted(set(api_calls)))
        browser.close()
    print("\nRESULT:", "ALL OK" if not problems else f"{len(problems)} problem(s): {problems}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()

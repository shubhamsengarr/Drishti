"""End-to-end check of the real frontend in a real browser (Edge/Chrome via Playwright).

NOT a pytest test (needs a running server + a browser). Run:
    uvicorn backend.app.main:app --port 8000          # in one terminal
    python backend/tests/e2e_browser.py [out_dir]       # in another

Drives the same clicks a person would on the reference-styled pages: landing (tabs, scroll-driven
story) -> workspace -> upload the sample -> ask the real questions -> zoom -> errors -> reload ->
mobile. Fails on console errors / failed requests and checks the highlight overlay's pixels.
Screenshots go to out_dir.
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
        console_errors, failed, api_calls = [], [], []
        simulating = {"on": False}   # deliberate 502 / aborted requests below must not count as failures
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" and not simulating["on"] else None)
        page.on("pageerror", lambda e: console_errors.append(f"pageerror: {e}"))
        page.on("response", lambda r: failed.append(f"{r.status} {r.url}") if r.status >= 400 and not simulating["on"] else None)
        page.on("request", lambda r: api_calls.append(f"{r.method} {r.url.replace(BASE, '')}")
                if re.search(r"/(upload|ask|health|documents|pages)", r.url) else None)

        # ------------------------------------------------------------------ landing
        print("== landing (reference design)")
        page.goto(BASE + "/")
        page.wait_for_timeout(2600)       # hero entry animations + shine
        page.screenshot(path=OUT / "01_landing_hero.png")
        h1 = page.inner_text("h1")
        check("Read it." in h1 and "Understand it." in h1 and "Ask it anything." in h1, "hero headline (3 lines) rendered")
        fonts = page.evaluate("() => [...document.fonts].filter(f => f.status === 'loaded').map(f => f.family)")
        for fam in ("Geist", "Geist Mono", "Instrument Serif", "Noto Sans Devanagari", "Tiro Devanagari Hindi"):
            check(any(fam in f for f in fonts), f"font loaded: {fam}")
        check(page.evaluate("CSS.supports('animation-timeline: view()')"), "browser supports scroll-driven animations")
        story_h = page.eval_on_selector("#story", "e => e.getBoundingClientRect().height")
        check(story_h > 2000, f"pinned story section is tall enough to scroll through ({story_h:.0f}px)")
        check(page.locator("a[href='workspace.html']").count() >= 3, "CTAs link to workspace.html")
        check(page.locator("a[href*='.dc.html']").count() == 0, "no leftover App.dc.html / Main.dc.html links")
        check(page.evaluate("document.querySelector('.topprog')") is not None, "scroll progress bar present")

        story_top = page.evaluate("document.querySelector('#story').getBoundingClientRect().top + scrollY")
        for name, y in (("02_scroll_marquee", 900), ("03_story_start", story_top + 80), ("04_story_mid", story_top + 1000),
                        ("05_story_end", story_top + 1900), ("06_statement", story_top + 2700),
                        ("07_architecture", story_top + 3600)):
            page.evaluate(f"window.scrollTo(0, {y})")
            page.wait_for_timeout(700)
            page.screenshot(path=OUT / f"{name}.png")
        for sec, name in (("#languages", "08_languages"), ("#features", "09_features"), ("#evaluation", "10_evaluation"),
                          ("#showcase", "11_showcase")):
            page.evaluate(f"document.querySelector('{sec}').scrollIntoView()")
            page.wait_for_timeout(900)
            page.screenshot(path=OUT / f"{name}.png")

        # language-switcher demo (illustrative, scripted - per the design README)
        page.evaluate("document.querySelector('#languages').scrollIntoView()")
        page.click("button[data-lang='english']")
        check("last date for fee payment" in page.inner_text("#langA").lower(), "language tab: English answer shown")
        check(page.inner_text("#langRoute") == "English → English", "language tab: route pill updates")
        page.click("button[data-lang='hindi']")
        check(page.inner_text("#langRoute") == "Hindi → Hindi", "language tab: Hindi route")
        # showcase tabs
        page.click("button[data-sample='s3']")
        check(page.locator(".sample[data-sample='s3']").is_visible() and page.locator(".sample[data-sample='s1']").is_hidden(),
              "showcase tab: trick-question sample swaps in")
        check("could not find" in page.inner_text(".sample[data-sample='s3']"), "showcase s3 shows the refusal")
        page.wait_for_timeout(2800)
        page.screenshot(path=OUT / "12_showcase_refusal.png")
        page.click("button[data-sample='s2']")
        check(page.locator(".sample[data-sample='s2']").is_visible(), "showcase tab: Hindi circular sample")
        page.evaluate("document.querySelector('.ctaring').scrollIntoView({block:'center'})")
        page.wait_for_timeout(1200)
        page.screenshot(path=OUT / "13_cta_orbit.png")

        # ------------------------------------------------------------------ workspace
        print("== workspace: upload the sample")
        page.goto(BASE + "/workspace.html")
        page.wait_for_function("document.querySelector('#apiText').textContent.includes('Groq')", timeout=10000)
        check(page.inner_text("#apiText") == "Groq · connected", f"status pill: {page.inner_text('#apiText')!r}")
        check("GPU" in page.get_attribute("#statusPill", "title"), f"status tooltip: {page.get_attribute('#statusPill', 'title')!r}")
        page.wait_for_timeout(1600)
        page.screenshot(path=OUT / "20_workspace_empty.png")
        with page.expect_response(lambda r: r.url.endswith("/upload"), timeout=120000) as up:
            page.click("#sampleBtn2")
        doc = up.value.json()
        page.wait_for_function("document.querySelector('#pageImg').naturalWidth > 0")
        page.wait_for_timeout(1800)
        check(doc["stages"] == {"ocr": "done", "nlp": "done", "indexed": "done"}, f"/upload stages {doc['stages']}")
        check(len(doc["regions"]) == doc["regions_count"] == 8, "/upload returns the layout regions")
        check(page.locator("#checks .chk").count() == 6, "all 6 checklist items lit from the real response")
        check(page.locator("#viewerEmpty").is_hidden() and page.locator("#pageScroll").is_visible(), "empty state hidden once a page is loaded")
        check(page.locator("#facts > div").count() == len(doc["entities"]) == 6, "facts rows come from the real entities")
        check("₹1,200" in page.inner_text("#facts") and "15 Nov 2025" in page.inner_text("#facts"), "amount + date formatted from real values")
        check(page.locator("#docList .docrow").count() == 1 and "notice_en_hi.png" in page.inner_text("#docList"), "document card in the list")
        check(page.inner_text("#docName") == "notice_en_hi.png", "header shows the active filename")
        dashed = page.locator(".rbox.dash").count()
        check(dashed == 8, f"dashed teal outlines drawn for the {dashed} real layout regions")
        check(page.locator(".rbox.dash .rtag").first.inner_text() in ("heading", "paragraph"), "region type labels (heading / paragraph)")
        check(page.locator(".thumb").count() == doc["page_count"] and "Page 1 of 1" in page.inner_text("#pageLabel"), "page thumbnail strip + 'Page 1 of 1'")
        page.screenshot(path=OUT / "21_workspace_uploaded.png")

        print("== workspace: ask the real questions")
        img_box = lambda: page.eval_on_selector("#pageImg", "e => ({w: e.clientWidth, h: e.clientHeight})")

        def ask(q, shot, via=None):
            with page.expect_response(lambda r: r.url.endswith("/ask"), timeout=60000) as r:
                if via:
                    page.click(via)
                else:
                    page.fill("#question", q)
                    page.press("#question", "Enter")
            body = r.value.json()
            page.wait_for_function("document.querySelectorAll('.xans[aria-label=Thinking]').length === 0", timeout=15000)
            page.wait_for_timeout(3200)   # typeonce + pop + bar animations
            page.screenshot(path=OUT / shot)
            return body

        a1 = ask("pariksha shulk kitna hai", "22_ask_hinglish.png")
        print("   answer:", a1["answer"])
        check(a1["route"] == "hybrid+rerank->llm" and not a1["refused"] and "1200" in a1["answer"], "hinglish: answered, mentions 1200")
        last = ".xq:last-child"
        check("Hinglish · detected" in page.inner_text(f"{last} .xlang"), "language label: 'Hinglish · detected'")
        check(page.locator(f"{last} .typeonce").count() == 1 and page.locator(f"{last} .caret").count() == 1, "typeonce + caret answer (reference markup)")
        check("Hinglish → Hindi" in page.inner_text(last) and "cited · page 1" in page.inner_text(last), "tag + route pills")
        check(page.locator(".rbox.cited").is_visible(), "cited highlight visible")
        cited = page.eval_on_selector(".rbox.cited", "e => ({l: e.offsetLeft, t: e.offsetTop, w: e.offsetWidth, h: e.offsetHeight})")
        d = img_box()
        x0, y0, x1, y1 = a1["source"]["bbox"]
        check(abs(cited["l"] - (x0 * d["w"] - 3)) < 2 and abs(cited["t"] - (y0 * d["h"] - 3)) < 2
              and abs(cited["w"] - ((x1 - x0) * d["w"] + 6)) < 2 and abs(cited["h"] - ((y1 - y0) * d["h"] + 6)) < 2,
              f"overlay pixels {cited} match normalized bbox x displayed size {d}")
        bg = page.eval_on_selector(".rbox.cited", "e => [getComputedStyle(e).backgroundColor, getComputedStyle(e).outlineColor, getComputedStyle(e).outlineStyle]")
        check(bg == ["rgb(255, 224, 102)", "rgb(245, 165, 36)", "solid"], f"highlight = #FFE066 fill + gold solid outline {bg}")
        check(page.locator(".citebadge").is_visible() and "cited · page 1" in page.inner_text(".citebadge"), "'cited' pill above the region")
        check(page.locator(f"{last} .pcard").count() == len(a1["retrieved_passages"]), "one passage card per retrieved passage")
        widths = page.eval_on_selector_all(f"{last} .pcard .bar", "els => els.map(e => parseFloat(e.style.width))")
        check(widths and widths == sorted(widths, reverse=True), f"relevance bar widths follow the real score order {widths}")
        top_border = page.eval_on_selector(f"{last} .pcard", "e => getComputedStyle(e).borderTopColor")
        check(top_border == "rgb(245, 165, 36)", "top passage has the accent border (reference)")
        check(page.locator(f"{last} .cite").count() >= 1, "[1] rendered as a clickable citation chip")
        page.click(f"{last} .cite")
        check(page.locator(".rbox.preview").is_visible(), "clicking a citation chip previews that passage's region")

        page.click("#zoomIn")
        page.click("#zoomIn")
        page.wait_for_timeout(500)
        d2 = img_box()
        c2 = page.eval_on_selector(".rbox.cited", "e => e.offsetLeft")
        check(d2["w"] > d["w"] and abs(c2 - (x0 * d2["w"] - 3)) < 2, f"zoom: image {d['w']}->{d2['w']}px and overlay re-placed")
        page.screenshot(path=OUT / "23_zoomed.png")
        page.click("#zoomLabel")
        page.wait_for_timeout(400)
        check(page.inner_text("#zoomLabel") == "100%", "click on the % label resets zoom")

        a2 = ask("What is the late fee?", "24_ask_english.png", via="#chips button:nth-child(2)")
        print("   answer:", a2["answer"])
        check("500" in a2["answer"] and a2["query_language"] == "en", "english chip: real /ask answered with 500")
        chip_bg = page.eval_on_selector("#chips button:nth-child(2)", "e => getComputedStyle(e).backgroundColor")
        check(chip_bg == "rgb(245, 245, 247)", "active chip is white-on-black like the reference")
        hl3 = page.eval_on_selector(".rbox.cited", "e => e.offsetTop")
        check(abs(hl3 - (a2["source"]["bbox"][1] * img_box()["h"] - 3)) < 2, "english: highlight moved to the Late Fee row")
        check(page.locator(".xq").count() == 2, "history kept: two exchanges stacked")

        a3 = ask("hostel curfew timing", "25_ask_refused.png", via="#chips button:nth-child(3)")
        print("   answer:", a3["answer"])
        check(a3["refused"] and a3["route"] == "refused" and a3["source"] is None, "curfew chip: refused, source null")
        check(page.locator(".rbox.cited").is_hidden() and page.locator("#noMatch").is_visible(), "refused: no highlight, red 'NO MATCHING REGION' pill")
        pill = page.eval_on_selector("#noMatch > div", "e => { const r = e.getBoundingClientRect(), w = document.querySelector('#pageWrap').getBoundingClientRect(); return [Math.round(r.left + r.width / 2), Math.round(w.left + w.width / 2)]; }")
        check("NO MATCHING REGION" in page.inner_text("#noMatch") and abs(pill[0] - pill[1]) <= 2, f"pill text matches the reference and is centred over the page {pill}")
        border = page.eval_on_selector(f"{last} .xans", "e => getComputedStyle(e).borderTopColor")
        check(border == "rgb(255, 107, 107)", "refused answer bubble has the red border")
        check("refused · below threshold" in page.inner_text(last) and "all below the relevance threshold" in page.inner_text(last),
              "refusal tag + red legend (reference)")

        print("== error handling: server error shows a message, not a hang")
        simulating["on"] = True
        page.route("**/ask", lambda route: route.fulfill(status=502, content_type="application/json", body=json.dumps({
            "error": {"code": "timeout", "message": "Groq unavailable after 3 attempt(s): APITimeoutError"},
            "answer": "", "source": None, "rerank_score": 1.8, "refused": False, "query_language": "en",
            "route": "hybrid+rerank->llm_error", "retrieved_passages": a1["retrieved_passages"]})))
        page.fill("#question", "simulated failure")
        page.press("#question", "Enter")
        page.wait_for_function("document.querySelectorAll('.xq').length === 4")
        page.wait_for_timeout(2600)
        err = page.inner_text(".xq:last-child")
        check("Groq unavailable" in err and "HTTP 502 · timeout" in err and not page.locator("#question").is_disabled(),
              "502 -> readable error bubble with code, input usable again")
        check(page.locator(".xq:last-child .pcard").count() == len(a1["retrieved_passages"]), "502 still shows the retrieved passages")
        page.screenshot(path=OUT / "26_error_502.png")
        page.unroute("**/ask")
        page.route("**/ask", lambda route: route.abort())
        page.fill("#question", "offline")
        page.press("#question", "Enter")
        page.wait_for_function("document.querySelectorAll('.xq').length === 5")
        page.wait_for_timeout(800)
        check("Can't reach" in page.inner_text(".xq:last-child"), "network failure -> clear message")
        page.unroute("**/ask")
        simulating["on"] = False

        print("== reload keeps the document")
        page.reload()
        page.wait_for_function("document.querySelector('#pageImg').naturalWidth > 0", timeout=10000)
        page.wait_for_timeout(1500)
        check(page.locator("#docList .docrow").count() == 1 and page.locator("#checks .chk").count() == 6,
              "after reload the active document + checklist are restored (localStorage + /documents)")
        check(page.locator(".rbox.dash").count() == 8, "regions restored from GET /documents")

        print("== mobile layout")
        m = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2)
        mp = m.new_page()
        mp.goto(BASE + "/")
        mp.wait_for_timeout(2500)
        mp.screenshot(path=OUT / "30_mobile_landing.png")
        check(mp.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "landing: no horizontal scroll at 390px")
        mp.goto(BASE + "/workspace.html")
        mp.wait_for_timeout(1800)
        mp.screenshot(path=OUT / "31_mobile_workspace.png", full_page=True)
        tops = mp.eval_on_selector_all("main > *", "els => els.map(e => e.getBoundingClientRect().top)")
        check(tops == sorted(tops) and len(set(tops)) == 3, "workspace stacks to one column at 390px")
        check(mp.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "workspace: no horizontal scroll at 390px")

        check(not failed, f"no failed HTTP requests {failed}")
        check(not console_errors, f"no console errors {console_errors}")
        print("API calls the page made:", sorted(set(api_calls)))
        browser.close()
    print("\nRESULT:", "ALL OK" if not problems else f"{len(problems)} problem(s): {problems}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()

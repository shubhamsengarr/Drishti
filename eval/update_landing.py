"""Fill the landing page's evaluation section from eval/results/results.json.

    python -m eval.update_landing                # rewrite frontend/index.html
    python -m eval.update_landing --check        # exit 1 if the page is out of sync with results.json

The section is REGENERATED from the approved reference markup (design_reference/Main.reference.html) with
only the numbers (and the honest footnote) substituted, so the design is identical and nothing can be typed by
hand. Every number carries a data-eval="<key>" attribute; backend/tests/test_phase6_eval.py compares those to
results.json so the page and the evaluation output cannot silently drift apart.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results" / "results.json"
REFERENCE = ROOT / "design_reference" / "Main.reference.html"
INDEX = ROOT / "frontend" / "index.html"
MODE_ORDER = ("bm25", "dense", "hybrid", "hybrid_rerank")
MINUS = "−"


def reference_section() -> str:
    src = REFERENCE.read_text(encoding="utf-8")
    a = src.index('<section id="evaluation"')
    b = src.index("<!-- SHOWCASE -->")
    sec = src[a:b]
    sec = re.sub(r'(fill|stroke)="\{\{accent\}\}"', r'\1="#F5A524"', sec).replace("{{accent}}", "var(--accent)")
    assert "{{" not in sec
    return sec


def fmt_signed(n: int) -> str:
    return f"+{n}" if n >= 0 else f"{MINUS}{abs(n)}"


def expected_values(landing: dict) -> dict[str, str]:
    """The text each data-eval element must contain (also used by the tests)."""
    exp = {
        "recall_gain_pts": fmt_signed(landing["recall_gain_pts"]),
        "hallucination_from_pct": str(landing["hallucination_from_pct"]),
        "hallucination_to_pct": str(landing["hallucination_to_pct"]),
        "n_questions": str(landing["n_questions"]),
    }
    for mode, c in landing["cards"].items():
        exp[f"{mode}.recall5_pct"] = f"{c['recall5_pct']}%"
        exp[f"{mode}.faithfulness"] = "n/a" if c["faithfulness"] is None else f"{c['faithfulness']:.2f}"
        exp[f"{mode}.hallucination_pct"] = f"{c['hallucination_pct']}%"
    return exp


def build_section(landing: dict, testset: dict) -> str:
    sec = reference_section()
    exp = expected_values(landing)
    cards = landing["cards"]

    # --- headline numbers (the three top cards)
    def sub_once(pattern, repl):
        nonlocal sec
        sec, n = re.subn(pattern, repl, sec, count=1, flags=re.S)
        assert n == 1, pattern

    sub_once(r'(<span class="shine"[^>]*>)\+29(</span><span[^>]*> pts</span>)',
             lambda m: f'{m.group(1)}<span data-eval="recall_gain_pts">{exp["recall_gain_pts"]}</span>{m.group(2)}')
    sub_once(r'(letter-spacing:-0\.04em;color:#5EEAD4">)22(<span[^>]*> → </span>)6(<span[^>]*>%</span></div>)',
             lambda m: (f'{m.group(1)}<span data-eval="hallucination_from_pct">{exp["hallucination_from_pct"]}</span>'
                        f'{m.group(2)}<span data-eval="hallucination_to_pct">{exp["hallucination_to_pct"]}</span>{m.group(3)}'))
    sub_once(r'(letter-spacing:-0\.04em">)100(<span[^>]*> questions</span></div>)',
             lambda m: f'{m.group(1)}<span data-eval="n_questions">{exp["n_questions"]}</span>{m.group(2)}')
    if landing["hallucination_to_pct"] >= landing["hallucination_from_pct"]:
        sec = sec.replace("HALLUCINATIONS CUT", "HALLUCINATION RATE, KEYWORD → FINAL", 1)   # not a cut, so do not call it one
    if landing["recall_gain_pts"] < 0:
        sec = sec.replace("RECALL GAIN OVER KEYWORD SEARCH", "RECALL@5 CHANGE VS KEYWORD SEARCH", 1)

    # --- twelve metric values and bars, in document order: card x (recall, faithfulness, hallucination)
    keys = [f"{m}.{k}" for m in MODE_ORDER for k in ("recall5_pct", "faithfulness", "hallucination_pct")]
    it = iter(keys)

    def val(m):
        key = next(it)
        return f'<span class="tnum" data-eval="{key}" style="font-weight:600;font-size:18px;color:{m.group(1)}">{exp[key]}</span>'

    sec, n = re.subn(r'<span class="tnum" style="font-weight:600;font-size:18px;color:([^"]*)">[^<]*</span>', val, sec)
    assert n == 12, n

    widths = []
    for m in MODE_ORDER:
        c = cards[m]
        widths += [c["recall5_pct"], 0 if c["faithfulness"] is None else int(round(c["faithfulness"] * 100)),
                   min(100, c["hallucination_pct"] * 3)]        # the design draws hallucination on a 0-33% scale
    wit = iter(widths)
    sec, n = re.subn(r'(class="ebar" style="height:8px;border-radius:4px;width:)\d+(%)',
                     lambda m: f"{m.group(1)}{next(wit)}{m.group(2)}", sec)
    assert n == 12, n

    # --- BEST badge only if the shipped pipeline actually wins; otherwise say what it is
    rr = cards["hybrid_rerank"]
    best = all(rr["recall5_pct"] >= c["recall5_pct"] and rr["hallucination_pct"] <= c["hallucination_pct"] for c in cards.values())
    sec = sec.replace('color:#1A1204">BEST</span>', f'color:#1A1204">{"BEST" if best else "DEFAULT"}</span>', 1)

    # --- honest copy
    sec = sec.replace("Four retrieval strategies, one test set in Hindi, English and Hinglish built by the team. Each stage earns its place.",
                      "Four retrieval strategies, one test set in Hindi, English and Hinglish built by the team. Here is what each stage actually did.", 1)
    fam = testset["by_family"]
    note = (f"Measured on {landing['n_questions']} questions over {landing['documents']} synthetic scanned documents "
            f"({fam['notice']['documents']} notices, {fam['prose']['documents']} dense-prose; hi · en · hinglish, "
            f"{round(testset['unanswerable_fraction'] * 100)}% unanswerable). Faithfulness = numeric grounding; hallucination = an answer "
            f"without a supporting passage. The hybrid + reranker card is the shipped gate (the LLM answers with a verbatim evidence quote that code checks against the page text; "
            f"no threshold); the other cards use the reranker-threshold gate, thresholds cross-validated by document. Method and caveats: eval/results/SUMMARY.md")
    sec = sec.replace("Example figures for layout. Replace with your own test-set results.", note, 1)
    assert "Example figures" not in sec and "pending" not in sec.lower()
    return sec


def apply(landing: dict, testset: dict) -> str:
    html = INDEX.read_text(encoding="utf-8")
    a = html.index('<section id="evaluation"')
    b = html.index("<!-- SHOWCASE -->")
    return html[:a] + build_section(landing, testset) + html[b:]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    from eval import run_eval as RE
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    landing = RE.landing_numbers(results)          # derived: the shipped gate's card is overlaid from eval/results/phase17
    new = apply(landing, results["testset"])
    if a.check:
        in_sync = new == INDEX.read_text(encoding="utf-8")
        print("landing page is in sync with results.json" if in_sync else "landing page is OUT OF SYNC with results.json")
        return 0 if in_sync else 1
    INDEX.write_text(new, encoding="utf-8", newline="\n")
    if results.get("landing") != landing:           # keep results.json["landing"] equal to what the page shows (a test pins it)
        results["landing"] = landing
        RESULTS.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("updated", INDEX)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

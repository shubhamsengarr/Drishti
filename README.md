# Drishti

Multilingual (Hindi / English / Hinglish) visual-document Q&A: CV (OCR + layout) -> NLP -> RAG, with cited
source regions and refusal when nothing relevant is found.

Status: all six phases done (CV, NLP, RAG, API + Groq, frontend, evaluation).

## Setup (Windows, Python 3.12)
```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements/phase4-api.txt
copy .env.example .env        # then set GROQ_API_KEY (and check GROQ_MODEL is available to your key)
pip install -r requirements/phase14-hinglish.txt
python -m backend.app.nlp.romanized_hindi   # one-time: romanized-Hindi models (IndicLID-FTR + IndicXlit, ~270 MB download)
```

## Run
Double-click **`start_all.bat`** (or run it from a terminal): it checks `.venv`, `.env` and the Hinglish models, starts the server in its own window, waits until `/health` answers and opens the main page in your browser. **`stop_all.bat`** stops it.

Or by hand:
```
uvicorn backend.app.main:app --port 8000
```
Then open http://localhost:8000/ (landing) or http://localhost:8000/workspace.html (the working screen).
One process serves the API (`/upload`, `/ask`, `/health`, `/documents/{id}`, `/pages/{id}/{n}.png`) and the
`frontend/` folder on the same origin. Models load at startup (first run downloads them), so wait for
"Application startup complete". Frontend edits need no restart. `--reload` works but reloads every model
on each backend change, so it is slow.

In the workspace click **Use the sample notice**, then ask e.g. `pariksha shulk kitna hai`,
`What is the late fee?` or `hostel curfew timing` (this one is refused).

## Frontend design source
`design_reference/` holds the approved design (`Main.reference.html` -> `frontend/index.html`, `App.reference.html`
-> `frontend/workspace.html`; see its README). The landing page is ported from it as-is (illustrative content, not
wired to the API); the workspace keeps the reference's markup and styles but every number, answer, region and
score comes from the real backend. `tests/test_phase5_frontend.py` checks the reference CSS is ported verbatim.

## Evaluation
`eval/` holds a labeled test set (8 synthetic scanned Hindi/English notices, 96 questions in Hindi / English / Hinglish,
25% unanswerable) and a harness that runs the REAL pipeline over it in four retrieval modes.
```
python -m eval.build_testset [--check-ocr]   # render the documents, write questions.jsonl, verify the gold labels
python -m eval.run_eval [--no-llm]           # OCR -> index -> bm25 | dense | hybrid | hybrid+rerank -> Groq; writes eval/results/
python -m eval.summarize                     # eval/results/SUMMARY.md (rendered from results.json)
python -m eval.update_landing                # fill the landing page's evaluation section from results.json
```
Results (and the cached Groq answers they came from) are committed: see `eval/results/SUMMARY.md` for the numbers,
the method and the caveats. The landing page figures, the written summary and `REFUSAL_THRESHOLD` are all checked against
`results.json` by `tests/test_phase6_eval.py`, so they cannot drift apart silently. Re-run the calibration whenever the
reranker, the corpus or the OCR changes.

## Tests
```
pytest                                   # unit + integration (needs GPU, network for Groq tests)
python backend/tests/e2e_browser.py      # real-browser check; server must be running; needs Edge/Chrome
pip install playwright                   # only for the browser check
```

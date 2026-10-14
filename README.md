# Drishti

Multilingual (Hindi / English / Hinglish) visual-document Q&A: CV (OCR + layout) -> NLP -> RAG, with cited
source regions and refusal when nothing relevant is found.

Status: Phases 1-5 done (CV, NLP, RAG, API + Groq, frontend). Phase 6 (evaluation script) is next.

## Setup (Windows, Python 3.12)
```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements/phase4-api.txt
copy .env.example .env        # then set GROQ_API_KEY (and check GROQ_MODEL is available to your key)
```

## Run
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

## Tests
```
pytest                                   # unit + integration (needs GPU, network for Groq tests)
python backend/tests/e2e_browser.py      # real-browser check; server must be running; needs Edge/Chrome
pip install playwright                   # only for the browser check
```

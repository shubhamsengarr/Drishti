# Drishti

Multilingual (Hindi / English / Hinglish) visual-document Q&A: CV (OCR + layout) -> NLP -> RAG, with cited source regions and refusal when nothing relevant is found.

Status: Phase 1 (backend scaffold + CV/OCR) in progress.

## Setup (Windows, Python 3.12)
```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements/phase1-cv.txt
copy .env.example .env
uvicorn backend.app.main:app --port 8000
```

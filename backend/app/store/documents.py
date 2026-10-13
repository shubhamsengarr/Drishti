"""Per-document persistence: backend/data/docs/<doc_id>/{source, pages/, regions.json}."""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from ..config import get_settings


def new_doc_id() -> str:
    return uuid.uuid4().hex[:12]


def doc_dir(doc_id: str) -> Path:
    return get_settings().data_path / "docs" / doc_id


def save_regions(doc_id: str, payload: dict) -> Path:
    path = doc_dir(doc_id) / "regions.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_regions(doc_id: str) -> dict:
    return json.loads((doc_dir(doc_id) / "regions.json").read_text(encoding="utf-8"))

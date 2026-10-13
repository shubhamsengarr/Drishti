"""Application settings, loaded from .env (nothing hardcoded elsewhere)."""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # LLM (used from Phase 4)
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    # Runtime
    device: str = "cuda"
    log_level: str = "INFO"

    # RAG (used from Phase 3/4)
    refusal_threshold: float = 0.0

    # CV
    pdf_dpi: int = Field(200, ge=72, le=600)
    max_image_side: int = Field(2200, ge=512)
    ocr_langs: str = "hi,en"
    layout_gap_factor: float = Field(1.0, gt=0)
    preload_models: bool = True

    # NLP: "latin" converts Devanagari digits (१२००) to Latin (1200); "keep" leaves them.
    normalize_digits: str = "latin"

    # Paths (relative paths are resolved against the project root)
    data_dir: str = "backend/data"
    frontend_dir: str = "frontend"

    # API
    cors_origins: str = "*"

    @property
    def data_path(self) -> Path:
        return _resolve(self.data_dir)

    @property
    def frontend_path(self) -> Path:
        return _resolve(self.frontend_dir)

    @property
    def ocr_language_list(self) -> list[str]:
        return [x.strip() for x in self.ocr_langs.split(",") if x.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        return [x.strip() for x in self.cors_origins.split(",") if x.strip()]


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


@lru_cache
def get_settings() -> Settings:
    return Settings()


def resolve_device(requested: str | None = None) -> str:
    """Return "cuda" if requested and available, else "cpu" (with a warning)."""
    import torch

    requested = (requested or get_settings().device).lower()
    if requested.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("DEVICE=%s requested but CUDA is unavailable; falling back to cpu", requested)
        return "cpu"
    return "cuda" if requested.startswith("cuda") else "cpu"

from fastapi import APIRouter

from .. import registry
from ..config import get_settings, resolve_device

router = APIRouter()


@router.get("/health")
def health() -> dict:
    import torch

    s = get_settings()
    gpu = torch.cuda.is_available()
    loaded = registry.LOADED_NAMES["reranker"]
    return {
        "status": "ok",
        "gpu": gpu,
        "gpu_name": torch.cuda.get_device_name(0) if gpu else None,
        "device": resolve_device(),
        "models": dict(registry.MODELS_LOADED),
        "reranker_model": s.rerank_model if s.rerank_model in loaded else (loaded[0] if loaded else None),
        "reranker_models_loaded": list(loaded),
        "embed_model": s.embed_model if registry.MODELS_LOADED["embedder"] else None,
        "groq_configured": bool(s.groq_api_key),
        "groq_model": s.groq_model,
        "refusal_threshold": s.refusal_threshold,
    }

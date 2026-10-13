from fastapi import APIRouter

from .. import registry
from ..config import get_settings, resolve_device

router = APIRouter()


@router.get("/health")
def health() -> dict:
    import torch

    gpu = torch.cuda.is_available()
    return {
        "status": "ok",
        "gpu": gpu,
        "gpu_name": torch.cuda.get_device_name(0) if gpu else None,
        "device": resolve_device(),
        "models": dict(registry.MODELS_LOADED),
        "groq_configured": bool(get_settings().groq_api_key),
    }

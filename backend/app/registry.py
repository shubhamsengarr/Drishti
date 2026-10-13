"""Tracks which heavy models are loaded, for GET /health."""
MODELS_LOADED: dict[str, bool] = {"ocr": False, "embedder": False, "reranker": False}
# model names actually loaded (a reranker per name may be cached, e.g. for ablations)
LOADED_NAMES: dict[str, list[str]] = {"embedder": [], "reranker": []}

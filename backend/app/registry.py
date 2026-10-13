"""Tracks which heavy models are loaded, for GET /health."""
MODELS_LOADED: dict[str, bool] = {"ocr": False, "embedder": False, "reranker": False}

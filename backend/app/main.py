import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api import routes_health
from .config import get_settings
from .logging_config import setup_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    setup_logging(s.log_level)
    s.data_path.mkdir(parents=True, exist_ok=True)
    if s.preload_models:
        from .cv.ocr import get_reader

        get_reader()  # load once at startup, not per request
        from .rag.embed import get_embedder
        from .rag.rerank import get_reranker

        get_embedder()
        get_reranker()
    yield


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(title="Drishti", version="0.1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origin_list,
                       allow_methods=["*"], allow_headers=["*"])
    app.include_router(routes_health.router)
    return app


app = create_app()
